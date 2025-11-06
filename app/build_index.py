# app/build_index.py

import json
from pathlib import Path
from typing import List, Dict, Tuple
import re

import faiss
import torch
from sentence_transformers import SentenceTransformer
import numpy as np
import fitz  # PyMuPDF
from tqdm import tqdm

from transformers import MarianMTModel, MarianTokenizer

from app.config import CONFIG


def extract_text_from_pdf(pdf_path: Path) -> str:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    pages_text = []
    for page in doc:
        pages_text.append(page.get_text("text"))
    doc.close()

    full_text = "\n".join(pages_text)
    full_text = re.sub(r"[ \t]+", " ", full_text)
    full_text = re.sub(r"\n\s+\n", "\n\n", full_text)
    return full_text.strip()


def split_into_articles(full_text: str) -> List[Dict]:
    ARTICLE_PATTERNS = [
        r"^(Article\s+\d+)\s*[:：\-)]",
        r"^(Article\s*\(?\d+\)?)",
    ]
    header_regex = re.compile("|".join(ARTICLE_PATTERNS),
                              re.IGNORECASE | re.MULTILINE)

    lines = full_text.splitlines()

    articles_raw: List[Tuple[str, List[str]]] = []
    current_article_id = None
    current_buffer: List[str] = []

    def push_current():
        nonlocal current_article_id, current_buffer, articles_raw
        if current_article_id and current_buffer:
            body_text = "\n".join(current_buffer).strip()
            if body_text:
                body_text = body_text[: CONFIG.MAX_CHUNK_CHARS]
                articles_raw.append((current_article_id, body_text))
        current_article_id = None
        current_buffer = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        m = header_regex.match(line)
        if m:
            push_current()
            for g in m.groups():
                if g:
                    current_article_id = g.strip()
                    break

            remainder = line[m.end():].strip()
            current_buffer = []
            if remainder:
                current_buffer.append(remainder)
        else:
            if current_article_id is not None:
                current_buffer.append(line)

    push_current()

    structured: List[Dict] = []
    for art_id, art_text in articles_raw:
        structured.append({
            "article_id": art_id,
            "text": art_text,
            "lang": "en",
            "source": "Labor.pdf"
        })
    return structured


def build_embeddings(articles: List[Dict]) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(CONFIG.EMBEDDING_MODEL_NAME, device=device)

    texts = [a["text"] for a in articles]
    embeddings = model.encode(
        texts,
        batch_size=16,
        convert_to_numpy=True,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    return embeddings


def pretranslate_articles(articles: List[Dict]) -> None:
    """
    Adds 'text_ar' to each article dict in-place using MarianMT.
    Uses CONFIG.TRANSLATION_* settings to control quality.
    """
    if not CONFIG.PRETRANSLATE:
        return

    model_name = CONFIG.TRANSLATION_MODEL_NAME
    print(f"[P] Pretranslating articles with {model_name} ... (one-time, high-quality)")

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    batch_size = CONFIG.TRANSLATION_BATCH_SIZE
    texts = [a["text"] for a in articles]

    num_beams = getattr(CONFIG, "TRANSLATION_NUM_BEAMS", 4)
    max_tokens = getattr(CONFIG, "TRANSLATION_MAX_NEW_TOKENS", 512)
    early_stop = getattr(CONFIG, "TRANSLATION_EARLY_STOPPING", True)

    for i in tqdm(range(0, len(texts), batch_size), desc="translating"):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                num_beams=num_beams,
                early_stopping=early_stop,
                # do not force sampling; deterministic beams
            )
        outs = tokenizer.batch_decode(gen, skip_special_tokens=True)
        for j, out in enumerate(outs):
            articles[i + j]["text_ar"] = out.strip()


def save_faiss_index(embeddings: np.ndarray, articles: List[Dict]) -> None:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    faiss.write_index(index, str(CONFIG.FAISS_DIR / "index.faiss"))

    with open(CONFIG.META_PATH, "w", encoding="utf-8") as f:
        json.dump(articles, f, ensure_ascii=False, indent=2)


def main():
    pdf_path = CONFIG.RAW_DOCS_DIR / "Labor.pdf"

    print("[1/4] Extracting text from PDF ...")
    full_text = extract_text_from_pdf(pdf_path)
    print(f"   Extracted {len(full_text)} characters.")

    print("[2/4] Splitting into English articles ...")
    english_articles = split_into_articles(full_text)
    print(f"   Found {len(english_articles)} English articles.")

    if not english_articles:
        raise RuntimeError(
            "No articles were detected from the PDF. Adjust split_into_articles() regex."
        )

    if CONFIG.PRETRANSLATE:
        pretranslate_articles(english_articles)

    print("[3/4] Building embeddings ...")
    embeddings = build_embeddings(english_articles)
    print(f"   Embeddings shape: {embeddings.shape}")

    print("[4/4] Saving FAISS index and metadata ...")
    save_faiss_index(embeddings, english_articles)

    print("✅ Index build complete.")
    print(f"   Saved index to: {CONFIG.FAISS_DIR / 'index.faiss'}")
    print(f"   Saved meta to:  {CONFIG.META_PATH}")


if __name__ == "__main__":
    main()
