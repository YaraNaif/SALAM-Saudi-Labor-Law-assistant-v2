# app/retriever.py

import json
from pathlib import Path
from typing import List

import faiss
import torch
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from app.config import CONFIG
from app.schemas import ArticleChunk, ScoredCandidate
from app.llm_engine import is_arabic  # small helper

class DenseRetriever:
    def __init__(self):
        with open(CONFIG.META_PATH, "r", encoding="utf-8") as f:
            self.articles = json.load(f)
        index_path = CONFIG.FAISS_DIR / "index.faiss"
        if not index_path.exists():
            raise RuntimeError("FAISS index not found. Run build_index.py first.")
        self.index = faiss.read_index(str(index_path))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embed_model = SentenceTransformer(CONFIG.EMBEDDING_MODEL_NAME, device=device)

    def search(self, query: str, top_k: int) -> List[ScoredCandidate]:
        q_emb = self.embed_model.encode(
            [query],
            batch_size=1,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        q_emb = q_emb.astype(np.float32)
        scores, idxs = self.index.search(q_emb, top_k)

        out: List[ScoredCandidate] = []
        for score, idx in zip(scores[0], idxs[0]):
            art = self.articles[idx]
            out.append(
                ScoredCandidate(
                    text=art["text"],
                    article_id=art["article_id"],
                    source=art["source"],
                    dense_score=float(score),
                )
            )
        return out


class Reranker:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.RERANKER_MODEL_NAME,
            trust_remote_code=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            CONFIG.RERANKER_MODEL_NAME,
            trust_remote_code=True
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.device = device
        self.model.eval()

    @torch.inference_mode()
    def rerank(self, query: str, candidates: List[ScoredCandidate]) -> List[ScoredCandidate]:
        if not candidates:
            return candidates

        texts_a = [query] * len(candidates)
        texts_b = [c.text for c in candidates]

        enc = self.tokenizer(
            texts_a,
            texts_b,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt"
        ).to(self.device)

        logits = self.model(**enc).logits
        scores = logits.squeeze(-1).detach().cpu().tolist()

        for cand, sc in zip(candidates, scores):
            cand.rerank_score = float(sc)

        candidates_sorted = sorted(
            candidates,
            key=lambda x: x.rerank_score if x.rerank_score is not None else -1e9,
            reverse=True
        )
        return candidates_sorted


class Retriever:
    def __init__(self):
        self.dense = DenseRetriever()
        self.reranker = Reranker() if CONFIG.USE_RERANKER else None

    def get_context(self, query: str) -> List[ArticleChunk]:
        # 1. dense retrieve
        cands = self.dense.search(query, CONFIG.CANDIDATE_K)

        # 2. rerank (optional)
        if self.reranker is not None:
            reranked = self.reranker.rerank(query, cands)
        else:
            reranked = cands

        # 3. take FINAL_K best
        best = reranked[: CONFIG.FINAL_K]

        # 4. convert to ArticleChunk for downstream usage
        chunks: List[ArticleChunk] = []
        want_ar = is_arabic(query)
        for b in best:
            # find original article dict to see if text_ar exists
            article_dict = next((a for a in self.dense.articles if a["article_id"] == b.article_id), None)
            text_to_send = b.text
            if want_ar and article_dict and article_dict.get("text_ar"):
                text_to_send = article_dict["text_ar"]
            chunks.append(
                ArticleChunk(
                    article_id=b.article_id,
                    text=text_to_send,
                    source=b.source,
                    score=b.rerank_score
                )
            )
        return chunks
