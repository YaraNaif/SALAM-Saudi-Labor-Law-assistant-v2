# app/config.py

import os
from pathlib import Path

class Config:
    # === Paths ===
    ROOT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = ROOT_DIR / "data"
    RAW_DOCS_DIR = DATA_DIR / "raw"            # where you put PDFs / text sources
    INDEX_DIR = ROOT_DIR / "index"
    FAISS_DIR = INDEX_DIR / "faiss"
    META_PATH = INDEX_DIR / "meta.json"        # metadata (article_id, source, etc.)

    # make sure directories exist
    os.makedirs(RAW_DOCS_DIR, exist_ok=True)
    os.makedirs(FAISS_DIR, exist_ok=True)
    os.makedirs(INDEX_DIR, exist_ok=True)

    # === Embedding model for dense retrieval ===
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

    # top K from vector search before rerank (lower this to reduce latency)
    CANDIDATE_K = 12
    # final K after rerank (how many chunks go into LLM prompt)
    FINAL_K = 4

    # === Reranker model ===
    RERANKER_MODEL_NAME = "jinaai/jina-reranker-v2-base-multilingual"
    USE_RERANKER = True  # set False to skip reranker for low-latency

    # === Generation model (LLM) ===
    QWEN_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

    # quantization / device config
    LOAD_IN_4BIT = True
    DEVICE_MAP = "auto"
    MAX_NEW_TOKENS = 256
    TEMPERATURE = 0.2

    # === Translation / pretranslate ===
    PRETRANSLATE = True
    TRANSLATION_MODEL_NAME = "Helsinki-NLP/opus-mt-en-ar"

    # Quality vs speed knobs for translation (tweak here)
    TRANSLATION_BATCH_SIZE = 4          # smaller batch for higher-quality (avoid OOM)
    TRANSLATION_NUM_BEAMS = 4           # higher beams -> higher quality
    TRANSLATION_MAX_NEW_TOKENS = 512    # allow longer translations if needed
    TRANSLATION_EARLY_STOPPING = True   # keep early stopping enabled (ok to keep)

    # === Chunking strategy ===
    MAX_CHUNK_CHARS = 4000

CONFIG = Config()
