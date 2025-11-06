# SALAM v2
RAG-based Saudi Labor Law assistant.

## Structure
- app/: core code (build_index.py, retriever.py, llm_engine.py, main.py, config.py, schemas.py)
- frontend/: static HTML demo (index.html, salam_logo.png)
- eval/: evaluation scripts (generation_eval.py, retrieval_eval.py)

## Key Improvements over v1
- **GPU support** for faster embedding, translation, and generation.  
- **Pre-translation pipeline** using MarianMT for high-quality Arabic context.  
- **Refined instruction format** for structured, bilingual LLM answers.  
- **Cleaner LLM output postprocessing** to ensure concise “Answer + Law” structure.  
- **Enhanced config & build scripts** (`config.py`, `build_index.py`) for easier tuning.

## Dev quickstart
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# build index
python -m app.build_index
# run API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

