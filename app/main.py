# app/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
import uvicorn
import json
from typing import List

from app.retriever import Retriever
from app.llm_engine import LLMEngine
from app.schemas import AskRequest, AskResponse, ArticleChunk  # adjust names if necessary
from app.config import CONFIG

app = FastAPI(title="Salam RAG API")

# Allow all origins for local testing; tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# singletons
retriever = Retriever()
llm = LLMEngine()

@app.get("/health")
def health():
    return {"status": "ok", "model": CONFIG.QWEN_MODEL_NAME}

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """
    Synchronous endpoint — returns the final assembled answer and used chunks.
    """
    try:
        chunks: List[ArticleChunk] = retriever.get_context(req.question)
        answer = llm.generate_answer(req.question, chunks)
        # prepare response: include used context metadata (article_id, source, score)
        citations = []
        for ch in chunks:
            citations.append({
                "article_id": ch.article_id,
                "source": ch.source,
                "score": getattr(ch, "score", None),
            })
        resp = {
            "answer": answer,
            "citations": citations,
        }
        return JSONResponse(content=resp)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask_stream")
def ask_stream(req: AskRequest):
    """
    Streaming endpoint. Streams plain text chunks as the model generates tokens.
    After the token stream ends, a footer marker '[[[CITATIONS]]]' followed by JSON citations is sent.
    Client should parse the stream and split on that marker to get the citations.
    """

    try:
        chunks: List[ArticleChunk] = retriever.get_context(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"retriever failed: {e}")

    def generator():
        # 1) stream tokens
        try:
            for delta in llm.generate_stream(req.question, chunks):
                yield delta
        except Exception as e:
            # yield an error token so client can show something
            yield f"\n\n[STREAM-ERROR] {str(e)}\n\n"
            return

        # 2) when done, send citations footer as JSON (client splits on marker)
        citations = []
        for ch in chunks:
            citations.append({
                "article_id": ch.article_id,
                "source": ch.source,
                "score": getattr(ch, "score", None),
            })
        footer = "\n\n[[[CITATIONS]]]" + json.dumps(citations, ensure_ascii=False)
        yield footer

    return StreamingResponse(generator(), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
