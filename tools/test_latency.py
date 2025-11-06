# tools/test_latency.py
import time
import json

# adjust import paths if needed
from app.retriever import Retriever
from app.llm_engine import LLMEngine

SAMPLES = [
    "What is the notice period for termination due to redundancy?",             # English
    "ما هي فترة الإشعار في حالة الفصل لأسباب اقتصادية؟",                    # Arabic
    "Can an employer reduce salary without consent?",                          # English
    "هل يحق لصاحب العمل تقليل الراتب بدون موافقة؟"                           # Arabic
]

def now(): return time.perf_counter()

def measure_once(query, retriever, llm):
    t0 = now()
    # retrieval (dense + optional rerank)
    t_r0 = now()
    chunks = retriever.get_context(query)
    t_r1 = now()

    # build prompt (measure _build_context_block + _build_prompt)
    t_p0 = now()
    context_block = llm._build_context_block(question=query, context_chunks=chunks)
    prompt = llm._build_prompt(question=query, context_block=context_block, question_lang=("ar" if any("\u0600"<=c<="\u06FF" for c in query) else "en"))
    t_p1 = now()

    # generation
    t_g0 = now()
    answer = llm.generate_answer(question=query, chunks=chunks)
    t_g1 = now()

    return {
        "query": query,
        "num_chunks": len(chunks),
        "dense_time_s": round(t_r1 - t_r0, 3),
        "prompt_time_s": round(t_p1 - t_p0, 3),
        "gen_time_s": round(t_g1 - t_g0, 3),
        "total_time_s": round(now() - t0, 3),
        "answer_snippet": answer[:300].replace("\n"," ") if answer else ""
    }

def main():
    print("Loading retriever and LLM (this may take time on first import)...")
    retriever = Retriever()
    llm = LLMEngine()
    results = []
    # warmup / run two rounds to allow lazy model loads to finish
    for q in SAMPLES:
        print("\n--- Running:", q)
        r = measure_once(q, retriever, llm)
        print(json.dumps(r, indent=2, ensure_ascii=False))
        results.append(r)

if __name__ == "__main__":
    main()
