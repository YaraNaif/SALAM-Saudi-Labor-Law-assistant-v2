# app/llm_engine.py
from typing import List
import re
import time
import threading
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    MarianMTModel,
    MarianTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

from app.config import CONFIG
from app.schemas import ArticleChunk


def is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


class OnDemandTranslator:
    """
    English -> Arabic translator with a tiny in-memory cache to avoid repeated work.
    Used only when CONFIG.PRETRANSLATE is False (fallback).
    """

    def __init__(self):
        model_name = CONFIG.TRANSLATION_MODEL_NAME
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(device)
        self.model.eval()

        self._cache = {}

    @torch.inference_mode()
    def en_to_ar(self, text: str, max_len: int = None) -> str:
        if not text:
            return ""
        if text in self._cache:
            return self._cache[text]

        max_len = max_len or getattr(CONFIG, "TRANSLATION_MAX_NEW_TOKENS", 512)
        num_beams = getattr(CONFIG, "TRANSLATION_NUM_BEAMS", 4)
        early_stop = getattr(CONFIG, "TRANSLATION_EARLY_STOPPING", True)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self.device)

        gen_tokens = self.model.generate(
            **inputs,
            max_new_tokens=max_len,
            num_beams=num_beams,
            early_stopping=early_stop,
        )
        out = self.tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
        res = out[0].strip()
        self._cache[text] = res
        return res


class LLMEngine:
    """
    LLM engine wrapper.
    Provides:
      - generate_answer(question, chunks): synchronous full answer
      - generate_stream(question, chunks): yields text deltas as tokens are generated
    """

    def __init__(self):
        quant_config = None
        if CONFIG.LOAD_IN_4BIT:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        # tokenizer + model
        self.tokenizer = AutoTokenizer.from_pretrained(
            CONFIG.QWEN_MODEL_NAME,
            trust_remote_code=True,
        )

        # try to load model with quantization config (if supported)
        self.model = AutoModelForCausalLM.from_pretrained(
            CONFIG.QWEN_MODEL_NAME,
            trust_remote_code=True,
            device_map=CONFIG.DEVICE_MAP,
            quantization_config=quant_config,
        )
        self.model.eval()

        # Only create the translator at runtime if we didn't pretranslate the index.
        self.translator = None if CONFIG.PRETRANSLATE else OnDemandTranslator()

    def _build_context_block(
        self,
        question: str,
        context_chunks: List[ArticleChunk],
    ) -> str:
        user_wants_arabic = is_arabic(question)

        blocks = []
        for i, ch in enumerate(context_chunks, start=1):
            article_id = ch.article_id
            text_in_chunk = ch.text

            if user_wants_arabic:
                if CONFIG.PRETRANSLATE:
                    arabic_text = text_in_chunk
                    block = (
                        f"[{i}] Article ID: {article_id}\n"
                        f"Arabic Text (pretranslated):\n{arabic_text}\n"
                        f"Source: {ch.source}\n"
                    )
                else:
                    arabic_text = self.translator.en_to_ar(text_in_chunk) if self.translator else text_in_chunk
                    block = (
                        f"[{i}] Article ID: {article_id}\n"
                        f"English Text:\n{text_in_chunk}\n\n"
                        f"Arabic (machine translation, unofficial):\n{arabic_text}\n"
                        f"Source: {ch.source}\n"
                    )
            else:
                block = (
                    f"[{i}] Article ID: {article_id}\n"
                    f"English Text:\n{text_in_chunk}\n"
                    f"Source: {ch.source}\n"
                )

            blocks.append(block)

        return "\n\n".join(blocks)

    def _build_prompt(
        self,
        question: str,
        context_block: str,
        question_lang: str,
    ) -> str:
        if question_lang == "ar":
            answer_lang_instruction = (
                "اكتب قسم (Answer) باللغة العربية فقط، بما يتماشى مع لغة المستخدم. "
                "لا تخلط الإنجليزية داخل قسم Answer."
            )
        else:
            answer_lang_instruction = (
                "Write the (Answer) section fully in English, matching the user's question language. "
                "Do not include Arabic in the Answer section."
            )

        grounding_rules = (
            "RULES:\n"
            "1. Base everything strictly on the law excerpts in the 'Context' below.\n"
            "2. If the context does not clearly answer, say you cannot determine a clear answer.\n"
            "3. DO NOT add extra sections or headings.\n"
            "4. DO NOT invent new articles or text that is not in Context.\n"
            "5. Keep the Law section short — only include the relevant part, not the whole article.\n"
            "6. Never include any disclaimer.\n"
            "7. Do not add decorative lines or separators."
        )

        format_instructions = (
            "Output must have exactly two sections:\n"
            "Answer:\n"
            "Law (Article XX):\n"
        )

        prompt = (
            "You are a legal assistant specialized in Saudi Labor Law. "
            "You will receive the user's question and relevant law context.\n\n"
            f"{answer_lang_instruction}\n\n"
            f"{grounding_rules}\n\n"
            f"{format_instructions}\n\n"
            "User Question:\n"
            f"{question}\n\n"
            "Context:\n"
            f"{context_block}\n\n"
            "Now generate the final answer following the specified structure only."
        )

        return prompt

    def _postprocess_answer(self, raw_answer: str) -> str:
        """
        Robust cleanup for model output:
        - Keep only the first Answer: block
        - Normalize accidental 'Law Law' duplicates
        - Extract Law (Article N) blocks in order, dedupe by article number
        - Remove immediate repeated sentences/paragraphs (common model repetition)
        - Produce final cleaned string: Answer (summary) + Law (...) blocks
        """
        if not raw_answer:
            return ""

        text = raw_answer.strip()

        # 1) Normalize whitespace and accidental 'Law Law' repeats
        text = re.sub(r'\r\n?', '\n', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        # collapse accidental "Law Law" or "Law  Law"
        text = re.sub(r'\bLaw\s+Law\b', 'Law', text, flags=re.IGNORECASE)

        # 2) Remove some common filler the model inserts repetitively
        text = re.sub(r'Based on the provided context[^\n]*\n?', '', text, flags=re.IGNORECASE)

        # 3) If the model repeated the same sentence twice in a row, collapse it.
        #    We'll split into sentences-ish by punctuation and remove consecutive identical fragments.
        def collapse_consecutive_repeats(s: str) -> str:
            parts = re.split(r'([.!?]\s+)', s)  # keep punctuation separators
            if len(parts) < 2:
                return s
            out = []
            i = 0
            while i < len(parts):
                chunk = parts[i]
                sep = parts[i+1] if i+1 < len(parts) else ''
                full = (chunk + sep).strip()
                # compare with last appended (without surrounding whitespace)
                if out and out[-1].strip() == full.strip():
                    # skip repeated
                    pass
                else:
                    out.append(full)
                i += 2
            return ' '.join([p for p in out if p])

        text = collapse_consecutive_repeats(text)

        # 4) Extract the first Answer: block (case-insensitive)
        answer_match = re.search(r'(?i)(?:^|\n)\s*Answer\s*:\s*([\s\S]*?)(?=(?:\n\s*Law\s*\(|\n\s*Answer\s*:|$))', text)
        if answer_match:
            answer_block = answer_match.group(1).strip()
        else:
            # fallback: take everything up to first Law(Article) or whole text
            fallback = re.split(r'(?i)\n\s*Law\s*\(', text, maxsplit=1)[0].strip()
            answer_block = fallback

        # remove 'Answer:' prefix and extra whitespace
        answer_block = re.sub(r'(?i)^answer\s*:\s*', '', answer_block).strip()

        # 5) Extract Law (Article N) blocks, keep order, dedupe by article number
        law_pattern = re.compile(
            r'(Law\s*\(\s*Article\s*([0-9]+)[^\)]*\)\s*:\s*)([\s\S]*?)(?=(?:\n\s*Law\s*\(|\n\s*Answer\s*:|$))',
            flags=re.IGNORECASE
        )
        laws = []
        seen = set()
        for m in law_pattern.finditer(text):
            art_no = m.group(2).strip()
            art_full = (m.group(1) + m.group(3)).strip()
            if art_no not in seen:
                seen.add(art_no)
                # normalize whitespace inside law text
                art_full = re.sub(r'\s*\n\s*', ' ', art_full)
                laws.append(art_full)

        # If none found by strict pattern, attempt looser capture (lines starting with "Law" or "Article")
        if not laws:
            loose = re.findall(r'(?i)(Law\s*\([^\)]*\)\s*:[^\n]*(?:\n[^\n]+)*)', text)
            for l in loose:
                normalized = re.sub(r'\s*\n\s*', ' ', l).strip()
                if normalized not in laws:
                    laws.append(normalized)

        # 6) If the answer_block accidentally repeats law text inline, strip those parts
        #    e.g., "Answer: ... Law (Article 109): ..." inside the answer summary
        answer_block = re.sub(r'Law\s*\(\s*Article[^\n]*\)[\s\S]*$', '', answer_block, flags=re.IGNORECASE).strip()

        # 7) Build a concise answer summary if answer_block is too short or ends abruptly
        if len(answer_block.split()) < 6 and laws:
            # synthesize a short summary from the first law entries
            parts = []
            for l in laws[:3]:
                # pick text after colon
                if ':' in l:
                    after = l.split(':', 1)[1].strip()
                else:
                    after = l
                first_sent = re.split(r'[.!?]\s+', after)[0].strip()
                parts.append(first_sent.rstrip('.'))
            answer_block = ' '.join(parts)

        # Ensure summary ends with a period
        answer_block = answer_block.rstrip()
        if answer_block and not re.search(r'[.!?]$', answer_block):
            answer_block = answer_block + '.'

        # 8) Compose final output: Answer + Laws (each on its own paragraph)
        out = []
        out.append("Answer:\n" + answer_block)

        for law_text in laws:
            # ensure "Law (Article N): ..." form (normalize leading "Law")
            cleaned_law = law_text
            cleaned_law = re.sub(r'^\s*Law\s*', 'Law ', cleaned_law, flags=re.IGNORECASE)
            out.append(cleaned_law)

        final = "\n\n".join(out).strip()

        # 9) Final trim of any trailing broken token or incomplete word
        final = re.sub(r'\s+[^\s]{0,12}$', '', final)

        return final


    @torch.inference_mode()
    def generate_answer(
        self,
        question: str,
        chunks: List[ArticleChunk],
    ) -> str:
        question_lang = "ar" if is_arabic(question) else "en"

        context_block = self._build_context_block(
            question=question,
            context_chunks=chunks,
        )

        prompt = self._build_prompt(
            question=question,
            context_block=context_block,
            question_lang=question_lang,
        )

        input_ids = self.tokenizer.encode(
            prompt,
            return_tensors="pt",
        )

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)

        output_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=CONFIG.MAX_NEW_TOKENS,
            temperature=CONFIG.TEMPERATURE,
            do_sample=False,
            repetition_penalty=1.07,
        )

        generated_text = self.tokenizer.decode(
            output_ids[0][input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()

        final_answer = self._postprocess_answer(generated_text)
        return final_answer

    @torch.inference_mode()
    def generate_stream(
        self,
        question: str,
        chunks: List[ArticleChunk],
    ):
        """
        Stream tokens as they are generated *and* accumulate them.
        After generation finishes, yield a final footer containing:
        { "final_answer": "<cleaned text>", "citations": [...] }
        The client will parse the footer JSON after the special marker '[[[CITATIONS]]]'.
        """
        question_lang = "ar" if is_arabic(question) else "en"

        context_block = self._build_context_block(question=question, context_chunks=chunks)
        prompt = self._build_prompt(question=question, context_block=context_block, question_lang=question_lang)

        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)

        # TextIteratorStreamer yields decoded text chunks
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            input_ids=input_ids,
            max_new_tokens=CONFIG.MAX_NEW_TOKENS,
            temperature=CONFIG.TEMPERATURE,
            do_sample=False,
            repetition_penalty=1.07,
            streamer=streamer,
        )

        # start generation in background thread
        thread = threading.Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()

        collected = ""  # will store the full generated text as it streams
        try:
            for chunk in streamer:
                # chunk is a string fragment of the generated output
                collected += chunk
                yield chunk
        finally:
            thread.join()

        # Post-process the *full* generated text to remove duplicates and keep a tidy Answer + Law.
        final_processed = self._postprocess_answer(collected)

        # Build citations list to send in footer (client will parse JSON after marker)
        citations = []
        for ch in chunks:
            citations.append({
                "article_id": ch.article_id,
                "source": ch.source,
                "score": getattr(ch, "score", None),
            })

        # Footer JSON contains both the cleaned final answer and the citations.
        import json
        footer_payload = {"final_answer": final_processed, "citations": citations}
        footer = "\n\n[[[CITATIONS]]]" + json.dumps(footer_payload, ensure_ascii=False)
        yield footer
