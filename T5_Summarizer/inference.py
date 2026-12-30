import re
import time

import nltk
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class T5Summarizer:
    def __init__(self, model_id="Marwan602/t5-base-cnndm", device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained("t5-base")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(self.device).eval()

    def summarize(self, text, title="", max_input_len=2048):
        clean = " ".join((text or "").split())
        if not clean:
            fallback = f"Coverage of {title.strip()}." if title else ""
            return {"nutshell": fallback, "essential_points": [fallback] if fallback else [], "latency_ms": 0.0}

        words = clean.split()
        if len(words) <= 45:
            return {"nutshell": clean, "essential_points": [clean], "latency_ms": 0.0}

        min_tokens = min(40, max(10, len(words) // 2))
        t0 = time.perf_counter()
        inputs = self.tokenizer(
            "summarize: " + clean,
            truncation=True,
            max_length=max_input_len,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                out = self.model.generate(
                    **inputs,
                    num_beams=4,
                    length_penalty=1.5,
                    no_repeat_ngram_size=3,
                    min_new_tokens=min_tokens,
                    max_new_tokens=150,
                    early_stopping=True,
                )

        summary = self.tokenizer.decode(out[0], skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        try:
            sents = [s.strip() for s in nltk.sent_tokenize(summary) if s.strip()]
        except LookupError:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", summary) if s.strip()]

        return {
            "nutshell": summary,
            "essential_points": sents[:4] if sents else [summary],
            "latency_ms": latency_ms,
        }
