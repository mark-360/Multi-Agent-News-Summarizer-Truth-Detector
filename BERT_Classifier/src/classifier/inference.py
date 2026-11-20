"""Batched sentence-level propaganda classifier tool for LangGraph."""

import json
import time
from pathlib import Path

import nltk
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classifier.dataset import clean_text


def split_sentences(article_text, title=None):
    sentences = []
    for line in (article_text or "").splitlines():
        if not line.strip():
            continue
        for sent in nltk.sent_tokenize(line):
            cleaned = clean_text(sent)
            if cleaned:
                sentences.append(cleaned)

    clean_title = clean_text(title or "")
    if clean_title:
        if not sentences or sentences[0] != clean_title:
            sentences.insert(0, clean_title)
        return sentences, clean_title

    title_text = sentences[0] if sentences else ""
    return sentences, title_text


def build_contexts(sentences, title_text):
    contexts = []
    for i in range(len(sentences)):
        parts = []
        if i > 0 and title_text:
            parts.append(f"Title: {title_text}")
        if i > 0:
            parts.append(f"Prev: {sentences[i - 1]}")
        if i < len(sentences) - 1:
            parts.append(f"Next: {sentences[i + 1]}")
        contexts.append(" | ".join(parts))
    return contexts


class PropagandaClassifier:
    def __init__(self, model_dir="models/bert_base_p2", device=None, batch_size=32):
        local_path = Path(model_dir)
        is_local = local_path.exists()
        source = str(local_path) if is_local else str(model_dir)
        threshold_file = local_path / "threshold.json" if is_local else hf_hub_download(source, "threshold.json")
        with open(threshold_file, encoding="utf-8") as f:
            meta = json.load(f)

        params = meta["params"]
        self.threshold = float(meta["threshold"])
        self.prep_mode = params["prep_mode"]
        self.max_len = params["max_len_context"] if self.prep_mode == "p2" else params["max_len_single"]
        self.batch_size = batch_size

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_cuda = self.device.type == "cuda"

        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=is_local)
        self.model = AutoModelForSequenceClassification.from_pretrained(source, local_files_only=is_local).to(self.device)
        self.model.eval()

    def _encode_batch(self, batch_sents, batch_ctxs):
        if self.prep_mode == "p2":
            try:
                return self.tokenizer(
                    batch_sents,
                    batch_ctxs,
                    padding=True,
                    truncation="only_second",
                    max_length=self.max_len,
                    return_tensors="pt",
                )
            except Exception:
                return self.tokenizer(
                    batch_sents,
                    batch_ctxs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_len,
                    return_tensors="pt",
                )
        return self.tokenizer(
            batch_sents,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

    def predict(self, article_text, title=None, top_k=5):
        if self.use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        sentences, title_text = split_sentences(article_text, title=title)
        if not sentences:
            return {
                "article_propaganda_ratio": 0.0,
                "max_sentence_score": 0.0,
                "mean_sentence_score": 0.0,
                "flagged_sentence_count": 0,
                "total_sentence_count": 0,
                "threshold_used": round(self.threshold, 4),
                "top_flagged_sentences": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        contexts = build_contexts(sentences, title_text)
        scores = []
        with torch.no_grad():
            for start in range(0, len(sentences), self.batch_size):
                end = start + self.batch_size
                enc = self._encode_batch(sentences[start:end], contexts[start:end])
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", enabled=self.use_cuda):
                    logits = self.model(**enc).logits
                batch_probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
                scores.extend(batch_probs)

        if self.use_cuda:
            torch.cuda.synchronize()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        flagged = [
            {"sentence_index": idx, "text": text, "score": round(float(score), 4)}
            for idx, (text, score) in enumerate(zip(sentences, scores))
            if score >= self.threshold
        ]
        flagged.sort(key=lambda item: item["score"], reverse=True)

        total = len(sentences)
        flagged_count = len(flagged)
        return {
            "article_propaganda_ratio": round(flagged_count / total, 4),
            "max_sentence_score": round(float(max(scores)), 4),
            "mean_sentence_score": round(float(sum(scores) / total), 4),
            "flagged_sentence_count": flagged_count,
            "total_sentence_count": total,
            "threshold_used": round(self.threshold, 4),
            "top_flagged_sentences": flagged[:top_k],
            "latency_ms": latency_ms,
        }
