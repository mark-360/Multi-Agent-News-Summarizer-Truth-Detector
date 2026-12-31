"""LangGraph multi-agent orchestration wiring T5, BERT, Gemma 4 Detector/Judge, Claims, Evidence, and Truth Verifier."""

import importlib.util
import operator
import os
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph


def _merge_dicts(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    out = dict(a or {})
    out.update(b or {})
    return out

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BERT_ROOT = REPO_ROOT / "BERT_Classifier"
if str(BERT_ROOT) not in sys.path:
    sys.path.insert(0, str(BERT_ROOT))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_claim_mod = _load_module("claim_extractor_mod", REPO_ROOT / "agents" / "03_claim-extractor.py")
_ev_mod = _load_module("evidence_retriever_mod", REPO_ROOT / "agents" / "04_evidence-retriever.py")
_prop_mod = _load_module("propaganda_judge_mod", REPO_ROOT / "agents" / "05_propaganda_judge.py")
_ver_mod = _load_module("truth_verifier_mod", REPO_ROOT / "agents" / "06_truth_verifier.py")

from T5_Summarizer.inference import T5Summarizer
from agents.gemma_client import GemmaClient
from src.classifier.inference import PropagandaClassifier


class PipelineState(TypedDict, total=False):
    title: str
    text: str
    url: str
    corroboration: int
    articles: list[dict[str, Any]]
    summary_out: dict[str, Any]
    bert_out: dict[str, Any]
    detector_out: dict[str, Any]
    judge_out: dict[str, Any]
    claims_extracted: Any
    evidence_result: Any
    verifier_out: dict[str, Any]
    final_result: dict[str, Any]
    timings: Annotated[dict[str, float], _merge_dicts]
    errors: Annotated[list[str], operator.add]


class MultiAgentPipeline:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, enable_gemma=None):
        if enable_gemma is None:
            enable_gemma = os.getenv("ENABLE_GEMMA", "true").lower() == "true"
        self.enable_gemma = enable_gemma

        t5_id = os.getenv("T5_MODEL_ID", "Marwan602/t5-base-cnndm")
        bert_id = os.getenv("BERT_MODEL_ID", "Marwan602/bert-propaganda-p2")

        self.summarizer = T5Summarizer(model_id=t5_id)
        self.bert = PropagandaClassifier(model_dir=bert_id)
        self.gemma = GemmaClient.get_shared() if self.enable_gemma else None

        self.prop_agent = _prop_mod.PropagandaDetectorAndJudge(self.gemma) if self.gemma else None
        self.claim_agent = _claim_mod.ClaimExtractor(self.gemma) if self.gemma else None
        self.evidence_agent = _ev_mod.EvidenceRetriever(self.gemma) if self.gemma else None
        self.verifier_agent = _ver_mod.TruthVerifier(self.gemma) if self.gemma else None

        self.graph = self._build_graph()

    @classmethod
    def get_shared(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _build_graph(self):
        g = StateGraph(PipelineState)
        g.add_node("summarize", self._node_summarize)
        g.add_node("bert_score", self._node_bert)
        g.add_node("propaganda_detect_and_judge", self._node_propaganda)
        g.add_node("claims_and_evidence", self._node_claims_evidence)
        g.add_node("aggregate", self._node_aggregate)

        # Run T5 and BERT in parallel (independent models); serialize Gemma stages to avoid _gen_lock contention
        g.add_edge(START, "summarize")
        g.add_edge(START, "bert_score")
        g.add_edge("bert_score", "propaganda_detect_and_judge")
        g.add_edge("propaganda_detect_and_judge", "claims_and_evidence")
        g.add_edge("summarize", "aggregate")
        g.add_edge("claims_and_evidence", "aggregate")
        g.add_edge("aggregate", END)
        return g.compile()

    def _node_summarize(self, state):
        t0 = time.perf_counter()
        out = self.summarizer.summarize(state["text"], title=state.get("title", ""))
        return {"summary_out": out, "timings": {"t5": round(time.perf_counter() - t0, 3)}}

    def _node_bert(self, state):
        t0 = time.perf_counter()
        out = self.bert.predict(state["text"], title=state.get("title", ""))
        return {"bert_out": out, "timings": {"bert": round(time.perf_counter() - t0, 3)}}

    def _node_propaganda(self, state):
        errors = []
        if not self.prop_agent:
            return {"detector_out": {}, "judge_out": {}, "timings": {}, "errors": errors}
        t0 = time.perf_counter()
        try:
            det = self.prop_agent.detect(state["text"], bert_result=state.get("bert_out"))
            jdg = self.prop_agent.judge(state["text"], det, bert_result=state.get("bert_out"))
        except Exception as exc:
            errors.append(f"propaganda_agent: {exc}")
            det, jdg = {}, {}
        return {
            "detector_out": det,
            "judge_out": jdg,
            "timings": {"gemma_propaganda": round(time.perf_counter() - t0, 3)},
            "errors": errors,
        }

    def _node_claims_evidence(self, state):
        errors = []
        if not (self.claim_agent and self.evidence_agent and self.verifier_agent):
            return {"verifier_out": {"claims": [], "factual_score": None}, "timings": {}, "errors": errors}
        t0 = time.perf_counter()
        try:
            extracted = self.claim_agent.extract(
                article_text=state["text"],
                article_url=state.get("url", ""),
                article_title=state.get("title", ""),
            )
            ev = self.evidence_agent.retrieve(extracted.claims[:3], max_articles_per_claim=3)
            ver = self.verifier_agent.verify(ev, fallback_articles=state.get("articles"))
        except Exception as exc:
            errors.append(f"claims_evidence: {exc}")
            ver = {"claims": [], "factual_score": None}
        return {
            "verifier_out": ver,
            "timings": {"claims_evidence_verify": round(time.perf_counter() - t0, 3)},
            "errors": errors,
        }

    def _node_aggregate(self, state):
        t0 = time.perf_counter()
        errors = list(state.get("errors") or [])
        timings = dict(state.get("timings") or {})
        try:
            final = _ver_mod.aggregate_final_result(
                summary_out=state["summary_out"],
                bert_out=state.get("bert_out"),
                detector_out=state.get("detector_out"),
                judge_out=state.get("judge_out"),
                verifier_out=state.get("verifier_out"),
                corroboration=state.get("corroboration", 1),
                gemma_client=self.gemma,
            )
        except Exception as exc:
            errors.append(f"final_judge: {exc}")
            final = _ver_mod.aggregate_final_result(
                summary_out=state["summary_out"],
                bert_out=state.get("bert_out"),
                detector_out=state.get("detector_out"),
                judge_out=state.get("judge_out"),
                verifier_out=state.get("verifier_out"),
                corroboration=state.get("corroboration", 1),
                gemma_client=None,
            )
        timings["final_judge"] = round(time.perf_counter() - t0, 3)
        final["_timings"] = timings
        final["_errors"] = errors
        return {"final_result": final}

    def run(self, title, text, url="", corroboration=1, articles=None):
        t0 = time.perf_counter()
        out = self.graph.invoke(
            {
                "title": title,
                "text": text,
                "url": url,
                "corroboration": corroboration,
                "articles": articles or [],
                "timings": {},
                "errors": [],
            }
        )
        result = out["final_result"]
        result["_timings"]["total"] = round(time.perf_counter() - t0, 3)
        return result
