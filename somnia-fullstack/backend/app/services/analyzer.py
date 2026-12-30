"""Unified analysis entrypoint switching between fake_models.py and the LangGraph multi-agent pipeline."""

import sys
from pathlib import Path
from typing import Any, Optional

from ..config import settings
from ..metrics import PIPELINE_FAILURES_TOTAL, record_pipeline_metrics
from . import fake_models
from .mlops_logger import log_inference_async

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def analyze_story(
    title: str,
    text: str,
    corroboration: int = 1,
    articles: Optional[list[dict[str, Any]]] = None,
    url: str = "",
    source: str = "feed",
) -> dict[str, Any]:
    """Run summarization, propaganda/truth scoring, and claim extraction."""
    if settings.use_fake_models:
        summary_out = fake_models.summarize_text(title, text)
        score_out = fake_models.score_propaganda_and_truth(
            title=title,
            text=text,
            corroboration=corroboration,
        )
        claims_out = fake_models.extract_claims(
            title=title,
            text=text,
            articles=articles,
            is_propaganda=score_out["is_propaganda"],
        )
        out = {
            "nutshell": summary_out["nutshell"],
            "essential_points": summary_out["essential_points"],
            "truth_score": score_out["truth_score"],
            "is_propaganda": score_out["is_propaganda"],
            "flagged_excerpts": score_out["flagged_excerpts"],
            "claims": claims_out,
        }
        record_pipeline_metrics(out, source=source)
        log_inference_async(title=title, text=text, result=out, source=source, url=url)
        return out

    return _run_real_models(
        title=title,
        text=text,
        corroboration=corroboration,
        articles=articles,
        url=url,
        source=source,
    )


def _run_real_models(
    title: str,
    text: str,
    corroboration: int = 1,
    articles: Optional[list[dict[str, Any]]] = None,
    url: str = "",
    source: str = "feed",
) -> dict[str, Any]:
    try:
        from agents.pipeline import MultiAgentPipeline

        pipe = MultiAgentPipeline.get_shared()
        result = pipe.run(
            title=title,
            text=text,
            url=url,
            corroboration=corroboration,
            articles=articles,
        )
        record_pipeline_metrics(result, source=source)
        log_inference_async(title=title, text=text, result=result, source=source, url=url)
        return {
            "nutshell": result["nutshell"],
            "essential_points": result["essential_points"],
            "truth_score": result["truth_score"],
            "is_propaganda": result["is_propaganda"],
            "flagged_excerpts": result["flagged_excerpts"],
            "claims": result["claims"],
        }
    except Exception:
        PIPELINE_FAILURES_TOTAL.labels(stage="pipeline_fatal").inc()
        raise
