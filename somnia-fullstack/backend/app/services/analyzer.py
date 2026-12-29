"""Unified analysis entrypoint switching between fake_models.py and real ML adapters.

When USE_FAKE_MODELS=false, replace the NotImplementedError hooks below with imports from:
- agents/03_claim-extractor.py
- agents/04_evidence-retriever.py
- BERT_Classifier/src/
- Gemma_Propaganda_Detector/
- Gemma_Propaganda_Judge/
"""

from typing import Any, Optional

from ..config import settings
from . import fake_models


def analyze_story(
    title: str,
    text: str,
    corroboration: int = 1,
    articles: Optional[list[dict[str, Any]]] = None,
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
        return {
            "nutshell": summary_out["nutshell"],
            "essential_points": summary_out["essential_points"],
            "truth_score": score_out["truth_score"],
            "is_propaganda": score_out["is_propaganda"],
            "flagged_excerpts": score_out["flagged_excerpts"],
            "claims": claims_out,
        }

    # Real model integration seam (keep exact same return schema)
    return _run_real_models(title=title, text=text, corroboration=corroboration, articles=articles)


def _run_real_models(
    title: str,
    text: str,
    corroboration: int = 1,
    articles: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Adapter seam for plugging in the trained repo models without touching routes or UI."""
    raise NotImplementedError(
        "Set USE_FAKE_MODELS=true for local mode, or wire BERT_Classifier, "
        "Gemma_Propaganda_Detector, Gemma_Propaganda_Judge, and agents/ here."
    )
