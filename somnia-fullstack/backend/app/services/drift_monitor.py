"""Data and prediction drift monitoring service using stdlib math only."""

from __future__ import annotations

import math
from typing import Any, Optional

TRUTH_SCORE_BINS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]
TRUTH_SCORE_BIN_LABELS = ["0-19", "20-39", "40-59", "60-79", "80-100"]

DEFAULT_BASELINE_TRUTH_PROBS = [0.10, 0.15, 0.20, 0.30, 0.25]
DEFAULT_BASELINE_PROPAGANDA_RATE = 0.50
DEFAULT_BASELINE_CHAR_LEN = 1200.0


def compute_psi(
    expected_probs: list[float],
    actual_probs: list[float],
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index between baseline and recent distributions."""
    exp_safe = [max(float(p), eps) for p in expected_probs]
    act_safe = [max(float(p), eps) for p in actual_probs]

    exp_total = sum(exp_safe)
    act_total = sum(act_safe)
    exp_norm = [p / exp_total for p in exp_safe]
    act_norm = [p / act_total for p in act_safe]

    psi = 0.0
    for e_val, a_val in zip(exp_norm, act_norm):
        psi += (a_val - e_val) * math.log(a_val / e_val)
    return round(max(0.0, psi), 4)


def bin_truth_scores(scores: list[float]) -> list[float]:
    """Return normalized 5-bin proportions across 0-100 truth scores."""
    if not scores:
        return [1.0 / len(TRUTH_SCORE_BINS)] * len(TRUTH_SCORE_BINS)

    counts = [0] * len(TRUTH_SCORE_BINS)
    for raw in scores:
        val = max(0.0, min(100.0, float(raw)))
        for idx, (low, high) in enumerate(TRUTH_SCORE_BINS):
            if low <= val < high:
                counts[idx] += 1
                break

    total = float(len(scores))
    return [c / total for c in counts]


def _smoothed_bin_probs(scores: list[float], alpha: float = 1.0) -> list[float]:
    """Laplace-smoothed 5-bin proportions for small-sample PSI stability."""
    counts = [alpha] * len(TRUTH_SCORE_BINS)
    for raw in scores:
        val = max(0.0, min(100.0, float(raw)))
        for idx, (low, high) in enumerate(TRUTH_SCORE_BINS):
            if low <= val < high:
                counts[idx] += 1.0
                break
    total = sum(counts)
    return [c / total for c in counts]


def classify_drift(psi: float, prop_delta: float, len_shift_pct: float) -> str:
    """Classify overall drift severity from PSI, propaganda rate delta, and length shift."""
    if psi >= 0.25 or prop_delta >= 0.20 or len_shift_pct >= 50.0:
        return "significant_drift"
    if psi >= 0.10 or prop_delta >= 0.10 or len_shift_pct >= 25.0:
        return "moderate_drift"
    return "stable"


def compute_drift_report(
    logs: list[dict[str, Any]],
    feedback_docs: Optional[list[dict[str, Any]]] = None,
    sla_seconds: float = 60.0,
    min_feedback_for_retrain: int = 10,
) -> dict[str, Any]:
    """Compute data/prediction drift metrics and retraining recommendation.

    `logs` is expected newest-first (as returned by MongoDB sorted descending by created_at).
    """
    feedback_list = feedback_docs or []
    total_feedback = len(feedback_list)
    corrections_count = sum(1 for f in feedback_list if not f.get("agreed_with_model", True))
    disagreement_rate_pct = (
        round(100.0 * corrections_count / total_feedback, 1) if total_feedback > 0 else 0.0
    )

    if len(logs) >= 10:
        split = len(logs) // 2
        recent = logs[:split]
        baseline = logs[split:]
        baseline_source = "historical_runs"
    else:
        recent = logs
        baseline = []
        baseline_source = "collecting_baseline"

    if baseline and recent:
        base_scores = [float(d.get("truth_score", 0.0)) for d in baseline]
        base_probs = bin_truth_scores(base_scores)
        base_prop_rate = sum(1 for d in baseline if d.get("is_propaganda")) / len(baseline)
        base_lens = [float(d["text_char_len"]) for d in baseline if float(d.get("text_char_len") or 0) > 0]
        base_avg_len = sum(base_lens) / len(base_lens) if base_lens else DEFAULT_BASELINE_CHAR_LEN

        rec_scores = [float(d.get("truth_score", 0.0)) for d in recent]
        rec_probs = bin_truth_scores(rec_scores)
        rec_prop_rate = sum(1 for d in recent if d.get("is_propaganda")) / len(recent)
        rec_lens = [float(d["text_char_len"]) for d in recent if float(d.get("text_char_len") or 0) > 0]
        rec_avg_len = sum(rec_lens) / len(rec_lens) if rec_lens else base_avg_len

        psi = compute_psi(_smoothed_bin_probs(base_scores), _smoothed_bin_probs(rec_scores))
        prop_delta = round(abs(rec_prop_rate - base_prop_rate), 4)
        len_shift_pct = round(abs(rec_avg_len - base_avg_len) / max(base_avg_len, 1.0) * 100.0, 1)
        sla_breaches = sum(1 for d in recent if float(d.get("total_latency_s") or 0.0) > sla_seconds)
        sla_breach_rate_pct = round(100.0 * sla_breaches / len(recent), 1)
        err_count = sum(1 for d in recent if int(d.get("errors_count") or 0) > 0)
        recent_error_rate_pct = round(100.0 * err_count / len(recent), 1)
        status = classify_drift(psi, prop_delta, len_shift_pct)
    elif recent:
        base_probs = [0.0] * len(TRUTH_SCORE_BINS)
        base_prop_rate = 0.0
        base_avg_len = 0.0
        rec_scores = [float(d.get("truth_score", 0.0)) for d in recent]
        rec_probs = bin_truth_scores(rec_scores)
        rec_prop_rate = sum(1 for d in recent if d.get("is_propaganda")) / len(recent)
        rec_lens = [float(d["text_char_len"]) for d in recent if float(d.get("text_char_len") or 0) > 0]
        rec_avg_len = sum(rec_lens) / len(rec_lens) if rec_lens else 0.0
        psi = 0.0
        prop_delta = 0.0
        len_shift_pct = 0.0
        sla_breaches = sum(1 for d in recent if float(d.get("total_latency_s") or 0.0) > sla_seconds)
        sla_breach_rate_pct = round(100.0 * sla_breaches / len(recent), 1)
        err_count = sum(1 for d in recent if int(d.get("errors_count") or 0) > 0)
        recent_error_rate_pct = round(100.0 * err_count / len(recent), 1)
        status = "insufficient_data"
    else:
        base_probs = [0.0] * len(TRUTH_SCORE_BINS)
        base_prop_rate = 0.0
        base_avg_len = 0.0
        rec_probs = [0.0] * len(TRUTH_SCORE_BINS)
        rec_prop_rate = 0.0
        rec_avg_len = 0.0
        psi = 0.0
        prop_delta = 0.0
        len_shift_pct = 0.0
        sla_breach_rate_pct = 0.0
        recent_error_rate_pct = 0.0
        status = "insufficient_data"

    reasons: list[str] = []
    if status == "significant_drift":
        if psi >= 0.25:
            reasons.append(f"Truth score PSI ({psi:.3f}) exceeded 0.25 threshold.")
        if prop_delta >= 0.20:
            reasons.append(f"Propaganda rate shifted by {prop_delta * 100:.1f}% (>= 20%).")
        if len_shift_pct >= 50.0:
            reasons.append(f"Average article length shifted by {len_shift_pct:.1f}% (>= 50%).")

    if corrections_count >= min_feedback_for_retrain:
        reasons.append(
            f"Collected {corrections_count} human corrections (>= {min_feedback_for_retrain})."
        )
    if total_feedback >= 5 and disagreement_rate_pct >= 30.0:
        reasons.append(
            f"Human disagreement rate is {disagreement_rate_pct:.1f}% (>= 30% across {total_feedback} reviews)."
        )

    retraining_recommended = len(reasons) > 0

    return {
        "status": status,
        "baseline_source": baseline_source,
        "baseline_count": len(baseline),
        "recent_count": len(recent),
        "sla_seconds": sla_seconds,
        "truth_score_psi": psi,
        "bin_labels": list(TRUTH_SCORE_BIN_LABELS),
        "baseline_bins": [round(p * 100.0, 1) for p in base_probs],
        "recent_bins": [round(p * 100.0, 1) for p in rec_probs],
        "baseline_propaganda_rate": round(base_prop_rate, 4),
        "recent_propaganda_rate": round(rec_prop_rate, 4),
        "propaganda_rate_delta": prop_delta,
        "baseline_avg_char_len": round(base_avg_len, 1),
        "recent_avg_char_len": round(rec_avg_len, 1),
        "article_length_shift_pct": len_shift_pct,
        "sla_breach_rate_pct": sla_breach_rate_pct,
        "recent_error_rate_pct": recent_error_rate_pct,
        "total_feedback": total_feedback,
        "corrections_count": corrections_count,
        "disagreement_rate_pct": disagreement_rate_pct,
        "retraining_recommended": retraining_recommended,
        "reasons": reasons,
    }
