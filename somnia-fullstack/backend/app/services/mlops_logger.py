"""Non-blocking live output logging and model evaluation pipeline (MongoDB + optional MLflow)."""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import MongoClient

from ..config import settings

_sync_client: Optional[MongoClient] = None
_client_lock = threading.Lock()


def _get_sync_collection():
    global _sync_client
    with _client_lock:
        if _sync_client is None:
            _sync_client = MongoClient(settings.mongo_uri, serverSelectionTimeoutMS=3000)
        return _sync_client[settings.mongo_db]["inference_logs"]


def _compute_eval_record(
    title: str,
    text: str,
    result: dict[str, Any],
    source: str,
    url: str = "",
) -> dict[str, Any]:
    nutshell = str(result.get("nutshell") or "")
    text_len = max(len(text or ""), 1)
    compression_ratio = round(len(nutshell) / text_len, 4)

    claims = result.get("claims") or []
    claims_count = len(claims)
    verified_count = sum(
        1
        for c in claims
        if str(c.get("status") or c.get("verdict") or "").lower() in ("supported", "contradicted")
    )
    claim_verification_rate = round(verified_count / claims_count, 4) if claims_count else 0.0

    is_propaganda = bool(result.get("is_propaganda", False))
    flagged = result.get("flagged_excerpts") or []
    bert_flagged = len(flagged) > 0
    bert_judge_agreement = bert_flagged == is_propaganda

    timings = result.get("_timings") or result.get("timings") or {}
    clean_timings = {
        str(k): round(float(v), 3)
        for k, v in timings.items()
        if isinstance(v, (int, float))
    }
    total_latency_s = clean_timings.get("total")
    if total_latency_s is None and clean_timings:
        total_latency_s = round(sum(clean_timings.values()), 3)

    errors = result.get("_errors") or result.get("errors") or []

    return {
        "title": (title or "")[:160],
        "url": url or "",
        "source": source,
        "mode": "mock" if settings.use_fake_models else "real_ml",
        "truth_score": int(result.get("truth_score", 0)),
        "is_propaganda": is_propaganda,
        "flagged_count": len(flagged),
        "claims_count": claims_count,
        "verified_claims_count": verified_count,
        "claim_verification_rate": claim_verification_rate,
        "summary_compression_ratio": compression_ratio,
        "text_char_len": len(text or ""),
        "bert_judge_agreement": bert_judge_agreement,
        "timings": clean_timings,
        "total_latency_s": float(total_latency_s or 0.0),
        "errors_count": len(errors),
        "created_at": datetime.now(timezone.utc),
    }


def _log_to_mlflow(record: dict[str, Any]) -> None:
    if not settings.mlflow_tracking_uri:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        with mlflow.start_run(run_name=f"{record['source']}-{record['mode']}"):
            mlflow.log_params(
                {
                    "source": record["source"],
                    "mode": record["mode"],
                    "title": record["title"][:100],
                    "is_propaganda": str(record["is_propaganda"]),
                }
            )
            metrics = {
                "truth_score": float(record["truth_score"]),
                "total_latency_s": float(record["total_latency_s"]),
                "claims_count": float(record["claims_count"]),
                "claim_verification_rate": float(record["claim_verification_rate"]),
                "summary_compression_ratio": float(record["summary_compression_ratio"]),
                "bert_judge_agreement": 1.0 if record["bert_judge_agreement"] else 0.0,
                "errors_count": float(record["errors_count"]),
            }
            for stage, dur in record.get("timings", {}).items():
                metrics[f"stage_{stage}_s"] = float(dur)
            mlflow.log_metrics(metrics)
    except Exception:
        # Never let MLflow connectivity affect live inference
        pass


def _worker(record: dict[str, Any]) -> None:
    try:
        col = _get_sync_collection()
        col.insert_one(record)
    except Exception:
        pass
    _log_to_mlflow(record)


def log_inference_async(
    title: str,
    text: str,
    result: dict[str, Any],
    source: str = "feed",
    url: str = "",
) -> None:
    """Log live inference output + evaluation metrics in a background thread."""
    try:
        record = _compute_eval_record(
            title=title,
            text=text,
            result=result,
            source=source,
            url=url,
        )
        t = threading.Thread(target=_worker, args=(record,), daemon=True)
        t.start()
    except Exception:
        pass
