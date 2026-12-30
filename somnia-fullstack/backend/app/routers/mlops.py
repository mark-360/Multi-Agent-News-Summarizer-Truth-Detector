"""MLOps overview & live model evaluation API."""

from fastapi import APIRouter, Query

from ..config import settings
from ..db import get_db

router = APIRouter(prefix="/api/mlops", tags=["mlops"])


@router.get("/overview")
async def mlops_overview(limit: int = Query(default=25, ge=1, le=100)):
    db = get_db()
    col = db["inference_logs"]

    total_runs = await col.count_documents({})
    cursor = col.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    recent_docs = await cursor.to_list(length=limit)

    # Aggregate summary metrics across recent/all logs
    all_cursor = col.find(
        {},
        {
            "_id": 0,
            "truth_score": 1,
            "is_propaganda": 1,
            "total_latency_s": 1,
            "claim_verification_rate": 1,
            "summary_compression_ratio": 1,
            "bert_judge_agreement": 1,
            "errors_count": 1,
            "timings": 1,
        },
    ).sort("created_at", -1).limit(500)
    sample = await all_cursor.to_list(length=500)

    n = len(sample)
    if n > 0:
        latencies = sorted(float(d.get("total_latency_s", 0.0)) for d in sample)
        avg_latency = round(sum(latencies) / n, 2)
        p95_idx = min(int(0.95 * (n - 1)), n - 1)
        p95_latency = round(latencies[p95_idx], 2)
        avg_truth = round(sum(float(d.get("truth_score", 0)) for d in sample) / n, 1)
        prop_rate = round(
            100.0 * sum(1 for d in sample if d.get("is_propaganda")) / n, 1
        )
        agreement_rate = round(
            100.0 * sum(1 for d in sample if d.get("bert_judge_agreement")) / n, 1
        )
        avg_claim_verif = round(
            100.0 * sum(float(d.get("claim_verification_rate", 0.0)) for d in sample) / n, 1
        )
        avg_compression = round(
            sum(float(d.get("summary_compression_ratio", 0.0)) for d in sample) / n, 3
        )
        error_rate = round(
            100.0 * sum(1 for d in sample if d.get("errors_count", 0) > 0) / n, 1
        )

        stage_totals: dict[str, list[float]] = {}
        for d in sample:
            for stage, val in (d.get("timings") or {}).items():
                if isinstance(val, (int, float)):
                    stage_totals.setdefault(stage, []).append(float(val))
        stage_latencies = {
            stage: round(sum(vals) / len(vals), 2)
            for stage, vals in stage_totals.items()
            if vals
        }
    else:
        avg_latency = 0.0
        p95_latency = 0.0
        avg_truth = 0.0
        prop_rate = 0.0
        agreement_rate = 0.0
        avg_claim_verif = 0.0
        avg_compression = 0.0
        error_rate = 0.0
        stage_latencies = {}

    events_count = await db["events"].count_documents({})
    checks_count = await db["url_checks"].count_documents({})

    for doc in recent_docs:
        dt = doc.get("created_at")
        if hasattr(dt, "isoformat"):
            doc["created_at"] = dt.isoformat()

    return {
        "mode": "mock" if settings.use_fake_models else "real_ml",
        "mlflow_enabled": bool(settings.mlflow_tracking_uri),
        "summary": {
            "total_logged_runs": total_runs,
            "events_in_db": events_count,
            "url_checks_in_db": checks_count,
            "avg_latency_s": avg_latency,
            "p95_latency_s": p95_latency,
            "avg_truth_score": avg_truth,
            "propaganda_rate_pct": prop_rate,
            "bert_judge_agreement_pct": agreement_rate,
            "claim_verification_rate_pct": avg_claim_verif,
            "avg_compression_ratio": avg_compression,
            "error_rate_pct": error_rate,
        },
        "stage_latencies": stage_latencies,
        "recent_runs": recent_docs,
    }
