"""MLOps overview, live Prometheus telemetry, and MLflow experiment reader API."""

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, Query, Response
from prometheus_client import REGISTRY

from ..config import settings
from ..db import get_db
from ..metrics import record_feedback_metric, update_drift_gauges
from ..schemas import FeedbackItem, FeedbackRequest
from ..services.drift_monitor import compute_drift_report

router = APIRouter(prefix="/api/mlops", tags=["mlops"])

REPO_ROOT = Path(__file__).resolve().parents[4]

MLFLOW_DATABASES = [
    ("bert", "BERT Propaganda Classifier", REPO_ROOT / "BERT_Classifier" / "mlflow.db"),
    ("t5_local", "T5 Summarizer (Local Baselines & LR Screen)", REPO_ROOT / "T5_Summarizer" / "mlflow.db"),
    ("t5_colab", "T5 Summarizer (Colab L4 Final & Official Test)", REPO_ROOT / "T5_Summarizer" / "mlflow_t5.db"),
    ("gemma4", "Gemma 4 Propaganda Detector (ProBel LoRA)", REPO_ROOT / "Gemma_Propaganda_Detector" / "mlflow_gemma4.db"),
]


def _read_mlflow_db(db_path):
    if not db_path.exists():
        return None, f"Database file not found: {db_path.name}"
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = con.execute(
            "SELECT run_uuid, name, status, start_time, end_time FROM runs ORDER BY start_time DESC"
        ).fetchall()
        runs = []
        for uid, name, status, start_ms, end_ms in rows:
            params = dict(con.execute("SELECT key, value FROM params WHERE run_uuid=?", (uid,)).fetchall())
            metrics = {
                k: round(float(v), 4)
                for k, v in con.execute("SELECT key, value FROM metrics WHERE run_uuid=?", (uid,)).fetchall()
            }
            dur_s = round((end_ms - start_ms) / 1000.0, 1) if (start_ms and end_ms and end_ms >= start_ms) else None
            runs.append(
                {
                    "run_id": uid[:8],
                    "name": name or uid[:8],
                    "status": status,
                    "duration_s": dur_s,
                    "params": params,
                    "metrics": metrics,
                }
            )
        con.close()
        return runs, None
    except Exception as exc:
        return None, str(exc)


def _read_prometheus_registry():
    http_counts = {}
    http_sums = {}
    http_statuses = {}
    stage_counts = {}
    stage_sums = {}
    articles = []
    failures = []
    truth_count = 0.0
    truth_sum = 0.0

    for family in REGISTRY.collect():
        name = family.name
        for sample in family.samples:
            sname = sample.name
            labels = sample.labels
            val = float(sample.value)

            if name == "somnia_http_requests":
                if sname.endswith("_total"):
                    key = (labels.get("method", ""), labels.get("path", ""), labels.get("status", ""))
                    http_statuses[key] = int(val)
            elif name == "somnia_http_request_duration_seconds":
                key = (labels.get("method", ""), labels.get("path", ""))
                if sname.endswith("_count"):
                    http_counts[key] = val
                elif sname.endswith("_sum"):
                    http_sums[key] = val
            elif name == "somnia_pipeline_stage_duration_seconds":
                stage = labels.get("stage", "")
                if sname.endswith("_count"):
                    stage_counts[stage] = val
                elif sname.endswith("_sum"):
                    stage_sums[stage] = val
            elif name == "somnia_articles_analyzed" and sname.endswith("_total"):
                articles.append(
                    {
                        "source": labels.get("source", ""),
                        "is_propaganda": labels.get("is_propaganda", "") == "true",
                        "count": int(val),
                    }
                )
            elif name == "somnia_pipeline_failures" and sname.endswith("_total"):
                failures.append({"stage": labels.get("stage", ""), "count": int(val)})
            elif name == "somnia_truth_score":
                if sname.endswith("_count"):
                    truth_count = val
                elif sname.endswith("_sum"):
                    truth_sum = val

    http_routes = []
    for (method, path), cnt in sorted(http_counts.items(), key=lambda x: -x[1]):
        total_s = http_sums.get((method, path), 0.0)
        avg_ms = round((total_s / cnt) * 1000.0, 1) if cnt > 0 else 0.0
        statuses = {
            st: c for (m, p, st), c in http_statuses.items() if m == method and p == path
        }
        http_routes.append(
            {
                "method": method,
                "path": path,
                "requests": int(cnt),
                "avg_latency_ms": avg_ms,
                "statuses": statuses,
            }
        )

    pipeline_stages = []
    for stage, cnt in stage_counts.items():
        total_s = stage_sums.get(stage, 0.0)
        pipeline_stages.append(
            {
                "stage": stage,
                "runs": int(cnt),
                "avg_s": round(total_s / cnt, 2) if cnt > 0 else 0.0,
                "total_s": round(total_s, 2),
            }
        )
    pipeline_stages.sort(key=lambda x: x["avg_s"], reverse=True)

    return {
        "http_routes": http_routes,
        "pipeline_stages": pipeline_stages,
        "articles": articles,
        "failures": failures,
        "truth_score_avg": round(truth_sum / truth_count, 1) if truth_count > 0 else None,
        "truth_score_count": int(truth_count),
    }


@router.get("/overview")
async def mlops_overview(limit: int = Query(default=25, ge=1, le=100)):
    db = get_db()
    col = db["inference_logs"]

    total_runs = await col.count_documents({})
    cursor = col.find({}, {"_id": 0}).sort("created_at", -1).limit(limit)
    recent_docs = await cursor.to_list(length=limit)

    all_cursor = (
        col.find(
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
        )
        .sort("created_at", -1)
        .limit(500)
    )
    sample = await all_cursor.to_list(length=500)

    n = len(sample)
    if n > 0:
        latencies = sorted(float(d.get("total_latency_s", 0.0)) for d in sample)
        avg_latency = round(sum(latencies) / n, 2)
        p95_idx = min(int(0.95 * (n - 1)), n - 1)
        p95_latency = round(latencies[p95_idx], 2)
        avg_truth = round(sum(float(d.get("truth_score", 0)) for d in sample) / n, 1)
        prop_rate = round(100.0 * sum(1 for d in sample if d.get("is_propaganda")) / n, 1)
        agreement_rate = round(100.0 * sum(1 for d in sample if d.get("bert_judge_agreement")) / n, 1)
        avg_claim_verif = round(
            100.0 * sum(float(d.get("claim_verification_rate", 0.0)) for d in sample) / n, 1
        )
        avg_compression = round(
            sum(float(d.get("summary_compression_ratio", 0.0)) for d in sample) / n, 3
        )
        error_rate = round(100.0 * sum(1 for d in sample if d.get("errors_count", 0) > 0) / n, 1)

        stage_totals = {}
        for d in sample:
            for stage, val in (d.get("timings") or {}).items():
                if isinstance(val, (int, float)):
                    stage_totals.setdefault(stage, []).append(float(val))
        stage_latencies = {
            stage: round(sum(vals) / len(vals), 2) for stage, vals in stage_totals.items() if vals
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
        "mlflow_enabled": True,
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


@router.get("/prometheus")
async def mlops_prometheus():
    return _read_prometheus_registry()


@router.get("/mlflow")
async def mlops_mlflow():
    experiments = []
    for key, label, db_path in MLFLOW_DATABASES:
        runs, err = _read_mlflow_db(db_path)
        experiments.append(
            {
                "id": key,
                "label": label,
                "db_file": str(db_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "error": err,
                "runs": runs or [],
            }
        )
    return {"experiments": experiments}


@router.get("/drift")
async def mlops_drift():
    db = get_db()
    logs = (
        await db["inference_logs"]
        .find({}, {"_id": 0})
        .sort("created_at", -1)
        .limit(200)
        .to_list(length=200)
    )
    feedback_docs = (
        await db["feedback"]
        .find({}, {"_id": 0})
        .sort("created_at", -1)
        .limit(500)
        .to_list(length=500)
    )
    report = compute_drift_report(logs, feedback_docs)
    update_drift_gauges(report["truth_score_psi"], report["propaganda_rate_delta"])
    return report


@router.post("/feedback", response_model=FeedbackItem)
async def submit_feedback(payload: FeedbackRequest):
    db = get_db()
    agreed = payload.model_is_propaganda == payload.human_is_propaganda
    doc = {
        "id": uuid.uuid4().hex[:12],
        "title": payload.title.strip(),
        "text": payload.text.strip(),
        "url": payload.url.strip(),
        "model_is_propaganda": bool(payload.model_is_propaganda),
        "model_truth_score": int(payload.model_truth_score),
        "human_is_propaganda": bool(payload.human_is_propaganda),
        "agreed_with_model": bool(agreed),
        "reviewer_note": payload.reviewer_note.strip(),
        "exported_for_retrain": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await db["feedback"].insert_one(doc)
    record_feedback_metric(agreed)
    return FeedbackItem(**{k: v for k, v in doc.items() if k != "_id"})


@router.get("/feedback")
async def list_feedback(limit: int = Query(default=30, ge=1, le=100)):
    db = get_db()
    col = db["feedback"]
    docs = (
        await col.find({}, {"_id": 0})
        .sort("created_at", -1)
        .limit(limit)
        .to_list(length=limit)
    )
    all_docs = (
        await col.find({}, {"_id": 0, "agreed_with_model": 1, "exported_for_retrain": 1})
        .limit(1000)
        .to_list(length=1000)
    )
    total = len(all_docs)
    agreed_count = sum(1 for d in all_docs if d.get("agreed_with_model"))
    corrections_count = total - agreed_count
    unexported_count = sum(1 for d in all_docs if not d.get("exported_for_retrain"))
    agreement_pct = round(100.0 * agreed_count / total, 1) if total > 0 else 0.0

    for doc in docs:
        dt = doc.get("created_at")
        if hasattr(dt, "isoformat"):
            doc["created_at"] = dt.isoformat()

    return {
        "summary": {
            "total_reviews": total,
            "corrections_count": corrections_count,
            "unexported_count": unexported_count,
            "model_agreement_pct": agreement_pct,
        },
        "items": docs,
    }


@router.get("/feedback/export")
async def export_feedback(mark_exported: bool = Query(default=False)):
    db = get_db()
    col = db["feedback"]
    docs = (
        await col.find({}, {"_id": 0})
        .sort("created_at", 1)
        .to_list(length=5000)
    )

    lines = []
    exported_ids = []
    for doc in docs:
        text = str(doc.get("text") or doc.get("title") or "").strip()
        human_prop = bool(doc.get("human_is_propaganda"))
        created_at = doc.get("created_at")
        if hasattr(created_at, "isoformat"):
            created_at = created_at.isoformat()
        row = {
            "id": str(doc.get("id") or ""),
            "title": str(doc.get("title") or ""),
            "text": text,
            "url": str(doc.get("url") or ""),
            "label": 1 if human_prop else 0,
            "is_propaganda": human_prop,
            "model_was_right": bool(doc.get("agreed_with_model")),
            "reviewer_note": str(doc.get("reviewer_note") or ""),
            "created_at": str(created_at or ""),
        }
        lines.append(json.dumps(row, ensure_ascii=False))
        if doc.get("id"):
            exported_ids.append(doc["id"])

    if mark_exported and exported_ids:
        await col.update_many(
            {"id": {"$in": exported_ids}},
            {"$set": {"exported_for_retrain": True}},
        )

    return Response(
        content="\n".join(lines),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": "attachment; filename=feedback_retrain.jsonl"},
    )
