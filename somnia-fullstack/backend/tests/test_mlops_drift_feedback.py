"""Unit and API tests for MLOps drift detection, feedback loop, and retraining staging script."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.main import app
from app.routers import mlops as mlops_router
from app.services.drift_monitor import compute_drift_report, compute_psi


class _FakeCursor:
    def __init__(self, docs: list[dict[str, Any]]):
        self._docs = list(docs)

    def sort(self, key: str, direction: int = 1):
        self._docs.sort(key=lambda d: str(d.get(key, "")), reverse=(direction < 0))
        return self

    def limit(self, count: int):
        self._docs = self._docs[:count]
        return self

    async def to_list(self, length: int | None = None):
        if length is None:
            return list(self._docs)
        return list(self._docs[:length])


class _FakeUpdateResult:
    def __init__(self, modified_count: int):
        self.modified_count = modified_count


class _FakeCollection:
    def __init__(self, initial: list[dict[str, Any]] | None = None):
        self.docs: list[dict[str, Any]] = [dict(d) for d in (initial or [])]

    async def insert_one(self, doc: dict[str, Any]):
        self.docs.append(dict(doc))

    def find(self, _query: dict[str, Any] | None = None, projection: dict[str, int] | None = None):
        projected = []
        for doc in self.docs:
            if projection and any(v == 1 for k, v in projection.items() if k != "_id"):
                row = {k: doc[k] for k, v in projection.items() if v == 1 and k in doc}
            else:
                row = {k: v for k, v in doc.items() if not (projection and projection.get(k) == 0)}
            projected.append(row)
        return _FakeCursor(projected)

    async def update_many(self, query: dict[str, Any], update: dict[str, Any]):
        target_ids = set((query.get("id") or {}).get("$in") or [])
        to_set = update.get("$set") or {}
        count = 0
        for doc in self.docs:
            if doc.get("id") in target_ids:
                doc.update(to_set)
                count += 1
        return _FakeUpdateResult(count)


class _FakeDB:
    def __init__(self, inference_logs: list[dict[str, Any]] | None = None):
        self.collections = {
            "inference_logs": _FakeCollection(inference_logs),
            "feedback": _FakeCollection(),
        }

    def __getitem__(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection())


def _make_log(truth_score: int, is_prop: bool, char_len: int = 1000, latency: float = 5.0, idx: int = 0):
    return {
        "truth_score": truth_score,
        "is_propaganda": is_prop,
        "text_char_len": char_len,
        "total_latency_s": latency,
        "errors_count": 0,
        "created_at": f"2026-12-31T08:{idx:02d}:00+00:00",
    }


def test_compute_psi_identical_and_shifted():
    base = [0.2, 0.2, 0.2, 0.2, 0.2]
    assert compute_psi(base, base) == 0.0
    shifted = [0.7, 0.2, 0.05, 0.03, 0.02]
    assert compute_psi(base, shifted) > 0.25


def test_drift_report_stable_distributions():
    logs = [_make_log(70 if i % 2 == 0 else 30, i % 2 == 1, char_len=1000, idx=i) for i in range(20)]
    report = compute_drift_report(logs)
    assert report["baseline_source"] == "historical_runs"
    assert report["status"] == "stable"
    assert report["truth_score_psi"] == 0.0
    assert report["propaganda_rate_delta"] == 0.0
    assert report["retraining_recommended"] is False


def test_drift_report_significant_truth_and_propaganda_shift():
    # Ordered newest-first: recent 10 are heavily shifted vs baseline 10
    recent = [_make_log(10, True, char_len=1000, latency=75.0, idx=20 - i) for i in range(10)]
    baseline = [_make_log(90, False, char_len=1000, latency=10.0, idx=10 - i) for i in range(10)]
    report = compute_drift_report(recent + baseline)
    assert report["status"] == "significant_drift"
    assert report["truth_score_psi"] >= 0.25
    assert report["propaganda_rate_delta"] >= 0.20
    assert report["sla_breach_rate_pct"] == 100.0
    assert report["retraining_recommended"] is True
    assert len(report["reasons"]) >= 2


def test_drift_report_feedback_disagreement_triggers_retrain():
    logs = [_make_log(70, False, idx=i) for i in range(20)]
    feedback = [{"agreed_with_model": False} for _ in range(3)] + [
        {"agreed_with_model": True} for _ in range(2)
    ]
    report = compute_drift_report(logs, feedback_docs=feedback)
    assert report["status"] == "stable"
    assert report["corrections_count"] == 3
    assert report["disagreement_rate_pct"] == 60.0
    assert report["retraining_recommended"] is True


def test_feedback_drift_export_and_metrics_api(monkeypatch):
    recent = [_make_log(15, True, char_len=1800, latency=12.0, idx=20 - i) for i in range(10)]
    baseline = [_make_log(85, False, char_len=900, latency=8.0, idx=10 - i) for i in range(10)]
    fake_db = _FakeDB(inference_logs=recent + baseline)
    monkeypatch.setattr(mlops_router, "get_db", lambda: fake_db)

    client = TestClient(app)

    r1 = client.post(
        "/api/mlops/feedback",
        json={
            "title": "Sample Headline",
            "text": "Sample article body for retraining.",
            "url": "https://example.com/story",
            "model_is_propaganda": False,
            "model_truth_score": 82,
            "human_is_propaganda": True,
            "reviewer_note": "Loaded framing missed",
        },
    )
    assert r1.status_code == 200
    created = r1.json()
    assert created["agreed_with_model"] is False
    assert created["exported_for_retrain"] is False

    r_list = client.get("/api/mlops/feedback")
    assert r_list.status_code == 200
    fb_data = r_list.json()
    assert fb_data["summary"]["total_reviews"] == 1
    assert fb_data["summary"]["corrections_count"] == 1
    assert fb_data["summary"]["unexported_count"] == 1

    r_drift = client.get("/api/mlops/drift")
    assert r_drift.status_code == 200
    drift = r_drift.json()
    assert drift["status"] == "significant_drift"
    assert drift["retraining_recommended"] is True

    r_export = client.get("/api/mlops/feedback/export?mark_exported=true")
    assert r_export.status_code == 200
    rows = [json.loads(line) for line in r_export.text.splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["label"] == 1
    assert rows[0]["model_was_right"] is False

    r_after = client.get("/api/mlops/feedback")
    assert r_after.json()["summary"]["unexported_count"] == 0

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "somnia_drift_truth_score_psi" in r_metrics.text
    assert "somnia_drift_propaganda_rate_delta" in r_metrics.text
    assert "somnia_feedback_corrections_total" in r_metrics.text


def test_retrain_from_feedback_script_dedup_and_threshold(tmp_path: Path):
    script_path = REPO_ROOT / "scripts" / "retrain_from_feedback.py"
    spec = importlib.util.spec_from_file_location("retrain_from_feedback", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    jsonl_path = tmp_path / "feedback.jsonl"
    out_csv = tmp_path / "retrain.csv"
    rows = [
        {"text": "First unique article text.", "label": 1, "title": "A"},
        {"text": "first   unique article text.", "label": 1, "title": "A dup"},
        {"text": "Second unique article text.", "label": 0, "title": "B"},
        {"text": "", "label": 1, "title": ""},
        {"text": "Bad label row", "label": 2, "title": "Bad"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    # Below threshold -> skipped
    skipped = mod.run_retrain_pipeline(
        feedback_jsonl=jsonl_path, output_csv=out_csv, min_samples=3
    )
    assert skipped["status"] == "skipped_below_threshold"
    assert skipped["valid_unique_count"] == 2
    assert skipped["invalid_count"] == 2
    assert not out_csv.exists()

    # Meets threshold -> staged CSV written
    staged = mod.run_retrain_pipeline(
        feedback_jsonl=jsonl_path, output_csv=out_csv, min_samples=2
    )
    assert staged["status"] == "staged"
    assert staged["wrote_csv"] is True
    assert out_csv.exists()
    with out_csv.open("r", encoding="utf-8") as handle:
        written = list(csv.DictReader(handle))
    assert len(written) == 2
