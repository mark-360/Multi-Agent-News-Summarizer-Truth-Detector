"""Prometheus metrics for FastAPI HTTP traffic and the multi-agent ML pipeline."""

import time
from fastapi import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

HTTP_REQUESTS_TOTAL = Counter(
    "somnia_http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
HTTP_REQUEST_LATENCY = Histogram(
    "somnia_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)
PIPELINE_STAGE_LATENCY = Histogram(
    "somnia_pipeline_stage_duration_seconds",
    "Latency of each multi-agent pipeline stage in seconds",
    ["stage"],
    buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 120),
)
PIPELINE_FAILURES_TOTAL = Counter(
    "somnia_pipeline_failures_total",
    "Count of agent/stage failures (Failure Rate Metric)",
    ["stage"],
)
ARTICLES_ANALYZED_TOTAL = Counter(
    "somnia_articles_analyzed_total",
    "Total articles analyzed by source and propaganda verdict",
    ["source", "is_propaganda"],
)
TRUTH_SCORE_HISTOGRAM = Histogram(
    "somnia_truth_score",
    "Distribution of predicted truth scores (0-100)",
    buckets=(10, 20, 30, 40, 50, 60, 70, 80, 90, 100),
)
DRIFT_TRUTH_SCORE_PSI = Gauge(
    "somnia_drift_truth_score_psi",
    "Population Stability Index for predicted truth scores",
)
DRIFT_PROPAGANDA_RATE_DELTA = Gauge(
    "somnia_drift_propaganda_rate_delta",
    "Absolute shift in propaganda verdict rate vs baseline",
)
FEEDBACK_CORRECTIONS_TOTAL = Counter(
    "somnia_feedback_corrections_total",
    "Total human review labels submitted",
    ["agreed_with_model"],
)


def update_drift_gauges(psi: float, prop_delta: float):
    DRIFT_TRUTH_SCORE_PSI.set(float(psi))
    DRIFT_PROPAGANDA_RATE_DELTA.set(float(prop_delta))


def record_feedback_metric(agreed: bool):
    FEEDBACK_CORRECTIONS_TOTAL.labels(
        agreed_with_model=str(bool(agreed)).lower()
    ).inc()


def record_pipeline_metrics(result, source="feed"):
    timings = result.get("_timings") or {}
    for stage, sec in timings.items():
        PIPELINE_STAGE_LATENCY.labels(stage=stage).observe(float(sec))
    for err in result.get("_errors") or []:
        stage = str(err).split(":", 1)[0].strip() or "unknown"
        PIPELINE_FAILURES_TOTAL.labels(stage=stage).inc()
    ARTICLES_ANALYZED_TOTAL.labels(
        source=source,
        is_propaganda=str(bool(result.get("is_propaganda", False))).lower(),
    ).inc()
    if "truth_score" in result:
        TRUTH_SCORE_HISTOGRAM.observe(float(result["truth_score"]))


async def prometheus_middleware(request, call_next):
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - t0
    HTTP_REQUESTS_TOTAL.labels(
        method=request.method,
        path=path,
        status=str(response.status_code),
    ).inc()
    HTTP_REQUEST_LATENCY.labels(method=request.method, path=path).observe(elapsed)
    return response


def metrics_response():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
