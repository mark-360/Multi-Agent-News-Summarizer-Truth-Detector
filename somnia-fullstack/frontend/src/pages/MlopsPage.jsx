import React, { useEffect, useState } from "react";
import { getMlopsOverview } from "../api/client";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const GRAFANA_URL = import.meta.env.VITE_GRAFANA_URL || "";
const PROMETHEUS_URL = import.meta.env.VITE_PROMETHEUS_URL || "";
const MLFLOW_URL = import.meta.env.VITE_MLFLOW_URL || "";
const IS_LOCAL_DOCKER =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");

const TABS = [
  { id: "overview", label: "Live Eval & Metrics" },
  { id: "grafana", label: "Grafana" },
  { id: "prometheus", label: "Prometheus" },
  { id: "mlflow", label: "MLflow" },
];

export default function MlopsPage() {
  const [activeTab, setActiveTab] = useState("overview");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadOverview() {
    setLoading(true);
    setError("");
    try {
      const res = await getMlopsOverview(25);
      setData(res);
    } catch (err) {
      setError(err.message || "Failed to load MLOps metrics.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadOverview();
  }, []);

  const summary = data?.summary || {};
  const stages = Object.entries(data?.stage_latencies || {});
  const maxStage = Math.max(...stages.map(([, v]) => v), 0.1);
  const runs = data?.recent_runs || [];

  return (
    <section style={{ padding: "12px 0" }}>
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "space-between",
          alignItems: "center",
          gap: "12px",
          marginBottom: "16px",
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: "1.4rem" }}>Unified MLOps Hub</h2>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Live model evaluation, latency breakdown, Grafana, Prometheus &amp; MLflow in one place.
          </p>
        </div>
        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`nav-pill${activeTab === t.id ? " active" : ""}`}
              style={{ cursor: "pointer" }}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {activeTab === "overview" && (
        <div>
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: "12px",
            }}
          >
            <span className="muted-note">
              Mode: <strong>{data?.mode || "—"}</strong> · MLflow:{" "}
              <strong>{data?.mlflow_enabled ? "Connected" : "MongoDB-only"}</strong>
            </span>
            <button
              type="button"
              onClick={loadOverview}
              className="nav-pill"
              style={{ cursor: "pointer" }}
            >
              Refresh
            </button>
          </div>

          {error && (
            <p style={{ color: "#c0392b", marginBottom: "12px" }}>{error}</p>
          )}
          {loading && !data ? (
            <p className="muted-note">Loading live MLOps telemetry...</p>
          ) : (
            <>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))",
                  gap: "10px",
                  marginBottom: "20px",
                }}
              >
                <StatCard label="Logged Runs" value={summary.total_logged_runs ?? 0} />
                <StatCard label="Avg Latency" value={`${summary.avg_latency_s ?? 0}s`} />
                <StatCard label="P95 Latency" value={`${summary.p95_latency_s ?? 0}s`} />
                <StatCard label="Avg Truth Score" value={`${summary.avg_truth_score ?? 0}/100`} />
                <StatCard label="Propaganda Rate" value={`${summary.propaganda_rate_pct ?? 0}%`} />
                <StatCard
                  label="BERT vs Judge Agree"
                  value={`${summary.bert_judge_agreement_pct ?? 0}%`}
                />
                <StatCard
                  label="Claims Verified"
                  value={`${summary.claim_verification_rate_pct ?? 0}%`}
                />
                <StatCard
                  label="Summary Compression"
                  value={summary.avg_compression_ratio ?? 0}
                />
                <StatCard label="Error Rate" value={`${summary.error_rate_pct ?? 0}%`} />
              </div>

              {stages.length > 0 && (
                <div
                  style={{
                    border: "1px solid rgba(128,128,128,0.25)",
                    borderRadius: "10px",
                    padding: "14px",
                    marginBottom: "20px",
                  }}
                >
                  <h3 style={{ margin: "0 0 12px", fontSize: "1.05rem" }}>
                    Average Latency by Pipeline Stage (seconds)
                  </h3>
                  <div style={{ display: "grid", gap: "8px" }}>
                    {stages.map(([stage, val]) => (
                      <div key={stage} style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                        <span style={{ width: "160px", fontSize: "0.9rem" }}>{stage}</span>
                        <div
                          style={{
                            flex: 1,
                            height: "14px",
                            background: "rgba(128,128,128,0.15)",
                            borderRadius: "6px",
                            overflow: "hidden",
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.min(100, (val / maxStage) * 100)}%`,
                              height: "100%",
                              background: "#2563eb",
                              borderRadius: "6px",
                            }}
                          />
                        </div>
                        <span style={{ width: "60px", textAlign: "right", fontSize: "0.9rem" }}>
                          {val}s
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div
                style={{
                  border: "1px solid rgba(128,128,128,0.25)",
                  borderRadius: "10px",
                  padding: "14px",
                  overflowX: "auto",
                }}
              >
                <h3 style={{ margin: "0 0 12px", fontSize: "1.05rem" }}>
                  Recent Live Inference &amp; Evaluation Logs
                </h3>
                {runs.length === 0 ? (
                  <p className="muted-note">
                    No inference runs logged yet. Check a URL or sync the feed to populate live logs.
                  </p>
                ) : (
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.88rem" }}>
                    <thead>
                      <tr style={{ textAlign: "left", borderBottom: "1px solid rgba(128,128,128,0.3)" }}>
                        <th style={{ padding: "6px" }}>Title</th>
                        <th style={{ padding: "6px" }}>Source</th>
                        <th style={{ padding: "6px" }}>Truth</th>
                        <th style={{ padding: "6px" }}>Propaganda</th>
                        <th style={{ padding: "6px" }}>BERT=Judge</th>
                        <th style={{ padding: "6px" }}>Claims</th>
                        <th style={{ padding: "6px" }}>Latency</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runs.map((r, idx) => (
                        <tr
                          key={`${r.created_at || idx}-${idx}`}
                          style={{ borderBottom: "1px solid rgba(128,128,128,0.15)" }}
                        >
                          <td style={{ padding: "6px", maxWidth: "280px" }}>
                            {r.title || "(untitled)"}
                          </td>
                          <td style={{ padding: "6px" }}>{r.source}</td>
                          <td style={{ padding: "6px" }}>{r.truth_score}/100</td>
                          <td style={{ padding: "6px" }}>{r.is_propaganda ? "Yes" : "No"}</td>
                          <td style={{ padding: "6px" }}>{r.bert_judge_agreement ? "Yes" : "No"}</td>
                          <td style={{ padding: "6px" }}>
                            {r.verified_claims_count ?? 0}/{r.claims_count ?? 0}
                          </td>
                          <td style={{ padding: "6px" }}>{r.total_latency_s}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </>
          )}
        </div>
      )}

      {activeTab === "grafana" && (
        <EmbeddedPanel
          title="Grafana Dashboards"
          url={GRAFANA_URL || (IS_LOCAL_DOCKER ? "/grafana/" : "")}
          fallbackHint="Grafana runs inside the Docker Compose MLOps stack (http://localhost:3000) and is not hosted on Vercel. Set VITE_GRAFANA_URL to embed a hosted Grafana Cloud dashboard."
        />
      )}
      {activeTab === "prometheus" && (
        <EmbeddedPanel
          title="Prometheus Metrics"
          url={PROMETHEUS_URL || (IS_LOCAL_DOCKER ? "/prometheus/" : "")}
          metricsEndpoint={API_BASE ? `${API_BASE}/metrics` : "/metrics"}
          fallbackHint="Prometheus UI runs inside the Docker Compose MLOps stack (http://localhost:9090). Below is the live raw /metrics feed from your deployed backend."
        />
      )}
      {activeTab === "mlflow" && (
        <EmbeddedPanel
          title="MLflow Experiment Tracking"
          url={MLFLOW_URL || (IS_LOCAL_DOCKER ? "/mlflow/" : "")}
          fallbackHint="MLflow UI runs locally via `mlflow ui --backend-store-uri sqlite:///BERT_Classifier/mlflow.db` (or in Docker Compose at http://localhost:5000). Set VITE_MLFLOW_URL to embed a hosted MLflow server."
        />
      )}
    </section>
  );
}

function StatCard({ label, value }) {
  return (
    <div
      style={{
        border: "1px solid rgba(128,128,128,0.25)",
        borderRadius: "10px",
        padding: "12px",
      }}
    >
      <div className="muted-note" style={{ fontSize: "0.8rem" }}>
        {label}
      </div>
      <div style={{ fontSize: "1.35rem", fontWeight: 700, marginTop: "4px" }}>{value}</div>
    </div>
  );
}

function EmbeddedPanel({ title, url, metricsEndpoint = "", fallbackHint = "" }) {
  const [rawMetrics, setRawMetrics] = useState("");

  useEffect(() => {
    if (url || !metricsEndpoint) return;
    fetch(metricsEndpoint, { headers: { "ngrok-skip-browser-warning": "true" } })
      .then((r) => r.text())
      .then((txt) => {
        const filtered = txt
          .split("\n")
          .filter((l) => l.startsWith("somnia_") && !l.startsWith("#"))
          .join("\n");
        setRawMetrics(filtered || txt.slice(0, 3000));
      })
      .catch(() => setRawMetrics("Could not fetch live /metrics from backend."));
  }, [url, metricsEndpoint]);

  if (!url) {
    return (
      <div
        style={{
          border: "1px solid rgba(128,128,128,0.25)",
          borderRadius: "10px",
          padding: "16px",
        }}
      >
        <h3 style={{ margin: "0 0 8px", fontSize: "1.05rem" }}>{title}</h3>
        <p className="muted-note" style={{ margin: "0 0 12px" }}>
          {fallbackHint}
        </p>
        {metricsEndpoint && (
          <pre
            style={{
              maxHeight: "55vh",
              overflow: "auto",
              padding: "12px",
              borderRadius: "8px",
              background: "rgba(0,0,0,0.06)",
              fontSize: "0.8rem",
              margin: 0,
            }}
          >
            {rawMetrics || "Loading live /metrics..."}
          </pre>
        )}
      </div>
    );
  }

  return (
    <div>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "8px",
        }}
      >
        <span className="muted-note">
          {title} — served via unified portal ({url}).
        </span>
        <a
          href={url}
          target="_blank"
          rel="noreferrer"
          className="nav-pill"
          style={{ textDecoration: "none" }}
        >
          Open in New Tab
        </a>
      </div>
      <iframe
        title={title}
        src={url}
        style={{
          width: "100%",
          height: "75vh",
          border: "1px solid rgba(128,128,128,0.3)",
          borderRadius: "10px",
          background: "#fff",
        }}
      />
    </div>
  );
}
