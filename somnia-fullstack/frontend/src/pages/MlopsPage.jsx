import React, { useEffect, useState } from "react";
import { getMlopsMlflow, getMlopsOverview, getMlopsPrometheus } from "../api/client";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

const TABS = [
  { id: "overview", label: "Live Eval & Metrics" },
  { id: "grafana", label: "Telemetry Dashboard" },
  { id: "prometheus", label: "Prometheus" },
  { id: "mlflow", label: "MLflow Experiments" },
];

const CARD = {
  background: "#ffffff",
  border: "1px solid #d4e0ef",
  borderRadius: "10px",
  padding: "14px 16px",
  marginBottom: "16px",
};

const SECTION_HEADING = {
  margin: "0 0 12px",
  fontSize: "0.82rem",
  letterSpacing: "0.06em",
  textTransform: "uppercase",
  color: "#435c7c",
};

export default function MlopsPage() {
  const [activeTab, setActiveTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [prom, setProm] = useState(null);
  const [mlflow, setMlflow] = useState(null);
  const [selectedExp, setSelectedExp] = useState("bert");
  const [showRawProm, setShowRawProm] = useState(false);
  const [rawProm, setRawProm] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadAll() {
    setLoading(true);
    setError("");
    try {
      const [ov, pr, ml] = await Promise.all([
        getMlopsOverview(25),
        getMlopsPrometheus(),
        getMlopsMlflow(),
      ]);
      setOverview(ov);
      setProm(pr);
      setMlflow(ml);
    } catch (err) {
      setError(err.message || "Failed to connect to backend MLOps endpoints.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadAll();
  }, []);

  async function toggleRawMetrics() {
    const next = !showRawProm;
    setShowRawProm(next);
    if (next && !rawProm) {
      try {
        const res = await fetch(`${API_BASE}/metrics`, {
          headers: { "ngrok-skip-browser-warning": "true" },
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const text = await res.text();
        setRawProm(text);
      } catch (err) {
        setRawProm(`Error fetching /metrics: ${err.message}`);
      }
    }
  }

  const summary = overview?.summary || {};
  const runs = overview?.recent_runs || [];
  const stages = Object.entries(overview?.stage_latencies || {});
  const maxStage = Math.max(...stages.map(([, v]) => v), 0.1);

  return (
    <section style={{ padding: "8px 0" }}>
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
          <h2 style={{ margin: 0, fontSize: "1.35rem", color: "#223650" }}>MLOps Observatory</h2>
          <p className="muted-note" style={{ margin: "4px 0 0" }}>
            Live backend telemetry, Prometheus counters, and tracked MLflow experiments.
          </p>
        </div>
        <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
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
          <button type="button" onClick={loadAll} className="nav-pill" style={{ cursor: "pointer" }}>
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div
          style={{
            ...CARD,
            borderColor: "#e5a3a3",
            background: "#fdf2f2",
            color: "#9b2c2c",
          }}
        >
          <strong>Backend MLOps Error:</strong> {error}
        </div>
      )}

      {loading && !overview ? (
        <p className="muted-note">Loading live telemetry from backend...</p>
      ) : (
        <>
          {activeTab === "overview" && (
            <OverviewTab
              overview={overview}
              summary={summary}
              stages={stages}
              maxStage={maxStage}
              runs={runs}
            />
          )}

          {activeTab === "grafana" && (
            <TelemetryDashboardTab overview={overview} prom={prom} runs={runs} />
          )}

          {activeTab === "prometheus" && (
            <PrometheusTab
              prom={prom}
              showRaw={showRawProm}
              rawProm={rawProm}
              onToggleRaw={toggleRawMetrics}
            />
          )}

          {activeTab === "mlflow" && (
            <MlflowTab
              mlflow={mlflow}
              selectedExp={selectedExp}
              onSelectExp={setSelectedExp}
            />
          )}
        </>
      )}
    </section>
  );
}

function StatCard({ label, value, accent }) {
  return (
    <div
      style={{
        background: "#f7faff",
        border: "1px solid #d4e0ef",
        borderRadius: "10px",
        padding: "12px 14px",
      }}
    >
      <div style={{ fontSize: "0.75rem", textTransform: "uppercase", letterSpacing: "0.05em", color: "#5c7494" }}>
        {label}
      </div>
      <div style={{ fontSize: "1.35rem", fontWeight: 700, marginTop: "4px", color: accent || "#1e324b" }}>
        {value}
      </div>
    </div>
  );
}

function OverviewTab({ overview, summary, stages, maxStage, runs }) {
  return (
    <div>
      <div style={{ marginBottom: "12px" }}>
        <span className="muted-note">
          Backend Mode: <strong>{overview?.mode || "unavailable"}</strong> · Events Cached:{" "}
          <strong>{summary.events_in_db ?? 0}</strong> · URL Checks:{" "}
          <strong>{summary.url_checks_in_db ?? 0}</strong>
        </span>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))",
          gap: "10px",
          marginBottom: "16px",
        }}
      >
        <StatCard label="Logged Runs" value={summary.total_logged_runs ?? 0} />
        <StatCard label="Avg Latency" value={`${summary.avg_latency_s ?? 0}s`} />
        <StatCard label="P95 Latency" value={`${summary.p95_latency_s ?? 0}s`} />
        <StatCard label="Avg Truth Score" value={`${summary.avg_truth_score ?? 0}/100`} accent="#2b6b5d" />
        <StatCard label="Propaganda Rate" value={`${summary.propaganda_rate_pct ?? 0}%`} accent="#b44b4b" />
        <StatCard label="Claims Verified" value={`${summary.claim_verification_rate_pct ?? 0}%`} />
        <StatCard label="Error Rate" value={`${summary.error_rate_pct ?? 0}%`} />
      </div>

      {stages.length > 0 && (
        <div style={CARD}>
          <h3 style={SECTION_HEADING}>Average Latency by Pipeline Stage</h3>
          <div style={{ display: "grid", gap: "8px" }}>
            {stages.map(([stage, val]) => (
              <div key={stage} style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <span style={{ width: "175px", fontSize: "0.88rem", color: "#2b4260", fontWeight: 500 }}>
                  {stage}
                </span>
                <div
                  style={{
                    flex: 1,
                    height: "14px",
                    background: "#eaf1fa",
                    borderRadius: "6px",
                    overflow: "hidden",
                  }}
                >
                  <div
                    style={{
                      width: `${Math.min(100, (val / maxStage) * 100)}%`,
                      height: "100%",
                      background: "#6b93c4",
                      borderRadius: "6px",
                    }}
                  />
                </div>
                <span style={{ width: "64px", textAlign: "right", fontSize: "0.88rem", fontWeight: 600 }}>
                  {val}s
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div style={{ ...CARD, overflowX: "auto" }}>
        <h3 style={SECTION_HEADING}>Recent Live Inference Logs</h3>
        {runs.length === 0 ? (
          <p className="muted-note">No inference runs logged yet. Check a URL or sync the feed to record runs.</p>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.87rem" }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #d4e0ef", color: "#435c7c" }}>
                <th style={{ padding: "8px 6px" }}>Title</th>
                <th style={{ padding: "8px 6px" }}>Source</th>
                <th style={{ padding: "8px 6px" }}>Truth</th>
                <th style={{ padding: "8px 6px" }}>Verdict</th>
                <th style={{ padding: "8px 6px" }}>Claims</th>
                <th style={{ padding: "8px 6px" }}>Latency</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r, idx) => (
                <tr key={`${r.created_at || idx}-${idx}`} style={{ borderBottom: "1px solid #edf2f8" }}>
                  <td style={{ padding: "8px 6px", maxWidth: "280px" }}>{r.title || "(untitled)"}</td>
                  <td style={{ padding: "8px 6px" }}>{r.source}</td>
                  <td style={{ padding: "8px 6px", fontWeight: 600 }}>{r.truth_score}/100</td>
                  <td style={{ padding: "8px 6px" }}>
                    <span
                      style={{
                        padding: "2px 8px",
                        borderRadius: "6px",
                        fontSize: "0.78rem",
                        fontWeight: 600,
                        background: r.is_propaganda ? "#fbeaea" : "#e7f4f0",
                        color: r.is_propaganda ? "#a63a3a" : "#25695b",
                      }}
                    >
                      {r.is_propaganda ? "Propaganda" : "Not Propaganda"}
                    </span>
                  </td>
                  <td style={{ padding: "8px 6px" }}>
                    {r.verified_claims_count ?? 0}/{r.claims_count ?? 0}
                  </td>
                  <td style={{ padding: "8px 6px" }}>{r.total_latency_s}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

function TelemetryDashboardTab({ overview, prom, runs }) {
  const ordered = [...runs].reverse();
  const maxLat = Math.max(...ordered.map((r) => Number(r.total_latency_s || 0)), 1);

  const buckets = [
    { label: "0–39", count: 0, color: "#c96262" },
    { label: "40–69", count: 0, color: "#d69e4e" },
    { label: "70–84", count: 0, color: "#6b93c4" },
    { label: "85–100", count: 0, color: "#3d8a78" },
  ];
  for (const r of runs) {
    const s = Number(r.truth_score ?? 0);
    if (s < 40) buckets[0].count += 1;
    else if (s < 70) buckets[1].count += 1;
    else if (s < 85) buckets[2].count += 1;
    else buckets[3].count += 1;
  }
  const maxBucket = Math.max(...buckets.map((b) => b.count), 1);

  const promStages = prom?.pipeline_stages || [];
  const totalFailures = (prom?.failures || []).reduce((acc, f) => acc + f.count, 0);

  return (
    <div>
      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
          gap: "10px",
          marginBottom: "16px",
        }}
      >
        <StatCard
          label="Live Session Runs"
          value={prom?.truth_score_count ?? 0}
        />
        <StatCard
          label="Session Avg Truth"
          value={prom?.truth_score_avg != null ? `${prom.truth_score_avg}/100` : "No runs yet"}
          accent="#2b6b5d"
        />
        <StatCard
          label="Session Failures"
          value={totalFailures}
          accent={totalFailures > 0 ? "#b44b4b" : "#2b6b5d"}
        />
        <StatCard
          label="Tracked HTTP Routes"
          value={(prom?.http_routes || []).length}
        />
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "16px" }}>
        <div style={CARD}>
          <h3 style={SECTION_HEADING}>Latency Trend Across Recent Runs (s)</h3>
          {ordered.length === 0 ? (
            <p className="muted-note">No runs recorded yet.</p>
          ) : (
            <div style={{ display: "flex", alignItems: "flex-end", gap: "6px", height: "150px", paddingTop: "12px" }}>
              {ordered.map((r, i) => {
                const lat = Number(r.total_latency_s || 0);
                const pct = Math.max(6, (lat / maxLat) * 100);
                return (
                  <div
                    key={i}
                    title={`${r.title || "Run"} — ${lat}s`}
                    style={{
                      flex: 1,
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      height: "100%",
                      justifyContent: "flex-end",
                    }}
                  >
                    <span style={{ fontSize: "0.7rem", color: "#435c7c", marginBottom: "4px" }}>
                      {lat > 0 ? `${Math.round(lat)}s` : "0s"}
                    </span>
                    <div
                      style={{
                        width: "100%",
                        maxWidth: "34px",
                        height: `${pct}%`,
                        background: r.is_propaganda ? "#c96262" : "#6b93c4",
                        borderRadius: "6px 6px 2px 2px",
                      }}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div style={CARD}>
          <h3 style={SECTION_HEADING}>Truth Score Distribution</h3>
          {runs.length === 0 ? (
            <p className="muted-note">No runs recorded yet.</p>
          ) : (
            <div style={{ display: "grid", gap: "10px", marginTop: "8px" }}>
              {buckets.map((b) => (
                <div key={b.label} style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                  <span style={{ width: "60px", fontSize: "0.86rem", color: "#2b4260", fontWeight: 600 }}>
                    {b.label}
                  </span>
                  <div style={{ flex: 1, height: "16px", background: "#eaf1fa", borderRadius: "6px", overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${(b.count / maxBucket) * 100}%`,
                        height: "100%",
                        background: b.color,
                        borderRadius: "6px",
                      }}
                    />
                  </div>
                  <span style={{ width: "36px", textAlign: "right", fontSize: "0.86rem", fontWeight: 600 }}>
                    {b.count}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <div style={CARD}>
        <h3 style={SECTION_HEADING}>Current Session Stage Breakdown (Live Prometheus Registry)</h3>
        {promStages.length === 0 ? (
          <p className="muted-note">No pipeline runs completed in the current backend session yet.</p>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.88rem" }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #d4e0ef", color: "#435c7c" }}>
                <th style={{ padding: "8px 6px" }}>Stage</th>
                <th style={{ padding: "8px 6px" }}>Runs</th>
                <th style={{ padding: "8px 6px" }}>Avg Latency</th>
                <th style={{ padding: "8px 6px" }}>Cumulative</th>
              </tr>
            </thead>
            <tbody>
              {promStages.map((s) => (
                <tr key={s.stage} style={{ borderBottom: "1px solid #edf2f8" }}>
                  <td style={{ padding: "8px 6px", fontWeight: 600 }}>{s.stage}</td>
                  <td style={{ padding: "8px 6px" }}>{s.runs}</td>
                  <td style={{ padding: "8px 6px" }}>{s.avg_s}s</td>
                  <td style={{ padding: "8px 6px" }}>{s.total_s}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}

function PrometheusTab({ prom, showRaw, rawProm, onToggleRaw }) {
  const routes = prom?.http_routes || [];
  const stages = prom?.pipeline_stages || [];
  const failures = prom?.failures || [];

  return (
    <div>
      <div style={{ ...CARD, overflowX: "auto" }}>
        <h3 style={SECTION_HEADING}>HTTP Endpoint Traffic &amp; Latency</h3>
        {routes.length === 0 ? (
          <p className="muted-note">No HTTP requests recorded in current session yet.</p>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.88rem" }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #d4e0ef", color: "#435c7c" }}>
                <th style={{ padding: "8px 6px" }}>Method</th>
                <th style={{ padding: "8px 6px" }}>Endpoint</th>
                <th style={{ padding: "8px 6px" }}>Requests</th>
                <th style={{ padding: "8px 6px" }}>Avg Latency</th>
                <th style={{ padding: "8px 6px" }}>Status Codes</th>
              </tr>
            </thead>
            <tbody>
              {routes.map((r) => (
                <tr key={`${r.method}-${r.path}`} style={{ borderBottom: "1px solid #edf2f8" }}>
                  <td style={{ padding: "8px 6px", fontWeight: 600 }}>{r.method}</td>
                  <td style={{ padding: "8px 6px", fontFamily: "monospace" }}>{r.path}</td>
                  <td style={{ padding: "8px 6px" }}>{r.requests}</td>
                  <td style={{ padding: "8px 6px" }}>{r.avg_latency_ms} ms</td>
                  <td style={{ padding: "8px 6px" }}>
                    {Object.entries(r.statuses)
                      .map(([code, cnt]) => `${code} (${cnt})`)
                      .join(", ")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "16px" }}>
        <div style={CARD}>
          <h3 style={SECTION_HEADING}>ML Pipeline Stage Histograms</h3>
          {stages.length === 0 ? (
            <p className="muted-note">No pipeline stages recorded in current session yet.</p>
          ) : (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.87rem" }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid #d4e0ef", color: "#435c7c" }}>
                  <th style={{ padding: "6px" }}>Stage</th>
                  <th style={{ padding: "6px" }}>Runs</th>
                  <th style={{ padding: "6px" }}>Avg (s)</th>
                </tr>
              </thead>
              <tbody>
                {stages.map((s) => (
                  <tr key={s.stage} style={{ borderBottom: "1px solid #edf2f8" }}>
                    <td style={{ padding: "6px", fontWeight: 500 }}>{s.stage}</td>
                    <td style={{ padding: "6px" }}>{s.runs}</td>
                    <td style={{ padding: "6px" }}>{s.avg_s}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>

        <div style={CARD}>
          <h3 style={SECTION_HEADING}>Failure Counters (Failure Rate Metric)</h3>
          {failures.length === 0 ? (
            <p className="muted-note" style={{ color: "#25695b", fontWeight: 600 }}>
              0 pipeline failures recorded in current session.
            </p>
          ) : (
            <ul style={{ margin: 0, paddingLeft: "18px", fontSize: "0.88rem" }}>
              {failures.map((f) => (
                <li key={f.stage}>
                  <strong>{f.stage}</strong>: {f.count} failure(s)
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div style={CARD}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span className="muted-note">Prometheus Exposition Format (`/metrics`)</span>
          <button type="button" onClick={onToggleRaw} className="nav-pill" style={{ cursor: "pointer" }}>
            {showRaw ? "Hide Raw /metrics" : "Inspect Raw /metrics"}
          </button>
        </div>
        {showRaw && (
          <pre
            style={{
              marginTop: "12px",
              maxHeight: "360px",
              overflow: "auto",
              padding: "12px",
              borderRadius: "8px",
              background: "#f4f7fb",
              border: "1px solid #d4e0ef",
              fontSize: "0.78rem",
            }}
          >
            {rawProm || "Loading..."}
          </pre>
        )}
      </div>
    </div>
  );
}

function MlflowTab({ mlflow, selectedExp, onSelectExp }) {
  const experiments = mlflow?.experiments || [];
  const current = experiments.find((e) => e.id === selectedExp) || experiments[0];
  const runs = current?.runs || [];

  const keyCounts = {};
  for (const r of runs) {
    for (const k of Object.keys(r.metrics || {})) {
      keyCounts[k] = (keyCounts[k] || 0) + 1;
    }
  }
  const metricKeys = Object.entries(keyCounts)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, 7)
    .map(([k]) => k);
  const metricKeySet = new Set(metricKeys);

  return (
    <div>
      <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", marginBottom: "14px" }}>
        {experiments.map((exp) => (
          <button
            key={exp.id}
            type="button"
            onClick={() => onSelectExp(exp.id)}
            className={`nav-pill${current?.id === exp.id ? " active" : ""}`}
            style={{ cursor: "pointer" }}
          >
            {exp.label} ({exp.runs.length})
          </button>
        ))}
      </div>

      {!current ? (
        <div style={CARD}>
          <p style={{ color: "#9b2c2c", margin: 0 }}>Could not load MLflow experiments from backend.</p>
        </div>
      ) : current.error ? (
        <div style={{ ...CARD, borderColor: "#e5a3a3", background: "#fdf2f2", color: "#9b2c2c" }}>
          <strong>MLflow DB Error ({current.db_file}):</strong> {current.error}
        </div>
      ) : (
        <div style={{ ...CARD, overflowX: "auto" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "10px" }}>
            <h3 style={{ ...SECTION_HEADING, margin: 0 }}>{current.label}</h3>
            <span className="muted-note" style={{ fontFamily: "monospace", fontSize: "0.8rem" }}>
              {current.db_file} · {runs.length} runs
            </span>
          </div>

          {runs.length === 0 ? (
            <p className="muted-note">No runs found in {current.db_file}.</p>
          ) : (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.84rem" }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid #d4e0ef", color: "#435c7c" }}>
                  <th style={{ padding: "8px 6px" }}>Run Name</th>
                  <th style={{ padding: "8px 6px" }}>Status</th>
                  {metricKeys.map((k) => (
                    <th key={k} style={{ padding: "8px 6px" }}>
                      {k}
                    </th>
                  ))}
                  <th style={{ padding: "8px 6px" }}>Hyperparameters</th>
                  <th style={{ padding: "8px 6px" }}>Other Logged Metrics</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => {
                  const paramsStr = Object.entries(r.params || {})
                    .slice(0, 8)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(" · ");
                  const extras = Object.entries(r.metrics || {})
                    .filter(([k]) => !metricKeySet.has(k))
                    .slice(0, 5)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(" · ");
                  return (
                    <tr key={r.run_id} style={{ borderBottom: "1px solid #edf2f8" }}>
                      <td style={{ padding: "8px 6px", fontWeight: 600 }}>{r.name}</td>
                      <td style={{ padding: "8px 6px" }}>{r.status}</td>
                      {metricKeys.map((k) => (
                        <td key={k} style={{ padding: "8px 6px" }}>
                          {r.metrics?.[k] !== undefined ? r.metrics[k] : "—"}
                        </td>
                      ))}
                      <td style={{ padding: "8px 6px", fontSize: "0.78rem", color: "#435c7c" }}>
                        {paramsStr || "—"}
                      </td>
                      <td style={{ padding: "8px 6px", fontSize: "0.78rem", color: "#435c7c" }}>
                        {extras || "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  );
}
