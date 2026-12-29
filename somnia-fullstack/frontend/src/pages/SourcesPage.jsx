import React, { useEffect, useMemo, useState } from "react";
import { getSources } from "../api/client";
import { handleImageFallback } from "../utils/categoryImage";

const EDITORIAL_STRIP = [
  {
    src: "/assets/sources-newsroom.jpg",
    title: "International Newsroom Desk",
    caption: "Editors and correspondents verifying dispatches.",
  },
  {
    src: "/assets/cat-press-briefing.jpg",
    title: "Legislative Press Gallery",
    caption: "Reporters covering official policy briefings.",
  },
  {
    src: "/assets/cat-tradfi-business.jpg",
    title: "Markets & Trade Desk",
    caption: "Covering central bank filings and trade corridors.",
  },
  {
    src: "/assets/cat-world-politics.jpg",
    title: "Diplomatic & Public Archive",
    caption: "Cross-referencing treaties and official records.",
  },
];

export default function SourcesPage() {
  const [sources, setSources] = useState([]);
  const [sortKey, setSortKey] = useState("stories_read");
  const [sortDir, setSortDir] = useState("desc");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    getSources()
      .then((data) => setSources(data.sources || []))
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  function toggleSort(key) {
    if (sortKey === key) {
      setSortDir((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir(key === "name" || key === "common_framing" ? "asc" : "desc");
    }
  }

  const sorted = useMemo(() => {
    const copy = [...sources];
    copy.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      if (typeof av === "string") {
        return sortDir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      }
      return sortDir === "asc" ? av - bv : bv - av;
    });
    return copy;
  }, [sources, sortKey, sortDir]);

  const arrow = (key) => (sortKey === key ? (sortDir === "asc" ? " ▲" : " ▼") : "");

  return (
    <div className="stack-col">
      <div className="section-banner" style={{ marginBottom: 0 }}>
        <span className="section-banner-title">Sources — Behind the Claims</span>
        <span className="section-banner-sub">
          Where our stories come from &amp; how they score.
        </span>
      </div>

      <section className="panel">
        <div className="panel-header">
          <span>Newsrooms &amp; Documentary Sources</span>
        </div>
        <div className="panel-body">
          <div className="picture-grid">
            {EDITORIAL_STRIP.map((card, idx) => (
              <div key={card.title} className="picture-card">
                <div className="picture-thumb-wrap">
                  <img
                    src={card.src}
                    alt={card.title}
                    className="picture-thumb"
                    onError={handleImageFallback}
                  />
                  <span className="preview-chip">
                    Preview {String(idx + 1).padStart(2, "0")}
                  </span>
                </div>
                <div className="picture-card-body">
                  <div style={{ fontSize: 12.5, lineHeight: 1.4 }}>
                    <strong>{card.title}:</strong>{" "}
                    <span className="muted-note">{card.caption}</span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <span>Publisher Directory</span>
        </div>
        <div className="panel-body" style={{ padding: 0 }}>
          {error && (
            <div style={{ padding: 14 }}>
              <div className="error-banner">{error}</div>
            </div>
          )}
          {loading ? (
            <p className="muted-note" style={{ padding: 14 }}>
              Loading publisher directory...
            </p>
          ) : (
            <div className="sources-table-wrap">
              <table className="sources-table">
                <thead>
                  <tr>
                    <th onClick={() => toggleSort("name")}>
                      PUBLISHER{arrow("name")}
                    </th>
                    <th onClick={() => toggleSort("stories_read")}>
                      STORIES READ{arrow("stories_read")}
                    </th>
                    <th onClick={() => toggleSort("avg_truth_score")}>
                      AVG. TRUTH %{arrow("avg_truth_score")}
                    </th>
                    <th onClick={() => toggleSort("propaganda_rate")}>
                      PROPAGANDA RATE{arrow("propaganda_rate")}
                    </th>
                    <th onClick={() => toggleSort("common_framing")}>
                      COMMON FRAMING{arrow("common_framing")}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {sorted.map((src) => {
                    const clean = src.avg_truth_score >= 60;
                    return (
                      <tr key={src.slug}>
                        <td style={{ fontWeight: 600 }}>{src.name}</td>
                        <td>{src.stories_read.toLocaleString()}</td>
                        <td>
                          <span
                            className={`badge ${clean ? "badge-clean" : "badge-prop"}`}
                          >
                            {src.avg_truth_score}%
                          </span>
                        </td>
                        <td>{src.propaganda_rate}%</td>
                        <td>{src.common_framing}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
