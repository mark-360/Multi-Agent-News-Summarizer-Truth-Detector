import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getCheckDetail, getStoryDetail } from "../api/client";
import {
  formatLongDate,
  getEditorialPlaceholder,
} from "../utils/categoryImage";

function renderHighlightedQuote(quote, phrase) {
  if (!phrase) return quote;
  const idx = quote.toLowerCase().indexOf(phrase.toLowerCase());
  if (idx === -1) return quote;
  const before = quote.slice(0, idx);
  const match = quote.slice(idx, idx + phrase.length);
  const after = quote.slice(idx + phrase.length);
  return (
    <>
      {before}
      <span className="phrase-flag">{match}</span>
      {after}
    </>
  );
}

export default function EvidenceRoomPage({ mode = "story" }) {
  const { id } = useParams();
  const [item, setItem] = useState(null);
  const [imgFailed, setImgFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    setImgFailed(false);
    const fetcher = mode === "check" ? getCheckDetail : getStoryDetail;
    fetcher(id)
      .then((data) => {
        if (active) setItem(data);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [id, mode]);

  return (
    <div>
      <div className="section-banner" style={{ padding: "8px 14px" }}>
        <Link to="/" className="btn-soft">
          ← Back to Feed
        </Link>
        <span
          style={{
            fontSize: 12,
            fontWeight: 700,
            letterSpacing: "0.06em",
            color: "var(--text-main)",
          }}
        >
          THE EVIDENCE ROOM · LOOK CLOSER
        </span>
      </div>

      {loading && <p className="muted-note">Opening the evidence room...</p>}
      {error && <div className="error-banner">{error}</div>}

      {item && (() => {
        const hasRealImage = Boolean(item.image_url) && !imgFailed;
        const leadImg = hasRealImage
          ? item.image_url
          : getEditorialPlaceholder(item.category, item.source_name || item.domain);
        const attribution = item.image_attribution || item.source_name || item.domain;
        return (
        <>
          <div className="evidence-header-card">
            <div className="evidence-photo-wrap">
              <img
                src={leadImg}
                alt={item.title}
                className="evidence-photo"
                onError={() => setImgFailed(true)}
              />
              {hasRealImage && attribution && (
                <div className="evidence-photo-credit">Photo: {attribution}</div>
              )}
            </div>
            <div style={{ flex: 1, minWidth: 0 }}>
              <div className="evidence-meta">
                {(item.source_name || item.domain || "Dispatch").toUpperCase()} ·{" "}
                {formatLongDate(item.published_at || item.created_at).toUpperCase()}
              </div>
              <h2 className="evidence-title">{item.title}</h2>
              <div className="metric-pair">
                <div
                  className={`metric-box ${
                    Number(item.truth_score) >= 60 ? "clean" : "prop"
                  }`}
                >
                  <div className="metric-val">{item.truth_score}%</div>
                  <div className="metric-label">TRUTH SCORE</div>
                </div>
                <div
                  className={`metric-box ${item.is_propaganda ? "prop" : "clean"}`}
                >
                  <div className="metric-val">
                    {item.is_propaganda ? "PROPAGANDA" : "NOT PROPAGANDA"}
                  </div>
                  <div className="metric-label">TONE &amp; FRAMING</div>
                </div>
              </div>
            </div>
          </div>

          <div className="two-col-grid">
            <section className="panel">
              <div className="panel-header">
                <span>The Essential Story &amp; Look Closer</span>
                {item.url && (
                  <a
                    href={item.url}
                    target="_blank"
                    rel="noreferrer"
                    className="btn-soft"
                    style={{ padding: "2px 8px", fontSize: 11, textTransform: "none" }}
                  >
                    Original Article ↗
                  </a>
                )}
              </div>
              <div className="panel-body">
                <p style={{ marginTop: 0, fontSize: 14, lineHeight: 1.6 }}>
                  <strong>Summary:</strong> {item.nutshell || item.summary}
                </p>

                {item.full_text ? (
                  <div
                    style={{
                      margin: "12px 0",
                      padding: "10px 12px",
                      borderRadius: 7,
                      background: "#f8fbff",
                      border: "1px solid #dbe6f5",
                      fontSize: 13.5,
                      lineHeight: 1.65,
                      whiteSpace: "pre-line",
                      maxHeight: 280,
                      overflowY: "auto",
                    }}
                  >
                    {item.full_text}
                  </div>
                ) : (
                  item.summary &&
                  item.summary !== item.nutshell && (
                    <p style={{ fontSize: 13.5, lineHeight: 1.6 }}>{item.summary}</p>
                  )
                )}

                {item.is_propaganda && item.flagged_excerpts?.length > 0 ? (
                  item.flagged_excerpts.map((ex, idx) => (
                    <div key={idx} className="excerpt-quote">
                      &ldquo;{renderHighlightedQuote(ex.quote, ex.phrase)}&rdquo;
                      <span className="technique-chip">[{ex.technique}]</span>
                    </div>
                  ))
                ) : (
                  <p className="muted-note" style={{ marginBottom: 0 }}>
                    No manipulative framing patterns stood out in this text.
                  </p>
                )}
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <span>Behind the Claims</span>
              </div>
              <div className="panel-body">
                {item.claims?.length ? (
                  item.claims.map((c, idx) => {
                    const supported = c.status === "Supported";
                    return (
                      <div key={idx} className="claim-item">
                        <span className="rank-num">
                          {String(idx + 1).padStart(2, "0")}
                        </span>
                        <div style={{ flex: 1, minWidth: 0 }}>
                          <div style={{ fontWeight: 600, marginBottom: 6 }}>
                            &ldquo;{c.claim}&rdquo;
                          </div>
                          <div
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: 8,
                              flexWrap: "wrap",
                            }}
                          >
                            <span
                              className={`badge ${
                                supported ? "badge-clean" : "badge-prop"
                              }`}
                            >
                              {c.status}
                            </span>
                            {c.evidence_url ? (
                              <a
                                href={c.evidence_url}
                                target="_blank"
                                rel="noreferrer"
                                className="muted-note"
                                style={{ fontWeight: 600 }}
                              >
                                {c.evidence_label} ↗
                              </a>
                            ) : (
                              <span className="muted-note">{c.evidence_label}</span>
                            )}
                          </div>
                        </div>
                        <img
                          src={getEditorialPlaceholder(item.category, c.evidence_label)}
                          alt=""
                          className="claim-thumb"
                        />
                      </div>
                    );
                  })
                ) : (
                  <p className="muted-note">No discrete claims listed for this item.</p>
                )}
              </div>
            </section>
          </div>
        </>
        );
      })()}
    </div>
  );
}
