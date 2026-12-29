import React, { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { getRecentChecks, submitUrlCheck } from "../api/client";
import TruthBadges from "../components/TruthBadges";
import { getCategoryImage, handleImageFallback } from "../utils/categoryImage";

function isValidUrlInput(val) {
  const trimmed = val.trim();
  if (!trimmed) return false;
  try {
    const withProto = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
    const parsed = new URL(withProto);
    return parsed.hostname.includes(".");
  } catch {
    return false;
  }
}

export default function TruthCheckPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [urlInput, setUrlInput] = useState(searchParams.get("url") || "");
  const [latest, setLatest] = useState(null);
  const [recent, setRecent] = useState([]);
  const [checking, setChecking] = useState(false);
  const [error, setError] = useState("");
  const autoRanRef = useRef(false);

  async function loadRecent() {
    try {
      const list = await getRecentChecks(6);
      setRecent(list);
      setLatest((prev) => prev || list[0] || null);
    } catch {
      // ignore empty initial load
    }
  }

  async function runCheck(targetUrl) {
    if (!isValidUrlInput(targetUrl)) {
      setError("Please enter a valid web address (for example, reuters.com/world/...).");
      return;
    }
    setError("");
    setChecking(true);
    try {
      const result = await submitUrlCheck(targetUrl);
      setLatest(result);
      await loadRecent();
    } catch (err) {
      setError(err.message);
    } finally {
      setChecking(false);
    }
  }

  useEffect(() => {
    loadRecent();
  }, []);

  useEffect(() => {
    const incomingUrl = searchParams.get("url");
    if (incomingUrl && !autoRanRef.current) {
      autoRanRef.current = true;
      setUrlInput(incomingUrl);
      runCheck(incomingUrl);
      setSearchParams({}, { replace: true });
    }
  }, [searchParams, setSearchParams]);

  function handleSubmit(e) {
    e.preventDefault();
    runCheck(urlInput);
  }

  return (
    <div className="stack-col">
      <section className="panel">
        <div className="panel-header">
          <span>Verify This — Check Any News Link</span>
        </div>
        <div className="panel-body">
          <p className="muted-note" style={{ marginTop: 0, marginBottom: 10 }}>
            Paste an article link below to get a quick summary and see the claims behind it.
          </p>
          <form
            onSubmit={handleSubmit}
            style={{ display: "flex", gap: 10, flexWrap: "wrap" }}
          >
            <input
              type="text"
              className="text-input"
              style={{ flex: "1 1 280px" }}
              placeholder="https://example.com/article"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              disabled={checking}
              aria-label="Article link"
            />
            <button type="submit" className="btn-primary" disabled={checking}>
              {checking ? "Reading article and checking claims..." : "Check Link →"}
            </button>
          </form>
          {error && <div className="error-banner">{error}</div>}
        </div>
      </section>

      <div className="two-col-grid">
        <section className="panel">
          <div className="panel-header">
            <span>Latest Claim Check</span>
          </div>
          <div className="panel-body">
            {checking ? (
              <p className="muted-note">Reading article and checking claims...</p>
            ) : !latest ? (
              <p className="muted-note">
                Submit any news link above to inspect its truth score, framing, and
                extracted factual claims.
              </p>
            ) : (
              <div>
                <div
                  style={{
                    display: "flex",
                    gap: 14,
                    alignItems: "flex-start",
                    flexWrap: "wrap",
                  }}
                >
                  <img
                    src={getCategoryImage(latest.category)}
                    alt={latest.title}
                    onError={handleImageFallback}
                    style={{
                      width: 195,
                      height: 132,
                      objectFit: "cover",
                      borderRadius: 8,
                      border: "1px solid var(--border-soft)",
                      flexShrink: 0,
                    }}
                  />
                  <div style={{ flex: "1 1 220px", minWidth: 0 }}>
                    <h2 style={{ margin: "0 0 8px", fontSize: 18, lineHeight: 1.3 }}>
                      {latest.title}
                    </h2>
                    <TruthBadges
                      score={latest.truth_score}
                      isPropaganda={latest.is_propaganda}
                    />
                    <p
                      style={{
                        margin: "10px 0 0",
                        fontSize: 13.5,
                        color: "var(--text-main)",
                      }}
                    >
                      {latest.nutshell}
                    </p>
                  </div>
                </div>
                <Link
                  to={`/check/${latest.id}`}
                  className="btn-primary"
                  style={{ width: "100%", marginTop: 14 }}
                >
                  Open The Evidence Room →
                </Link>
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <span>Recent Checks</span>
          </div>
          <div className="panel-body stack-col" style={{ gap: 10 }}>
            {recent.length === 0 ? (
              <p className="muted-note" style={{ margin: 0 }}>
                No links checked yet. Past checks will appear here.
              </p>
            ) : (
              recent.map((item) => (
                <Link
                  key={item.id}
                  to={`/check/${item.id}`}
                  className="horizontal-card"
                >
                  <img
                    src={getCategoryImage(item.category)}
                    alt={item.title}
                    onError={handleImageFallback}
                  />
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="picture-card-title">{item.title}</div>
                    <div
                      className="muted-note"
                      style={{ fontSize: 11.5, margin: "2px 0 5px" }}
                    >
                      {item.domain}
                    </div>
                    <TruthBadges
                      score={item.truth_score}
                      isPropaganda={item.is_propaganda}
                    />
                  </div>
                </Link>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
