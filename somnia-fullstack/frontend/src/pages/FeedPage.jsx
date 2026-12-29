import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { getFeed } from "../api/client";
import StoryCard from "../components/StoryCard";
import { FramingBadge, TruthScoreBadge } from "../components/TruthBadges";
import { formatShortDate } from "../utils/categoryImage";

const CATEGORY_LABELS = {
  world: "World",
  tradfi: "TradFi",
  crypto: "Crypto",
  business: "Business",
  trade: "Trade",
  markets: "Markets",
  energy: "Energy",
  science: "Science",
  tech: "Tech",
  health: "Health",
  policy: "Policy",
  politics: "Politics",
  general: "General",
};

function formatCategoryLabel(cat) {
  const key = String(cat || "").toLowerCase();
  return CATEGORY_LABELS[key] || (key ? key[0].toUpperCase() + key.slice(1) : "");
}

export default function FeedPage() {
  const navigate = useNavigate();
  const [filter, setFilter] = useState("all");
  const [topic, setTopic] = useState("");
  const [feed, setFeed] = useState({
    stories: [],
    most_read: [],
    daily_picture: [],
    available_categories: [],
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [quickUrl, setQuickUrl] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    getFeed({ filter, category: topic ? topic.toLowerCase() : "", limit: 50 })
      .then((data) => {
        if (active) setFeed(data);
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
  }, [filter, topic]);

  function handleQuickCheck(e) {
    e.preventDefault();
    const trimmed = quickUrl.trim();
    if (!trimmed) {
      navigate("/truth-check");
      return;
    }
    navigate(`/truth-check?url=${encodeURIComponent(trimmed)}`);
  }

  return (
    <div className="feed-grid">
      {/* Left Wide Column */}
      <div className="stack-col">
        <section className="panel">
          <div className="panel-header">
            <span>What&apos;s Happening?</span>
            {topic && (
              <button
                type="button"
                className="btn-soft"
                onClick={() => setTopic("")}
                style={{ padding: "2px 8px", fontSize: 11 }}
              >
                Topic: {formatCategoryLabel(topic)} ×
              </button>
            )}
          </div>
          <div className="panel-body">
            <div className="filter-bar" role="tablist" aria-label="Story filter">
              {[
                { key: "all", label: "All Stories" },
                { key: "clean", label: "Not Propaganda" },
                { key: "propaganda", label: "Propaganda" },
              ].map((item) => (
                <button
                  key={item.key}
                  type="button"
                  role="tab"
                  aria-selected={filter === item.key}
                  className={`filter-pill${filter === item.key ? " active" : ""}`}
                  onClick={() => setFilter(item.key)}
                >
                  {item.label}
                </button>
              ))}
            </div>

            {error && <div className="error-banner">{error}</div>}
            {loading ? (
              <p className="muted-note">Gathering today&apos;s stories...</p>
            ) : feed.stories.length === 0 ? (
              <p className="muted-note">
                No stories match this filter right now. Try switching back to All Stories.
              </p>
            ) : (
              <div>
                {feed.stories.slice(0, 5).map((story) => (
                  <Link
                    key={story.id}
                    to={`/story/${story.id}`}
                    className="story-row"
                  >
                    <div className="story-row-left">
                      <FramingBadge isPropaganda={story.is_propaganda} />
                      <span className="story-date">
                        {formatShortDate(story.published_at)}
                      </span>
                      <span className="story-headline">· {story.title}</span>
                      <span className="story-source">· {story.source_name}</span>
                    </div>
                    <TruthScoreBadge score={story.truth_score} />
                  </Link>
                ))}
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <span>The Daily Picture</span>
          </div>
          <div className="panel-body">
            <div className="picture-grid">
              {feed.daily_picture.map((story, idx) => (
                <StoryCard key={story.id} story={story} index={idx} />
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Right Narrow Column (strictly Verify This, Most Read Today, About SOMNIA) */}
      <aside className="stack-col">
        <section className="panel">
          <div className="panel-header">
            <span>Verify This</span>
          </div>
          <div className="panel-body">
            <p className="muted-note" style={{ marginTop: 0, marginBottom: 10 }}>
              Paste a news link to read a quick summary and check the claims behind it.
            </p>
            <form onSubmit={handleQuickCheck} className="stack-col" style={{ gap: 9 }}>
              <input
                type="text"
                className="text-input"
                placeholder="https://example.com/news-story"
                value={quickUrl}
                onChange={(e) => setQuickUrl(e.target.value)}
                aria-label="News link to verify"
              />
              <button type="submit" className="btn-primary" style={{ width: "100%" }}>
                Check Link →
              </button>
            </form>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <span>Most Read Today</span>
          </div>
          <div className="panel-body">
            {feed.most_read.slice(0, 3).map((story, idx) => (
              <Link
                key={story.id}
                to={`/story/${story.id}`}
                className="most-read-item"
              >
                <span className="rank-num">
                  {String(idx + 1).padStart(2, "0")}
                </span>
                <span className="most-read-title">{story.title}</span>
                <TruthScoreBadge score={story.truth_score} />
              </Link>
            ))}

            {feed.available_categories?.length > 0 && (
              <div className="topic-pills" aria-label="Filter by topic">
                {feed.available_categories.map((cat) => (
                  <button
                    key={cat}
                    type="button"
                    className={`topic-pill${topic === cat ? " active" : ""}`}
                    onClick={() => setTopic((prev) => (prev === cat ? "" : cat))}
                  >
                    {formatCategoryLabel(cat)}
                  </button>
                ))}
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <span>About SOMNIA</span>
          </div>
          <div className="panel-body">
            <div className="about-box">
              <img
                src="/assets/about-globe-book.png"
                alt="SOMNIA reading corner globe"
                className="about-icon"
              />
              <div>
                <p className="about-copy">
                  <strong>★ somnia.net</strong> — A quiet reading corner built to cut
                  through noisy headlines. Read daily story summaries, look closer
                  at factual claims, and inspect real evidence side by side.
                </p>
                <div className="about-foot">
                  Established 2026 · Independent News Guide
                </div>
              </div>
            </div>
          </div>
        </section>
      </aside>
    </div>
  );
}
