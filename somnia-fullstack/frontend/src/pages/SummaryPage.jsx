import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { getSummary } from "../api/client";
import StoryCard from "../components/StoryCard";
import TruthBadges from "../components/TruthBadges";
import { getEditorialPlaceholder, handleImageFallback } from "../utils/categoryImage";

export default function SummaryPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getSummary()
      .then(setData)
      .catch((err) => setError(err.message));
  }, []);

  const todayFallback = new Date().toLocaleDateString("en-US", {
    weekday: "long",
    month: "long",
    day: "numeric",
  });

  if (error) {
    return <div className="error-banner">{error}</div>;
  }

  return (
    <div>
      <div className="section-banner">
        <span className="section-banner-title">
          Summary — {data ? data.date_label : todayFallback}
        </span>
        <span className="section-banner-sub">Today&apos;s top stories, summarized.</span>
      </div>

      {!data ? (
        <p className="muted-note">Preparing today&apos;s summary...</p>
      ) : (
        <div className="summary-grid">
          <div className="stack-col">
            <section className="panel">
              <div className="panel-header">
                <span>The Essential Story</span>
              </div>
              <div className="panel-body">
                <div className="essential-split">
                  {(() => {
                    const leadStory = data.daily_picture?.find((s) => s.image_url);
                    const leadSrc =
                      leadStory?.image_url ||
                      getEditorialPlaceholder(data.lead_category);
                    const leadCredit =
                      leadStory?.image_attribution || leadStory?.source_name;
                    return (
                      <div>
                        <img
                          src={leadSrc}
                          alt="Today's lead dispatch"
                          className="essential-lead-img"
                          onError={(e) => handleImageFallback(e, data.lead_category)}
                        />
                        {leadStory?.image_url && leadCredit && (
                          <div className="evidence-photo-credit">
                            Photo: {leadCredit}
                          </div>
                        )}
                      </div>
                    );
                  })()}
                  <div>
                    {data.essential_story_groups.map((group) => (
                      <div key={group.heading} className="essential-group">
                        <h3 className="essential-group-title">• {group.heading}</h3>
                        {group.bullets.map((bullet, idx) => (
                          <p key={idx}>{bullet}</p>
                        ))}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </section>

            <section className="panel">
              <div className="panel-header">
                <span>Behind the Claims — Most Talked About Today</span>
              </div>
              <div className="panel-body">
                <div className="three-col-blurbs">
                  {data.behind_the_claims.slice(0, 3).map((story) => (
                    <Link
                      key={story.id}
                      to={`/story/${story.id}`}
                      className="blurb-item"
                    >
                      <div>
                        <strong style={{ fontSize: 13 }}>{story.title}</strong>
                        <p className="muted-note" style={{ margin: "6px 0 0", fontSize: 12.5 }}>
                          {story.nutshell}
                        </p>
                      </div>
                      <TruthBadges
                        score={story.truth_score}
                        isPropaganda={story.is_propaganda}
                      />
                    </Link>
                  ))}
                </div>
              </div>
            </section>
          </div>

          <section className="panel">
            <div className="panel-header">
              <span>The Daily Picture</span>
            </div>
            <div className="panel-body stack-col" style={{ gap: 10 }}>
              {data.daily_picture.map((story) => (
                <StoryCard key={story.id} story={story} variant="horizontal" />
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
