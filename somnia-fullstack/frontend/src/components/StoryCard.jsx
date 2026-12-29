import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import TruthBadges from "./TruthBadges";
import { getEditorialPlaceholder } from "../utils/categoryImage";

export default function StoryCard({ story, variant = "grid" }) {
  const [imgFailed, setImgFailed] = useState(false);

  useEffect(() => {
    setImgFailed(false);
  }, [story.image_url]);

  const hasRealImage = Boolean(story.image_url) && !imgFailed;
  const imgSrc = hasRealImage
    ? story.image_url
    : getEditorialPlaceholder(story.category, story.source_name);

  if (variant === "horizontal") {
    return (
      <Link to={`/story/${story.id}`} className="horizontal-card">
        <div className="horizontal-thumb-wrap">
          <img
            src={imgSrc}
            alt={story.title}
            loading="lazy"
            onError={() => setImgFailed(true)}
          />
        </div>
        <div style={{ minWidth: 0, flex: 1 }}>
          <div className="picture-card-title" style={{ marginBottom: 6 }}>
            {story.title}
          </div>
          <TruthBadges
            score={story.truth_score}
            isPropaganda={story.is_propaganda}
          />
        </div>
      </Link>
    );
  }

  return (
    <Link to={`/story/${story.id}`} className="picture-card">
      <div className="picture-thumb-wrap">
        <img
          src={imgSrc}
          alt={story.title}
          className="picture-thumb"
          loading="lazy"
          onError={() => setImgFailed(true)}
        />
      </div>
      <div className="picture-card-body">
        <div className="picture-card-title">{story.title}</div>
        <TruthBadges
          score={story.truth_score}
          isPropaganda={story.is_propaganda}
        />
      </div>
    </Link>
  );
}
