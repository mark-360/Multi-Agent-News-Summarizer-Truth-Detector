import React from "react";

export function TruthScoreBadge({ score }) {
  const clean = Number(score) >= 60;
  return (
    <span className={`badge ${clean ? "badge-clean" : "badge-prop"}`}>
      {score}% TRUTH
    </span>
  );
}

export function FramingBadge({ isPropaganda }) {
  return (
    <span className={`badge ${isPropaganda ? "badge-prop" : "badge-clean"}`}>
      {isPropaganda ? "PROPAGANDA" : "NOT PROPAGANDA"}
    </span>
  );
}

export default function TruthBadges({ score, isPropaganda, reverse = false }) {
  return (
    <span className="badge-row">
      {reverse ? (
        <>
          <FramingBadge isPropaganda={isPropaganda} />
          <TruthScoreBadge score={score} />
        </>
      ) : (
        <>
          <TruthScoreBadge score={score} />
          <FramingBadge isPropaganda={isPropaganda} />
        </>
      )}
    </span>
  );
}
