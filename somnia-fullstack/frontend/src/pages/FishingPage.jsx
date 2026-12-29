import React, { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  getFishingStats,
  getRandomFishingStory,
  submitFishingGuess,
} from "../api/client";
import TruthBadges from "../components/TruthBadges";

const CANVAS_W = 960;
const CANVAS_H = 540;
const BITE_WINDOW_MS = 1600;

// Walkable bounding rectangles aligned to /assets/fishing-map.jpg (960x540 space)
const WALKABLE_RECTS = [
  { x1: 60, y1: 65, x2: 345, y2: 185 }, // left shore path
  { x1: 235, y1: 28, x2: 615, y2: 122 }, // upper shore grass
  { x1: 256, y1: 165, x2: 316, y2: 472 }, // main left vertical pier
  { x1: 170, y1: 318, x2: 690, y2: 370 }, // horizontal boardwalk pier
  { x1: 482, y1: 228, x2: 538, y2: 332 }, // right upper pier spur
  { x1: 482, y1: 360, x2: 538, y2: 422 }, // right lower pier spur
];

// 3 scenic fishing ripple spots near pier water edges
const RIPPLE_SPOTS = [
  { x: 142, y: 345 },
  { x: 418, y: 285 },
  { x: 356, y: 465 },
];

function isWalkable(x, y) {
  return WALKABLE_RECTS.some(
    (r) => x >= r.x1 && x <= r.x2 && y >= r.y1 && y <= r.y2
  );
}

function isLand(x, y) {
  if (y < 126 && x < 695) return true;
  if (y < 156 && x < 435) return true;
  if (y < 196 && x < 368) return true;
  return false;
}

function isWater(x, y) {
  if (x < 34 || x > CANVAS_W - 34 || y < 126 || y > CANVAS_H - 28) return false;
  if (isLand(x, y)) return false;
  if (isWalkable(x, y)) return false;
  return true;
}

function getCastTarget(p) {
  const vectors = {
    right: { dx: 1, dy: 0 },
    left: { dx: -1, dy: 0 },
    up: { dx: 0, dy: -1 },
    down: { dx: 0, dy: 1 },
  };
  const v = vectors[p.dir] || vectors.down;
  for (const dist of [62, 80, 96]) {
    const tx = p.x + v.dx * dist;
    const ty = p.y + v.dy * dist;
    if (isWater(tx, ty)) {
      return { x: tx, y: ty };
    }
  }
  return null;
}

function getOrCreateClientId() {
  const key = "somnia_fishing_client_id";
  let id = localStorage.getItem(key);
  if (!id) {
    id = `fisher_${Math.random().toString(36).slice(2, 11)}`;
    localStorage.setItem(key, id);
  }
  return id;
}

function FishSpriteIcon({ fishType = "blue", size = 30 }) {
  const col = fishType === "coral" ? 1 : fishType === "mint" ? 2 : 0;
  const fallbackColor =
    fishType === "coral" ? "#C96B70" : fishType === "mint" ? "#5D969E" : "#6A94C9";

  return (
    <span
      aria-hidden="true"
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        width: size,
        height: size,
        borderRadius: 6,
        backgroundColor: "#eaf2fc",
        backgroundImage: "url(/assets/fishing-props-sprites.png)",
        backgroundSize: "300% 300%",
        backgroundPosition: `${col * 50}% 12%`,
        imageRendering: "pixelated",
        flexShrink: 0,
        border: `1px solid ${fallbackColor}`,
      }}
    />
  );
}

export default function FishingPage() {
  const canvasRef = useRef(null);
  const clientIdRef = useRef(getOrCreateClientId());
  const keysRef = useRef({ up: false, down: false, left: false, right: false });
  const playerRef = useRef({
    x: 365,
    y: 344,
    dir: "down",
    moving: false,
    stepTimer: 0,
  });
  const castStateRef = useRef({
    phase: "idle", // idle | waiting | bite | reeling | caught
    bobberX: 365,
    bobberY: 416,
    startedAt: 0,
    biteAt: 0,
    biteExpiresAt: 0,
  });
  const biteTimerRef = useRef(null);
  const escapeTimerRef = useRef(null);
  const toastTimerRef = useRef(null);

  const [stats, setStats] = useState({
    streak: 0,
    caught_count: 0,
    correct_count: 0,
    catch_log: [],
  });
  const [canCast, setCanCast] = useState(true);
  const [phase, setPhase] = useState("idle");
  const [toast, setToast] = useState("");
  const [activeStory, setActiveStory] = useState(null);
  const [reveal, setReveal] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const recentIdsRef = useRef([]);

  const showToast = useCallback((msg, duration = 2200) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(""), duration);
  }, []);

  const clearFishingTimers = useCallback(() => {
    if (biteTimerRef.current) {
      clearTimeout(biteTimerRef.current);
      biteTimerRef.current = null;
    }
    if (escapeTimerRef.current) {
      clearTimeout(escapeTimerRef.current);
      escapeTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    getFishingStats(clientIdRef.current)
      .then((data) => setStats(data))
      .catch(() => {});
    return () => {
      clearFishingTimers();
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, [clearFishingTimers]);

  const handleCastOrPull = useCallback(async () => {
    const cs = castStateRef.current;

    // Pull too early while waiting for a bite
    if (cs.phase === "waiting") {
      clearFishingTimers();
      cs.phase = "idle";
      setPhase("idle");
      showToast("Too early! Wait for the ! bite before pulling.");
      return;
    }

    // Pull in time during the bite window!
    if (cs.phase === "bite") {
      clearFishingTimers();
      cs.phase = "reeling";
      setPhase("reeling");
      showToast("Nice pull! Reeling in...", 1200);
      try {
        const story = await getRandomFishingStory(recentIdsRef.current.slice(-5));
        recentIdsRef.current = [...recentIdsRef.current.slice(-8), story.id];
        cs.phase = "caught";
        setPhase("caught");
        setActiveStory(story);
      } catch (err) {
        cs.phase = "idle";
        setPhase("idle");
        setError(err.message);
      }
      return;
    }

    if (cs.phase !== "idle") return;

    // Check that the player is facing actual water
    const target = getCastTarget(playerRef.current);
    if (!target) {
      showToast("Walk onto the pier and face the water to cast!");
      return;
    }

    setError("");
    setReveal(null);
    setActiveStory(null);
    clearFishingTimers();

    const now = performance.now();
    castStateRef.current = {
      phase: "waiting",
      bobberX: target.x,
      bobberY: target.y,
      startedAt: now,
      biteAt: 0,
      biteExpiresAt: 0,
    };
    setPhase("waiting");

    const waitMs = 1200 + Math.floor(Math.random() * 1500);
    biteTimerRef.current = setTimeout(() => {
      if (castStateRef.current.phase !== "waiting") return;
      const biteNow = performance.now();
      castStateRef.current.phase = "bite";
      castStateRef.current.biteAt = biteNow;
      castStateRef.current.biteExpiresAt = biteNow + BITE_WINDOW_MS;
      setPhase("bite");

      escapeTimerRef.current = setTimeout(() => {
        if (castStateRef.current.phase !== "bite") return;
        castStateRef.current.phase = "idle";
        setPhase("idle");
        showToast("The fish got away! Press Space faster when you see !");
      }, BITE_WINDOW_MS);
    }, waitMs);
  }, [clearFishingTimers, showToast]);

  const handleGuess = async (guessPropaganda) => {
    if (!activeStory || submitting) return;
    setSubmitting(true);
    try {
      const res = await submitFishingGuess({
        clientId: clientIdRef.current,
        storyId: activeStory.id,
        guessPropaganda,
      });
      setReveal(res);
      setStats(res.stats);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const resetForNextCast = () => {
    clearFishingTimers();
    castStateRef.current.phase = "idle";
    setPhase("idle");
    setActiveStory(null);
    setReveal(null);
  };

  // Keyboard listeners (WASD / Arrows + Space)
  useEffect(() => {
    const onKeyDown = (e) => {
      if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", " "].includes(e.key)) {
        e.preventDefault();
      }
      const k = e.key.toLowerCase();
      if (k === "arrowup" || k === "w") keysRef.current.up = true;
      if (k === "arrowdown" || k === "s") keysRef.current.down = true;
      if (k === "arrowleft" || k === "a") keysRef.current.left = true;
      if (k === "arrowright" || k === "d") keysRef.current.right = true;
      if (e.code === "Space" && !e.repeat) {
        if (["idle", "waiting", "bite"].includes(castStateRef.current.phase)) {
          handleCastOrPull();
        }
      }
    };
    const onKeyUp = (e) => {
      const k = e.key.toLowerCase();
      if (k === "arrowup" || k === "w") keysRef.current.up = false;
      if (k === "arrowdown" || k === "s") keysRef.current.down = false;
      if (k === "arrowleft" || k === "a") keysRef.current.left = false;
      if (k === "arrowright" || k === "d") keysRef.current.right = false;
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [handleCastOrPull]);

  // Main lightweight HTML5 canvas loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.imageSmoothingEnabled = false;

    const mapImg = new Image();
    mapImg.src = "/assets/fishing-map.jpg";
    const playerImg = new Image();
    playerImg.src = "/assets/fishing-player-sprites.png";
    const propsImg = new Image();
    propsImg.src = "/assets/fishing-props-sprites.png";

    let rafId = 0;
    let lastTs = performance.now();

    // Sprite sheets are 1024x1024 with 3 cols x 2 rows (each cell is 2:3 aspect)
    const drawSpriteCell = (img, col, row, dx, dy, dw, dh, flipX = false) => {
      if (!img.complete || img.naturalWidth === 0) return false;
      const cw = img.naturalWidth / 3;
      const ch = img.naturalHeight / 2;
      if (flipX) {
        ctx.save();
        ctx.translate(dx + dw, dy);
        ctx.scale(-1, 1);
        ctx.drawImage(img, col * cw, row * ch, cw, ch, 0, 0, dw, dh);
        ctx.restore();
      } else {
        ctx.drawImage(img, col * cw, row * ch, cw, ch, dx, dy, dw, dh);
      }
      return true;
    };

    const drawFallbackFisher = (x, y, casting) => {
      ctx.fillStyle = "#5d82b6";
      ctx.fillRect(x - 12, y - 34, 24, 10);
      ctx.fillStyle = "#f2cfb6";
      ctx.fillRect(x - 10, y - 24, 20, 14);
      ctx.fillStyle = "#7ea6d6";
      ctx.fillRect(x - 11, y - 10, 22, 16);
      ctx.fillStyle = "#4d5d73";
      ctx.fillRect(x - 9, y + 6, 7, 10);
      ctx.fillRect(x + 2, y + 6, 7, 10);
      if (casting) {
        ctx.strokeStyle = "#6e4e37";
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x + 10, y - 4);
        ctx.lineTo(x + 36, y - 22);
        ctx.stroke();
      }
    };

    const tick = (now) => {
      const dt = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;

      const p = playerRef.current;
      const cs = castStateRef.current;

      // Update player position when idle
      if (cs.phase === "idle") {
        let dx = 0;
        let dy = 0;
        if (keysRef.current.left) dx -= 1;
        if (keysRef.current.right) dx += 1;
        if (keysRef.current.up) dy -= 1;
        if (keysRef.current.down) dy += 1;

        if (dx !== 0 || dy !== 0) {
          const speed = 135;
          const len = Math.hypot(dx, dy);
          const nx = p.x + (dx / len) * speed * dt;
          const ny = p.y + (dy / len) * speed * dt;
          if (isWalkable(nx, p.y)) p.x = nx;
          if (isWalkable(p.x, ny)) p.y = ny;

          if (Math.abs(dx) >= Math.abs(dy)) {
            p.dir = dx < 0 ? "left" : "right";
          } else {
            p.dir = dy < 0 ? "up" : "down";
          }
          p.moving = true;
          p.stepTimer += dt * 6;
        } else {
          p.moving = false;
        }
      }

      const validTarget = getCastTarget(p);
      const nextCanCast = Boolean(validTarget);
      setCanCast((prev) => (prev !== nextCanCast ? nextCanCast : prev));

      // Draw background map (native 16:9 -> 960x540, no stretching)
      if (mapImg.complete && mapImg.naturalWidth > 0) {
        ctx.drawImage(mapImg, 0, 0, CANVAS_W, CANVAS_H);
      } else {
        ctx.fillStyle = "#8dc5df";
        ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
      }

      // Draw animated water ripples
      RIPPLE_SPOTS.forEach((spot, idx) => {
        const pulse = (now / 1100 + idx * 0.33) % 1;
        ctx.strokeStyle = `rgba(255, 255, 255, ${(1 - pulse) * 0.72})`;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.ellipse(
          spot.x,
          spot.y,
          10 + pulse * 18,
          5 + pulse * 8,
          0,
          0,
          Math.PI * 2
        );
        ctx.stroke();
      });

      // Draw tabby cat & tackle box on shore (2:3 cell aspect -> 44x66)
      drawSpriteCell(propsImg, 1, 1, 315, 62, 44, 66);
      drawSpriteCell(propsImg, 2, 1, 418, 48, 44, 66);

      // Draw fishing line & bobber if casting
      const castFlipX = cs.bobberX < p.x;
      if (cs.phase !== "idle") {
        const wobble =
          cs.phase === "bite"
            ? Math.sin(now / 32) * 6
            : Math.sin(now / 260) * 2.5;
        const bx = cs.bobberX;
        const by = cs.bobberY + wobble;

        // Water splash ring during bite
        if (cs.phase === "bite") {
          const splash = (now / 300) % 1;
          ctx.strokeStyle = `rgba(255, 255, 255, ${(1 - splash) * 0.95})`;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.ellipse(
            bx,
            by + 6,
            10 + splash * 26,
            5 + splash * 12,
            0,
            0,
            Math.PI * 2
          );
          ctx.stroke();
        }

        const rodTipX = castFlipX ? p.x - 24 : p.x + 24;
        const rodTipY = p.y - 24;
        ctx.strokeStyle = "rgba(255,255,255,0.88)";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(rodTipX, rodTipY);
        ctx.quadraticCurveTo(
          (rodTipX + bx) / 2,
          Math.min(rodTipY, by) - 24,
          bx,
          by
        );
        ctx.stroke();

        // Bobber (2:3 cell aspect -> 24x36)
        const drewBobber = drawSpriteCell(
          propsImg,
          0,
          1,
          bx - 12,
          by - 18,
          24,
          36
        );
        if (!drewBobber) {
          ctx.fillStyle = "#c96b70";
          ctx.beginPath();
          ctx.arc(bx, by, 6, 0, Math.PI * 2);
          ctx.fill();
        }

        // Exclamation mark + shrinking timing bar during bite window
        if (cs.phase === "bite") {
          const remaining = Math.max(0, cs.biteExpiresAt - now);
          const ratio = Math.min(1, remaining / BITE_WINDOW_MS);

          ctx.fillStyle = "#ffffff";
          ctx.strokeStyle = "#2c435e";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(bx, by - 36, 13, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#c95a60";
          ctx.font = "bold 16px sans-serif";
          ctx.textAlign = "center";
          ctx.fillText("!", bx, by - 30);

          // Countdown timing bar
          const barW = 68;
          const barH = 8;
          const barX = Math.max(12, Math.min(CANVAS_W - barW - 12, bx - barW / 2));
          const barY = by - 60;
          ctx.fillStyle = "rgba(44, 67, 94, 0.85)";
          ctx.fillRect(barX - 2, barY - 2, barW + 4, barH + 4);
          ctx.fillStyle =
            ratio > 0.45 ? "#5d969e" : ratio > 0.22 ? "#e2a84b" : "#d45960";
          ctx.fillRect(barX, barY, Math.round(barW * ratio), barH);
        }
      }

      // Choose player sprite frame without unintended flipping
      // Sheet cells: (0,0)=down, (1,0)=up, (2,0)=left, (0,1)=right, (1,1)=walk-right, (2,1)=cast-right
      let sCol = 0;
      let sRow = 0;
      let flipX = false;
      let walkBob = 0;

      if (cs.phase !== "idle") {
        sCol = 2;
        sRow = 1;
        flipX = castFlipX;
      } else if (p.dir === "right") {
        sCol = p.moving && Math.floor(p.stepTimer) % 2 === 1 ? 1 : 0;
        sRow = 1;
      } else if (p.dir === "left") {
        if (p.moving && Math.floor(p.stepTimer) % 2 === 1) {
          sCol = 1;
          sRow = 1;
          flipX = true;
        } else {
          sCol = 2;
          sRow = 0;
        }
      } else if (p.dir === "up") {
        sCol = 1;
        sRow = 0;
        walkBob = p.moving ? -Math.abs(Math.sin(p.stepTimer * Math.PI)) * 3.5 : 0;
      } else {
        sCol = 0;
        sRow = 0;
        walkBob = p.moving ? -Math.abs(Math.sin(p.stepTimer * Math.PI)) * 3.5 : 0;
      }

      // Subtle shadow beneath feet
      ctx.fillStyle = "rgba(44, 67, 94, 0.22)";
      ctx.beginPath();
      ctx.ellipse(p.x, p.y + 18, 15, 6, 0, 0, Math.PI * 2);
      ctx.fill();

      // Draw player preserving 2:3 sprite cell aspect ratio (54x81)
      const drewPlayer = drawSpriteCell(
        playerImg,
        sCol,
        sRow,
        p.x - 27,
        p.y - 58 + walkBob,
        54,
        81,
        flipX
      );
      if (!drewPlayer) {
        drawFallbackFisher(p.x, p.y, cs.phase !== "idle");
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  const bindDpad = (dir) => ({
    onMouseDown: () => {
      keysRef.current[dir] = true;
    },
    onMouseUp: () => {
      keysRef.current[dir] = false;
    },
    onMouseLeave: () => {
      keysRef.current[dir] = false;
    },
    onTouchStart: (e) => {
      e.preventDefault();
      keysRef.current[dir] = true;
    },
    onTouchEnd: () => {
      keysRef.current[dir] = false;
    },
  });

  const actionDisabled =
    phase === "reeling" ||
    phase === "caught" ||
    (phase === "idle" && !canCast);

  const actionLabel =
    phase === "waiting"
      ? "Wait for ! ..."
      : phase === "bite"
      ? "PULL NOW! (Space)"
      : phase === "reeling"
      ? "Reeling in..."
      : phase === "caught"
      ? "Story Hooked!"
      : canCast
      ? "Space: Cast"
      : "Face Water to Cast";

  return (
    <div className="stack-col">
      <div className="section-banner" style={{ marginBottom: 0 }}>
        <span className="section-banner-title">Go Fishing — Fact or Fiction?</span>
        <span className="section-banner-sub" style={{ fontWeight: 600 }}>
          Streak: {stats.streak} in a row · {stats.caught_count} Stories Caught ·{" "}
          {stats.correct_count}/{stats.caught_count} Correct
        </span>
      </div>

      <div className="fishing-stage">
        <canvas
          ref={canvasRef}
          width={CANVAS_W}
          height={CANVAS_H}
          className="fishing-canvas"
        />

        {toast && <div className="fishing-toast">{toast}</div>}

        {/* On-screen D-pad & Cast / Reel Button */}
        <div className="fishing-controls-overlay">
          <div className="dpad-box">
            <div className="dpad-grid">
              <span />
              <button
                type="button"
                className="dpad-btn"
                aria-label="Walk up"
                {...bindDpad("up")}
              >
                ↑
              </button>
              <span />
              <button
                type="button"
                className="dpad-btn"
                aria-label="Walk left"
                {...bindDpad("left")}
              >
                ←
              </button>
              <button
                type="button"
                className="dpad-btn"
                aria-label="Walk down"
                {...bindDpad("down")}
              >
                ↓
              </button>
              <button
                type="button"
                className="dpad-btn"
                aria-label="Walk right"
                {...bindDpad("right")}
              >
                →
              </button>
            </div>
            <div className="dpad-hint">WASD / Arrows: Move</div>
          </div>

          <button
            type="button"
            className={`cast-badge${
              phase === "bite"
                ? " bite-now"
                : canCast && phase === "idle"
                ? " ready"
                : ""
            }`}
            onClick={handleCastOrPull}
            disabled={actionDisabled}
          >
            {actionLabel}
          </button>
        </div>

        {/* Floating Fact or Fiction? Popup Card */}
        {activeStory && (
          <div className="fishing-popup" role="dialog" aria-label="Fact or Fiction">
            <div className="fishing-popup-head">
              You reeled in a story! — Fact or Fiction?
            </div>
            <div className="fishing-popup-body">
              <h3 style={{ margin: "0 0 8px", fontSize: 15, lineHeight: 1.35 }}>
                {activeStory.title}
              </h3>
              <p className="muted-note" style={{ margin: 0, fontSize: 12.5 }}>
                <strong>Summary:</strong> {activeStory.nutshell}
              </p>

              {!reveal ? (
                <div className="fishing-guess-row">
                  <button
                    type="button"
                    className="btn-clean-guess"
                    onClick={() => handleGuess(false)}
                    disabled={submitting}
                  >
                    NOT PROPAGANDA
                  </button>
                  <button
                    type="button"
                    className="btn-prop-guess"
                    onClick={() => handleGuess(true)}
                    disabled={submitting}
                  >
                    PROPAGANDA
                  </button>
                </div>
              ) : (
                <div style={{ marginTop: 12 }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 10,
                      padding: "8px 10px",
                      borderRadius: 8,
                      background: reveal.correct ? "#eaf4f5" : "#fbedee",
                      border: `1px solid ${
                        reveal.correct ? "#5d969e" : "#c96b70"
                      }`,
                      marginBottom: 10,
                    }}
                  >
                    <FishSpriteIcon fishType={reveal.fish_type} size={34} />
                    <div>
                      <div style={{ fontWeight: 700, fontSize: 13 }}>
                        {reveal.correct ? "Spot on! Nice catch." : "Close call!"}
                      </div>
                      <div style={{ marginTop: 4 }}>
                        <TruthBadges
                          score={reveal.truth_score}
                          isPropaganda={reveal.is_propaganda}
                        />
                      </div>
                    </div>
                  </div>
                  <div
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: 8,
                    }}
                  >
                    <Link to={`/story/${activeStory.id}`} className="btn-soft">
                      Look Closer →
                    </Link>
                    <button
                      type="button"
                      className="btn-primary"
                      onClick={resetForNextCast}
                    >
                      Cast Again →
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {error && <div className="error-banner">{error}</div>}

      <section className="panel">
        <div className="panel-header">
          <span>Catch Log — Recent Stories Reeled In</span>
        </div>
        <div className="panel-body">
          {stats.catch_log.length === 0 ? (
            <p className="muted-note" style={{ margin: 0 }}>
              Walk onto the pier, face the water, press Space to cast, and press Space
              again as soon as you see ! to reel in a story.
            </p>
          ) : (
            <div className="catch-log-grid">
              {stats.catch_log.slice(0, 6).map((entry, idx) => (
                <Link
                  key={`${entry.story_id}-${idx}`}
                  to={`/story/${entry.story_id}`}
                  className="catch-log-card"
                >
                  <FishSpriteIcon fishType={entry.fish_type} size={32} />
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div
                      className="picture-card-title"
                      style={{ marginBottom: 5, fontSize: 12 }}
                    >
                      {entry.title}
                    </div>
                    <TruthBadges
                      score={entry.truth_score}
                      isPropaganda={entry.is_propaganda}
                    />
                  </div>
                </Link>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
