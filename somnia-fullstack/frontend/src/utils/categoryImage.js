const CATEGORY_META = {
  world: { label: "WORLD & DIPLOMACY", bg1: "#e6effa", bg2: "#d0e1f5", accent: "#5d82b6" },
  politics: { label: "POLITICS", bg1: "#e6effa", bg2: "#d0e1f5", accent: "#5d82b6" },
  diplomacy: { label: "DIPLOMACY", bg1: "#e6effa", bg2: "#d0e1f5", accent: "#5d82b6" },
  tradfi: { label: "MARKETS & TRADE", bg1: "#e9f2f7", bg2: "#d3e4ee", accent: "#4e7c96" },
  business: { label: "BUSINESS", bg1: "#e9f2f7", bg2: "#d3e4ee", accent: "#4e7c96" },
  trade: { label: "TRADE", bg1: "#e9f2f7", bg2: "#d3e4ee", accent: "#4e7c96" },
  markets: { label: "MARKETS", bg1: "#e9f2f7", bg2: "#d3e4ee", accent: "#4e7c96" },
  crypto: { label: "DIGITAL ASSETS", bg1: "#e9f2f7", bg2: "#d3e4ee", accent: "#4e7c96" },
  energy: { label: "ENERGY & CLIMATE", bg1: "#eaf4f3", bg2: "#d2e7e5", accent: "#528a86" },
  science: { label: "SCIENCE & TECH", bg1: "#eaf4f3", bg2: "#d2e7e5", accent: "#528a86" },
  tech: { label: "TECHNOLOGY", bg1: "#eaf4f3", bg2: "#d2e7e5", accent: "#528a86" },
  health: { label: "HEALTH", bg1: "#eaf4f3", bg2: "#d2e7e5", accent: "#528a86" },
  policy: { label: "PUBLIC POLICY", bg1: "#edf0f9", bg2: "#d9e0f2", accent: "#6476a8" },
};

function escapeXml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Consistent editorial placeholder SVG used whenever an article has no
 * publisher-supplied image (avoids misleading unrelated stock photos).
 */
export function getEditorialPlaceholder(category, sourceName = "") {
  const key = String(category || "").toLowerCase();
  const meta = CATEGORY_META[key] || {
    label: "EDITORIAL DISPATCH",
    bg1: "#e7effa",
    bg2: "#d2e1f4",
    accent: "#5d82b6",
  };
  const sub = sourceName
    ? `${escapeXml(sourceName.slice(0, 28))} · No publisher photo`
    : "SOMNIA Editorial Placeholder";

  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 400">` +
    `<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">` +
    `<stop offset="0%" stop-color="${meta.bg1}"/>` +
    `<stop offset="100%" stop-color="${meta.bg2}"/>` +
    `</linearGradient></defs>` +
    `<rect width="640" height="400" fill="url(#g)"/>` +
    `<rect x="28" y="28" width="584" height="344" rx="14" fill="#ffffff" fill-opacity="0.45" stroke="${meta.accent}" stroke-opacity="0.35" stroke-width="2"/>` +
    `<line x1="170" y1="158" x2="470" y2="158" stroke="${meta.accent}" stroke-opacity="0.35" stroke-width="2"/>` +
    `<line x1="210" y1="242" x2="430" y2="242" stroke="${meta.accent}" stroke-opacity="0.35" stroke-width="2"/>` +
    `<text x="320" y="136" text-anchor="middle" font-family="Georgia,serif" font-size="17" letter-spacing="4" fill="${meta.accent}" font-weight="700">SOMNIA</text>` +
    `<text x="320" y="208" text-anchor="middle" font-family="Inter,sans-serif" font-size="22" letter-spacing="2" fill="#2c435e" font-weight="700">${escapeXml(meta.label)}</text>` +
    `<text x="320" y="276" text-anchor="middle" font-family="Inter,sans-serif" font-size="14" fill="#5e7694" font-weight="500">${sub}</text>` +
    `</svg>`;

  return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
}

export function getCategoryImage(category, sourceName = "") {
  return getEditorialPlaceholder(category, sourceName);
}

export function handleImageFallback(e, category = "", sourceName = "") {
  if (e.currentTarget.dataset.fallbackApplied) return;
  e.currentTarget.dataset.fallbackApplied = "1";
  e.currentTarget.src = getEditorialPlaceholder(category, sourceName);
}

export function formatShortDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 10);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}/${m}/${day}`;
}

export function formatLongDate(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}
