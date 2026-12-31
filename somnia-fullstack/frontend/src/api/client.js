const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      "ngrok-skip-browser-warning": "true",
      ...(options.headers || {}),
    },
    ...options,
  });
  if (!res.ok) {
    let msg = "Something went wrong. Please try again.";
    try {
      const data = await res.json();
      if (data.detail) msg = data.detail;
    } catch {
      // ignore non-JSON error
    }
    throw new Error(msg);
  }
  return res.json();
}

export function getFeed({ q = "", category = "", filter = "all", limit = 25 } = {}) {
  const params = new URLSearchParams();
  if (q) params.set("q", q);
  if (category) params.set("category", category);
  if (filter) params.set("filter", filter);
  params.set("limit", String(limit));
  return request(`/api/feed?${params.toString()}`);
}

export function getSummary() {
  return request("/api/summary");
}

export function getStoryDetail(storyId) {
  return request(`/api/stories/${encodeURIComponent(storyId)}`);
}

export function submitUrlCheck(url) {
  return request("/api/check-url", {
    method: "POST",
    body: JSON.stringify({ url }),
  });
}

export function getRecentChecks(limit = 6) {
  return request(`/api/checks?limit=${limit}`);
}

export function getCheckDetail(checkId) {
  return request(`/api/checks/${encodeURIComponent(checkId)}`);
}

export function getSources() {
  return request("/api/sources");
}

export function getRandomFishingStory(excludeIds = []) {
  const params = new URLSearchParams();
  if (excludeIds.length) params.set("exclude", excludeIds.join(","));
  const qs = params.toString();
  return request(`/api/fishing/random${qs ? `?${qs}` : ""}`);
}

export function submitFishingGuess({ clientId, storyId, guessPropaganda }) {
  return request("/api/fishing/guess", {
    method: "POST",
    body: JSON.stringify({
      client_id: clientId,
      story_id: storyId,
      guess_propaganda: guessPropaganda,
    }),
  });
}

export function getFishingStats(clientId) {
  return request(`/api/fishing/stats?client_id=${encodeURIComponent(clientId)}`);
}

export function getMlopsOverview(limit = 25) {
  return request(`/api/mlops/overview?limit=${limit}`);
}

export function getMlopsPrometheus() {
  return request("/api/mlops/prometheus");
}

export function getMlopsMlflow() {
  return request("/api/mlops/mlflow");
}

export function getMlopsDrift() {
  return request("/api/mlops/drift");
}

export function getMlopsFeedback(limit = 30) {
  return request(`/api/mlops/feedback?limit=${limit}`);
}

export function submitMlopsFeedback(payload) {
  return request("/api/mlops/feedback", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getFeedbackExportUrl() {
  return `${API_BASE}/api/mlops/feedback/export`;
}
