"""Deterministic swappable mock layer mirroring the real repo models.

Contract matches:
- Summarizer -> summarize_text(title, text)
- agents/03_claim-extractor.py + 04_evidence-retriever.py -> extract_claims(title, text, articles)
- BERT_Classifier + Gemma_Propaganda_Detector + Gemma_Propaganda_Judge -> score_propaganda_and_truth(...)
"""

import hashlib
import re
from typing import Any, Optional

# Lexical patterns for deterministic propaganda framing detection
FRAMING_PATTERNS: list[tuple[str, str]] = [
    (r"immediate catastrophic termination", "Loaded Language"),
    (r"total rural ruin and financial collapse within weeks", "Appeal to Fear"),
    (r"imminent total blackout disaster", "Appeal to Fear"),
    (r"catastrophic coastal substation failure", "Exaggeration"),
    (r"secret total siege", "Appeal to Fear"),
    (r"emergency panic buying", "Appeal to Fear"),
    (r"unfounded claims|falsely alleges|lacks evidence", "Loaded Language"),
    (r"total collapse|complete ruin|catastrophic|disaster|destroy|betrayal|hoax|corrupt regime|shocking truth|wake up", "Loaded Language"),
    (r"before it's too late|within weeks|overnight collapse|panic|crisis looms", "Appeal to Fear"),
    (r"insiders are hiding|cover-up|secret plot|they don't want you to know", "Conspiracy Framing"),
    (r"only choice|either we|no other option", "False Dilemma"),
]

# Non-spoiling replacements for fishing nutshells so verdicts are never leaked
SPOILER_TERMS = re.compile(
    r"\b(unfounded|falsely|lacks evidence|propaganda|disinformation|misleading|fake|hoax|refuted|debunked)\b",
    re.IGNORECASE,
)


def _stable_int(seed_text: str, low: int, high: int) -> int:
    digest = hashlib.sha256(seed_text.strip().lower().encode("utf-8")).hexdigest()
    val = int(digest[:8], 16)
    return low + (val % (high - low + 1))


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+", clean)
    return [p.strip() for p in parts if len(p.strip()) > 12]


def summarize_text(title: str, text: str) -> dict[str, Any]:
    """Return a concise 2-sentence nutshell and essential bullet points."""
    sentences = _split_sentences(text)
    if len(sentences) >= 2:
        nutshell = f"{sentences[0]} {sentences[1]}"
    elif len(sentences) == 1:
        nutshell = sentences[0]
    else:
        nutshell = f"Coverage of {title.strip()} based on current dispatches and public filings."

    if len(nutshell) > 290:
        nutshell = nutshell[:287].rsplit(" ", 1)[0] + "..."

    points = sentences[:3] if sentences else [nutshell]
    return {
        "nutshell": nutshell,
        "essential_points": points,
    }


def make_non_spoiling_nutshell(title: str, summary: str) -> str:
    """Create a neutral fishing-game blurb that never reveals whether a story is propaganda."""
    sentences = _split_sentences(summary)
    base = sentences[0] if sentences else title
    cleaned = SPOILER_TERMS.sub("disputed", base)
    if len(cleaned) > 210:
        cleaned = cleaned[:207].rsplit(" ", 1)[0] + "..."
    return cleaned


def score_propaganda_and_truth(
    title: str,
    text: str,
    corroboration: int = 1,
) -> dict[str, Any]:
    """Deterministically score truth_score (0-100), is_propaganda (bool), and flagged_excerpts."""
    combined = f"{title} {text}".strip()
    sentences = _split_sentences(text) or [title]
    flagged_excerpts: list[dict[str, str]] = []
    seen_phrases: set[str] = set()

    for pattern, technique in FRAMING_PATTERNS:
        regex = re.compile(pattern, re.IGNORECASE)
        for sent in sentences:
            match = regex.search(sent)
            if match:
                phrase = match.group(0)
                key = phrase.lower()
                if key not in seen_phrases:
                    seen_phrases.add(key)
                    flagged_excerpts.append(
                        {
                            "quote": sent,
                            "phrase": phrase,
                            "technique": technique,
                        }
                    )
                break
        if len(flagged_excerpts) >= 3:
            break

    # Also check title for sensationalist markers if body was sparse
    title_hits = sum(
        1 for pat, _ in FRAMING_PATTERNS if re.search(pat, title or "", re.IGNORECASE)
    )
    total_hits = len(flagged_excerpts) + title_hits

    # Deterministic base score influenced by corroboration and lexical hits
    if total_hits >= 2 or (total_hits >= 1 and corroboration <= 1):
        is_propaganda = True
        truth_score = _stable_int(title, 18, 39)
        if not flagged_excerpts:
            flagged_excerpts.append(
                {
                    "quote": sentences[0],
                    "phrase": title.split(":")[0][:48],
                    "technique": "Loaded Language",
                }
            )
    else:
        # Occasional deterministic propaganda classification for single-source sensational items
        roll = _stable_int(f"prop:{title}", 0, 99)
        if corroboration <= 1 and roll < 22:
            is_propaganda = True
            truth_score = _stable_int(title, 24, 44)
            excerpt_sent = sentences[0]
            words = excerpt_sent.split()
            phrase = " ".join(words[2:7]) if len(words) >= 7 else excerpt_sent[:42]
            flagged_excerpts.append(
                {
                    "quote": excerpt_sent,
                    "phrase": phrase,
                    "technique": "Selective Framing",
                }
            )
        else:
            is_propaganda = False
            boost = min(corroboration * 2, 10)
            base = _stable_int(title, 76, 88)
            truth_score = min(97, base + boost)
            flagged_excerpts = []

    return {
        "truth_score": int(truth_score),
        "is_propaganda": bool(is_propaganda),
        "flagged_excerpts": flagged_excerpts[:3],
    }


def extract_claims(
    title: str,
    text: str,
    articles: Optional[list[dict[str, Any]]] = None,
    is_propaganda: Optional[bool] = None,
) -> list[dict[str, str]]:
    """Extract 2-3 verifiable factual claims with Supported/Contradicted status and outlet links."""
    sentences = _split_sentences(text)
    if not sentences:
        sentences = [title]

    if is_propaganda is None:
        is_propaganda = score_propaganda_and_truth(title, text)["is_propaganda"]

    ref_articles = articles or []
    default_outlets = [
        ("Reuters Desk", "https://www.reuters.com/"),
        ("Associated Press", "https://apnews.com/"),
        ("Official Public Record", "https://newsflash.sh/"),
    ]

    claims: list[dict[str, str]] = []
    candidates = [title.strip()] + [s for s in sentences if s.strip().lower() != title.strip().lower()]

    for idx, raw_claim in enumerate(candidates[:3]):
        claim_text = raw_claim.rstrip(".") + "."
        if len(claim_text) > 145:
            claim_text = claim_text[:142].rsplit(" ", 1)[0] + "..."

        if idx < len(ref_articles):
            ev_label = ref_articles[idx].get("source") or default_outlets[idx % len(default_outlets)][0]
            ev_url = ref_articles[idx].get("url") or default_outlets[idx % len(default_outlets)][1]
        else:
            ev_label, ev_url = default_outlets[idx % len(default_outlets)]

        if is_propaganda and idx == 0:
            status = "Contradicted"
        elif is_propaganda and idx == 1 and _stable_int(claim_text, 0, 1) == 0:
            status = "Contradicted"
        else:
            status = "Supported"

        claims.append(
            {
                "claim": claim_text,
                "status": status,
                "evidence_label": ev_label,
                "evidence_url": ev_url,
            }
        )

    return claims
