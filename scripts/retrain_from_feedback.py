"""Export and validate human-reviewed feedback JSONL and optionally trigger BERT retraining."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_API_URL = "http://localhost:8000/api/mlops/feedback/export"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "BERT_Classifier" / "data" / "processed" / "feedback_retrain.csv"


def load_jsonl_text(raw_text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rows.append(json.loads(stripped))
    return rows


def clean_and_deduplicate(raw_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    cleaned: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    invalid_count = 0

    for row in raw_rows:
        text = str(row.get("text") or row.get("title") or "").strip()
        label = row.get("label")
        if isinstance(label, bool) or label not in (0, 1) or not text:
            invalid_count += 1
            continue

        norm_key = " ".join(text.lower().split())
        if norm_key in seen_texts:
            continue
        seen_texts.add(norm_key)

        cleaned.append(
            {
                "text_clean": text,
                "label": int(label),
                "title": str(row.get("title") or "").strip(),
                "url": str(row.get("url") or "").strip(),
                "created_at": str(row.get("created_at") or "").strip(),
            }
        )

    return cleaned, invalid_count


def write_staging_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["text_clean", "label", "title", "url", "created_at"]
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_retrain_pipeline(
    feedback_jsonl: Path | None = None,
    api_url: str = DEFAULT_API_URL,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    min_samples: int = 10,
    dry_run: bool = False,
    run_train: bool = False,
) -> dict[str, Any]:
    if feedback_jsonl is not None:
        raw_text = feedback_jsonl.read_text(encoding="utf-8")
        source = str(feedback_jsonl)
    else:
        with urllib.request.urlopen(api_url, timeout=30) as resp:
            raw_text = resp.read().decode("utf-8")
        source = api_url

    raw_rows = load_jsonl_text(raw_text)
    cleaned_rows, invalid_count = clean_and_deduplicate(raw_rows)
    meets_threshold = len(cleaned_rows) >= min_samples

    summary: dict[str, Any] = {
        "source": source,
        "raw_count": len(raw_rows),
        "invalid_count": invalid_count,
        "valid_unique_count": len(cleaned_rows),
        "min_samples": min_samples,
        "meets_threshold": meets_threshold,
        "dry_run": dry_run,
        "wrote_csv": False,
        "output_csv": str(output_csv),
        "trained": False,
        "status": "skipped_below_threshold",
    }

    if not meets_threshold:
        return summary

    if dry_run:
        summary["status"] = "dry_run_ready"
        return summary

    write_staging_csv(cleaned_rows, output_csv)
    summary["wrote_csv"] = True
    summary["status"] = "staged"

    if run_train:
        bert_dir = REPO_ROOT / "BERT_Classifier"
        subprocess.run(
            [sys.executable, "-m", "src.classifier.train", "--config", "configs/classifier.yaml"],
            cwd=str(bert_dir),
            check=True,
        )
        summary["trained"] = True
        summary["status"] = "retrained"

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate human feedback JSONL, stage CSV for retraining, and optionally trigger BERT training."
    )
    parser.add_argument("--feedback-jsonl", type=Path, default=None, help="Path to local feedback JSONL export.")
    parser.add_argument("--api-url", type=str, default=DEFAULT_API_URL, help="Feedback export endpoint URL.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Staging CSV output path.")
    parser.add_argument("--min-samples", type=int, default=10, help="Minimum unique valid samples to proceed.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without writing files or training.")
    parser.add_argument("--run-train", action="store_true", help="Run BERT training after staging the CSV.")
    args = parser.parse_args()

    result = run_retrain_pipeline(
        feedback_jsonl=args.feedback_jsonl,
        api_url=args.api_url,
        output_csv=args.output_csv,
        min_samples=args.min_samples,
        dry_run=args.dry_run,
        run_train=args.run_train,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
