"""Unit tests for PTC dataset preparation and split integrity."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.classifier.dataset import add_context_column, article_to_sentences, clean_text


def test_offset_first_alignment():
    raw = "Big Headline\n\nGeneva - The outbreak appeared to slow down.\nNormal sentence."
    start = raw.index("appeared")
    end = start + len("appeared")

    rows = article_to_sentences("999", raw, [(start, end)], [("Doubt", start, end)], min_overlap=1)
    assert len(rows) == 3
    assert rows[0]["is_title"] is True
    assert rows[0]["label"] == 0
    assert rows[1]["label"] == 1
    assert rows[1]["techniques"] == "Doubt"
    assert rows[2]["label"] == 0


def test_clean_text():
    raw = "“SHAMEFUL!”   she said at https://example.com/news"
    assert clean_text(raw) == '"SHAMEFUL!" she said at'
    assert clean_text("Rombot’s  \xa0 case") == "Rombot's case"


def test_add_context_column():
    df = pd.DataFrame(
        [
            {"article_id": "a1", "sent_idx": 0, "is_title": True, "text_clean": "Headline"},
            {"article_id": "a1", "sent_idx": 1, "is_title": False, "text_clean": "First sentence."},
            {"article_id": "a1", "sent_idx": 2, "is_title": False, "text_clean": ""},
            {"article_id": "a1", "sent_idx": 3, "is_title": False, "text_clean": "Last sentence."},
        ]
    )
    out = add_context_column(df, window=1, include_title=True)
    assert out.loc[out["sent_idx"] == 0, "context_clean"].iloc[0] == "Next: First sentence."
    assert out.loc[out["sent_idx"] == 1, "context_clean"].iloc[0] == "Title: Headline | Prev: Headline | Next: Last sentence."
    assert out.loc[out["sent_idx"] == 3, "context_clean"].iloc[0] == "Title: Headline | Prev: First sentence."


def test_processed_splits_zero_leakage():
    csv_path = Path("data/processed/ptc_sentences.csv")
    manifest_path = Path("data/processed/split_manifest.json")
    if not (csv_path.exists() and manifest_path.exists()):
        pytest.skip("DVC-tracked processed splits not present in CI")

    df = pd.read_csv(csv_path, keep_default_na=False)
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    assert set(df["label"].unique()).issubset({0, 1})
    assert (df["text_raw"].str.len() > 0).all()

    dev_arts = set(df.loc[df["split"] == "dev", "article_id"].astype(str))
    test_arts = set(df.loc[df["split"] == "test", "article_id"].astype(str))
    assert dev_arts.isdisjoint(test_arts)

    dev_groups = set(df.loc[df["split"] == "dev", "group_id"])
    test_groups = set(df.loc[df["split"] == "test", "group_id"])
    assert dev_groups.isdisjoint(test_groups)

    for k in range(manifest["n_folds"]):
        val_arts = set(df.loc[(df["split"] == "dev") & (df["fold"] == k), "article_id"].astype(str))
        tr_arts = set(df.loc[(df["split"] == "dev") & (df["fold"] != k), "article_id"].astype(str))
        assert len(val_arts) > 0 and val_arts.isdisjoint(tr_arts)
