"""Offset-first PTC dataset loader, simple text cleaner, P2 context builder, and 5-fold splitter."""

import argparse
import glob
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import ftfy
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_labels(si_path, tc_path):
    si_spans = defaultdict(list)
    tc_spans = defaultdict(list)
    with open(si_path, encoding="utf-8") as f:
        for line in f:
            aid, start, end = line.rstrip("\r\n").split("\t")
            si_spans[aid].append((int(start), int(end)))
    if tc_path.exists():
        with open(tc_path, encoding="utf-8") as f:
            for line in f:
                aid, tech, start, end = line.rstrip("\r\n").split("\t")
                tc_spans[aid].append((tech, int(start), int(end)))
    return si_spans, tc_spans


def article_to_sentences(article_id, raw_text, si_spans, tc_spans, min_overlap=1):
    rows = []
    for sent_idx, match in enumerate(re.finditer(r"[^\r\n]+", raw_text)):
        s_start, s_end = match.start(), match.end()
        has_span = any(min(s_end, e) - max(s_start, s) >= min_overlap for s, e in si_spans)
        techs = sorted({t for t, s, e in tc_spans if min(s_end, e) - max(s_start, s) >= min_overlap})
        rows.append(
            {
                "article_id": article_id,
                "sent_idx": sent_idx,
                "is_title": sent_idx == 0,
                "text_raw": match.group(0),
                "label": int(has_span),
                "techniques": "|".join(techs),
            }
        )
    return rows


def clean_text(text):
    text = ftfy.fix_text(text)
    text = re.sub(r"https?://\S+", "", text)
    return " ".join(text.split())


def add_context_column(df, window=1, include_title=True):
    out = df.sort_values(["article_id", "sent_idx"]).copy()
    contexts = [""] * len(out)
    for _, grp in out.groupby("article_id", sort=False):
        idxs = grp.index.tolist()
        texts = grp["text_clean"].tolist()
        title = texts[0] if texts and grp["is_title"].iloc[0] else ""
        for pos, row_idx in enumerate(idxs):
            parts = []
            if include_title and pos > 0 and title:
                parts.append(f"Title: {title}")
            for prev_t in [t for t in texts[:pos] if t][-window:]:
                parts.append(f"Prev: {prev_t}")
            for next_t in [t for t in texts[pos + 1 :] if t][:window]:
                parts.append(f"Next: {next_t}")
            contexts[row_idx] = " | ".join(parts)
    out["context_clean"] = contexts
    return out


def group_near_duplicates(article_ids, texts, threshold=0.85):
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=20000)
    tfidf = vec.fit_transform(texts)
    _, labels = connected_components((tfidf @ tfidf.T) >= threshold, directed=False)
    return dict(zip(article_ids, [f"group_{gid}" for gid in labels]))


def assign_splits(df, group_map, test_size=0.15, n_folds=5, density_bins=4, seed=42):
    out = df.copy()
    out["group_id"] = out["article_id"].map(group_map)

    grp_stats = out.groupby("group_id", sort=True).agg(n=("label", "count"), pos=("label", "sum")).reset_index()
    grp_stats["density_bin"] = pd.qcut(grp_stats["pos"] / grp_stats["n"], q=density_bins, labels=False, duplicates="drop")
    _, test_grps = train_test_split(grp_stats, test_size=test_size, stratify=grp_stats["density_bin"], random_state=seed)
    test_grp_set = set(test_grps["group_id"])

    art_df = out[~out["group_id"].isin(test_grp_set)][["article_id", "group_id"]].drop_duplicates().reset_index(drop=True)
    bin_by_group = dict(zip(grp_stats["group_id"], grp_stats["density_bin"]))
    art_df["density_bin"] = art_df["group_id"].map(bin_by_group)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_map = {}
    for fold, (_, val_idx) in enumerate(sgkf.split(art_df, art_df["density_bin"], groups=art_df["group_id"])):
        for aid in art_df.iloc[val_idx]["article_id"]:
            fold_map[aid] = fold

    out["split"] = np.where(out["group_id"].isin(test_grp_set), "test", "dev")
    out["fold"] = out["article_id"].map(lambda aid: fold_map.get(aid, -1))

    # Sanity check: zero article or duplicate-group leakage across splits and folds.
    assert set(out.loc[out["split"] == "dev", "article_id"]).isdisjoint(set(out.loc[out["split"] == "test", "article_id"]))
    assert set(out.loc[out["split"] == "dev", "group_id"]).isdisjoint(set(out.loc[out["split"] == "test", "group_id"]))
    for k in range(n_folds):
        val_arts = set(out.loc[(out["split"] == "dev") & (out["fold"] == k), "article_id"])
        train_arts = set(out.loc[(out["split"] == "dev") & (out["fold"] != k), "article_id"])
        assert val_arts.isdisjoint(train_arts)

    manifest = {
        "seed": seed,
        "test_size": test_size,
        "n_folds": n_folds,
        "total_articles": int(out["article_id"].nunique()),
        "total_groups": int(grp_stats["group_id"].nunique()),
        "test_articles": sorted(out.loc[out["split"] == "test", "article_id"].unique()),
        "folds": {str(k): sorted(out.loc[out["fold"] == k, "article_id"].unique()) for k in range(n_folds)},
    }
    return out, manifest


def build_dataset(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])

    raw_dir = Path(cfg["paths"]["raw_ptc_dir"])
    si_spans, tc_spans = load_labels(raw_dir / "train-task1-SI.labels", raw_dir / "train-task2-TC.labels")

    rows, art_ids, art_texts = [], [], []
    for fp in sorted(glob.glob(str(raw_dir / "train-articles" / "article*.txt"))):
        aid = os.path.basename(fp).replace("article", "").replace(".txt", "")
        with open(fp, encoding="utf-8", newline="") as f:  # keep raw offsets intact on Windows
            raw_text = f.read()
        art_ids.append(aid)
        art_texts.append(raw_text)
        rows.extend(article_to_sentences(aid, raw_text, si_spans[aid], tc_spans[aid], cfg["preprocessing"]["min_overlap_chars"]))

    df = pd.DataFrame(rows)
    df["text_clean"] = [clean_text(t) for t in df["text_raw"]]
    df = add_context_column(df, cfg["preprocessing"]["context_window"], cfg["preprocessing"]["include_title_in_context"])
    group_map = group_near_duplicates(art_ids, art_texts, cfg["splitting"]["near_dup_cosine_threshold"])
    df, manifest = assign_splits(
        df,
        group_map,
        cfg["splitting"]["test_size"],
        cfg["splitting"]["n_folds"],
        cfg["splitting"]["density_bins"],
        cfg["seed"],
    )

    out_csv = Path(cfg["paths"]["processed_csv"])
    out_manifest = Path(cfg["paths"]["split_manifest"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return df, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build processed PTC dataset and 5-fold splits.")
    parser.add_argument("--config", default="configs/classifier.yaml")
    args = parser.parse_args()
    df, manifest = build_dataset(args.config)
    print(
        f"Built {len(df)} sentences across {manifest['total_articles']} articles "
        f"({manifest['total_groups']} dup groups) | pos={df['label'].sum()}/{len(df)} ({df['label'].mean():.2%})"
    )
