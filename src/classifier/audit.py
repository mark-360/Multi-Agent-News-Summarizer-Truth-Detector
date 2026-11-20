"""Phase 1 data audit script for PTC and QCRI/ProBel, logged to MLflow."""

import argparse
import glob
import importlib.metadata
import json
import sys
from collections import Counter
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml


def pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def percentiles(values):
    arr = np.asarray(values, dtype=np.int64)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": int(arr.max()),
    }


def get_env_summary():
    gpu = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {"name": props.name, "vram_gb": round(props.total_memory / (1024**3), 2)}
    pkgs = ["torch", "transformers", "datasets", "mlflow", "dvc", "scikit-learn", "nltk", "ftfy", "sentencepiece", "pytest"]
    return {
        "python": sys.version.split()[0],
        "cuda_available": torch.cuda.is_available(),
        "gpu": gpu,
        "packages": {p: pkg_version(p) for p in pkgs},
    }


def get_ptc_summary(df, raw_dir):
    art_stats = df.groupby("article_id").agg(n=("label", "count"), pos=("label", "sum"))
    density = art_stats["pos"] / art_stats["n"]

    # Check 5 raw span slices to confirm offset alignment on disk.
    raw_checks = []
    with open(raw_dir / "train-task1-SI.labels", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 5:
                break
            aid, s, e = line.rstrip("\r\n").split("\t")
            with open(raw_dir / "train-articles" / f"article{aid}.txt", encoding="utf-8", newline="") as af:
                raw_txt = af.read()
            raw_checks.append({"article_id": aid, "start": int(s), "end": int(e), "text": raw_txt[int(s) : int(e)]})

    # Inspect dev partition and dev-task-TC-template.out.
    dev_files = glob.glob(str(raw_dir / "dev-articles" / "article*.txt"))
    dev_rows = []
    tmpl_path = raw_dir / "dev-task-TC-template.out"
    if tmpl_path.exists():
        with open(tmpl_path, encoding="utf-8") as f:
            dev_rows = [ln.rstrip("\r\n").split("\t") for ln in f if ln.strip()]

    # Count the 14 Task 2 propaganda techniques.
    tech_counts = Counter()
    with open(raw_dir / "train-task2-TC.labels", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2:
                tech_counts[parts[1]] += 1

    # List multi-article near-duplicate groups.
    dup_groups = {}
    for gid, grp in df[["article_id", "group_id"]].drop_duplicates().groupby("group_id"):
        if len(grp) > 1:
            dup_groups[gid] = sorted(grp["article_id"].astype(str).tolist())

    return {
        "train_articles": int(df["article_id"].nunique()),
        "total_sentences": int(len(df)),
        "title_sentences": int(df["is_title"].sum()),
        "body_sentences": int((~df["is_title"]).sum()),
        "positive_sentences": int(df["label"].sum()),
        "negative_sentences": int((df["label"] == 0).sum()),
        "positive_ratio": round(float(df["label"].mean()), 4),
        "title_positive_ratio": round(float(df.loc[df["is_title"], "label"].mean()), 4),
        "body_positive_ratio": round(float(df.loc[~df["is_title"], "label"].mean()), 4),
        "article_density": {
            "zero_prop_articles": int((art_stats["pos"] == 0).sum()),
            "min": round(float(density.min()), 4),
            "p25": round(float(density.quantile(0.25)), 4),
            "median": round(float(density.median()), 4),
            "mean": round(float(density.mean()), 4),
            "p75": round(float(density.quantile(0.75)), 4),
            "max": round(float(density.max()), 4),
        },
        "raw_span_slice_checks": raw_checks,
        "dev_partition": {
            "dev_articles": len(dev_files),
            "template_rows": len(dev_rows),
            "template_unique_articles": len({r[0] for r in dev_rows}),
            "template_technique_values": sorted({r[1] for r in dev_rows if len(r) > 1}),
        },
        "technique_counts": dict(tech_counts.most_common()),
        "near_dup_groups": dup_groups,
    }


def get_token_summary(df):
    out = {
        "words_raw": percentiles([len(t.split()) for t in df["text_raw"]]),
        "words_clean": percentiles([len(t.split()) for t in df["text_clean"]]),
        "tokenizer_status": "not_run",
    }
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained("bert-base-cased")
        p1_lens = [len(ids) for ids in tok(df["text_clean"].tolist(), truncation=False, padding=False)["input_ids"]]
        p2_lens = [
            len(ids)
            for ids in tok(df["text_clean"].tolist(), df["context_clean"].tolist(), truncation=False, padding=False)["input_ids"]
        ]
        out["tokenizer_status"] = "ok (bert-base-cased)"
        out["p1_bert_tokens"] = percentiles(p1_lens)
        out["p2_bert_tokens"] = percentiles(p2_lens)
        out["p1_gt_128_pct"] = round(float(np.mean(np.asarray(p1_lens) > 128) * 100), 2)
        out["p2_gt_256_pct"] = round(float(np.mean(np.asarray(p2_lens) > 256) * 100), 2)
    except Exception as exc:
        out["tokenizer_status"] = f"error: {exc}"
    return out


def get_split_summary(df, n_folds):
    def stats(sub):
        return {
            "articles": int(sub["article_id"].nunique()),
            "sentences": int(len(sub)),
            "pos_sentences": int(sub["label"].sum()),
            "pos_ratio": round(float(sub["label"].mean()), 4),
        }

    dev_arts = set(df.loc[df["split"] == "dev", "article_id"].astype(str))
    test_arts = set(df.loc[df["split"] == "test", "article_id"].astype(str))
    fold_overlaps = [
        len(
            set(df.loc[(df["split"] == "dev") & (df["fold"] == k), "article_id"])
            & set(df.loc[(df["split"] == "dev") & (df["fold"] != k), "article_id"])
        )
        for k in range(n_folds)
    ]
    return {
        "dev_test_article_overlap": len(dev_arts & test_arts),
        "max_fold_article_overlap": max(fold_overlaps),
        "test": stats(df[df["split"] == "test"]),
        "folds": {f"fold_{k}": stats(df[(df["split"] == "dev") & (df["fold"] == k)]) for k in range(n_folds)},
    }


def audit_probel(df):
    report = {"dataset_id": "QCRI/ProBel"}
    try:
        from datasets import get_dataset_config_names, load_dataset
        from huggingface_hub import HfApi, hf_hub_download

        info = HfApi().dataset_info("QCRI/ProBel", files_metadata=True)
        total_mb = round(sum((s.size or 0) for s in (info.siblings or [])) / (1024**2), 2)
        report["repo_size_mb"] = total_mb
        report["tags"] = info.tags or []

        try:
            readme_path = hf_hub_download("QCRI/ProBel", "README.md", repo_type="dataset")
            with open(readme_path, encoding="utf-8", errors="replace") as f:
                report["readme_excerpt"] = f.read(3000)
        except Exception as exc:
            report["readme_excerpt"] = f"unavailable: {exc}"

        configs = get_dataset_config_names("QCRI/ProBel")
        report["configs"] = configs
        cfg_name = "english" if "english" in configs else (configs[0] if configs else None)
        ds = load_dataset("QCRI/ProBel", cfg_name) if cfg_name else load_dataset("QCRI/ProBel")

        ptc_sents = {" ".join(s.lower().split()) for s in df["text_clean"] if s}
        splits_info = {}
        samples = []
        overlap_by_split = {}

        for split_name, split_ds in ds.items():
            label_dists = {}
            for col in split_ds.column_names:
                if any(k in col.lower() for k in ("label", "prop", "class", "binary", "source_dataset")):
                    vals = split_ds[col]
                    if vals and not isinstance(vals[0], (list, dict)):
                        label_dists[col] = dict(Counter(str(v) for v in vals).most_common(15))

            splits_info[split_name] = {
                "num_rows": len(split_ds),
                "columns": {k: str(v) for k, v in split_ds.features.items()},
                "label_distributions": label_dists,
            }

            if not samples:
                for i in range(min(20, len(split_ds))):
                    row = dict(split_ds[i])
                    samples.append({k: (v[:240] + "..." if isinstance(v, str) and len(v) > 240 else v) for k, v in row.items()})

            str_cols = [c for c in split_ds.column_names if len(split_ds) and isinstance(split_ds[0][c], str)]
            split_overlap = 0
            for row in split_ds:
                if any(" ".join(str(row[c]).lower().split()) in ptc_sents for c in str_cols):
                    split_overlap += 1
            overlap_by_split[split_name] = split_overlap

        report["status"] = "loaded"
        report["chosen_config"] = cfg_name
        report["splits"] = splits_info
        report["sample_rows_20"] = samples
        report["exact_sentence_overlap_with_ptc"] = overlap_by_split
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def run_audit(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(cfg["paths"]["processed_csv"], keep_default_na=False)
    report = {
        "environment": get_env_summary(),
        "ptc": get_ptc_summary(df, Path(cfg["paths"]["raw_ptc_dir"])),
        "token_lengths": get_token_summary(df),
        "splits": get_split_summary(df, cfg["splitting"]["n_folds"]),
        "probel": audit_probel(df),
    }

    report_path = Path(cfg["paths"]["audit_report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name="phase1_data_audit"):
        mlflow.log_params(
            {
                "seed": cfg["seed"],
                "test_size": cfg["splitting"]["test_size"],
                "n_folds": cfg["splitting"]["n_folds"],
                "probel_status": report["probel"].get("status", "unknown"),
            }
        )
        metrics = {
            "train_articles": report["ptc"]["train_articles"],
            "total_sentences": report["ptc"]["total_sentences"],
            "positive_sentences": report["ptc"]["positive_sentences"],
            "positive_ratio": report["ptc"]["positive_ratio"],
            "test_pos_ratio": report["splits"]["test"]["pos_ratio"],
            "near_dup_groups": len(report["ptc"]["near_dup_groups"]),
        }
        if "p1_bert_tokens" in report["token_lengths"]:
            metrics["p1_tok_p95"] = report["token_lengths"]["p1_bert_tokens"]["p95"]
            metrics["p1_tok_p99"] = report["token_lengths"]["p1_bert_tokens"]["p99"]
            metrics["p2_tok_p95"] = report["token_lengths"]["p2_bert_tokens"]["p95"]
            metrics["p2_tok_p99"] = report["token_lengths"]["p2_bert_tokens"]["p99"]
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(cfg["paths"]["split_manifest"])

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 1 PTC + QCRI/ProBel data audit.")
    parser.add_argument("--config", default="configs/classifier.yaml")
    args = parser.parse_args()
    res = run_audit(args.config)
    print(f"PTC: {res['ptc']['train_articles']} articles, {res['ptc']['total_sentences']} sentences, pos={res['ptc']['positive_ratio']:.2%}")
    print(f"Tokenizer: {res['token_lengths']['tokenizer_status']} | ProBel: {res['probel']['status']}")
