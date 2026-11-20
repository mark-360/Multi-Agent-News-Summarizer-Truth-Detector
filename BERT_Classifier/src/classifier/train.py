"""Phase 2 training, TF-IDF baseline, ablation, 2-stage grid search, and MLflow logging."""

import argparse
import json
import tempfile
import time
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render plots off-screen without opening a GUI window
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.classifier.dataset import set_seed


def load_data(cfg):
    df = pd.read_csv(cfg["paths"]["processed_csv"], keep_default_na=False)
    return df[df["split"] == "dev"].reset_index(drop=True)


def find_best_threshold(y_true, probs):
    best_t = 0.5
    best_f1 = -1.0
    for t in np.arange(0.10, 0.91, 0.02):
        score = f1_score(y_true, (probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(round(t, 2))

    preds = (probs >= best_t).astype(int)
    metrics = {
        "threshold": best_t,
        "f1_pos": float(f1_score(y_true, preds, zero_division=0)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
    }
    return best_t, metrics


def save_error_analysis(val_df, probs, threshold, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = val_df["label"].to_numpy()
    preds = (probs >= threshold).astype(int)

    cm = confusion_matrix(y_true, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Neutral", "Propaganda"],
        yticklabels=["Neutral", "Propaganda"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    work = val_df.copy()
    work["article_id"] = work["article_id"].astype(str)
    work["prob"] = np.round(probs, 4)
    work["pred"] = preds

    fp_df = work[(work["label"] == 0) & (work["pred"] == 1)].sort_values("prob", ascending=False).head(5)
    fn_df = work[(work["label"] == 1) & (work["pred"] == 0)].sort_values("prob", ascending=True).head(5)

    tech_tot = {}
    tech_hit = {}
    for row in work[work["label"] == 1].itertuples():
        if not row.techniques:
            continue
        for tech in row.techniques.split("|"):
            tech_tot[tech] = tech_tot.get(tech, 0) + 1
            if row.pred == 1:
                tech_hit[tech] = tech_hit.get(tech, 0) + 1

    per_tech = {
        t: {"caught": tech_hit.get(t, 0), "total": tot, "recall": round(tech_hit.get(t, 0) / tot, 4)}
        for t, tot in sorted(tech_tot.items(), key=lambda kv: kv[1], reverse=True)
    }

    fp_cols = ["article_id", "sent_idx", "prob", "text_clean"]
    fn_cols = ["article_id", "sent_idx", "prob", "techniques", "text_clean"]
    analysis = {
        "threshold": threshold,
        "false_positives": fp_df[fp_cols].rename(columns={"text_clean": "text"}).to_dict("records"),
        "false_negatives": fn_df[fn_cols].rename(columns={"text_clean": "text"}).to_dict("records"),
        "per_technique_recall": per_tech,
    }
    with open(out_dir / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    return analysis


def run_tfidf_baseline(dev_df, cfg):
    folds = sorted(dev_df["fold"].unique())
    y = dev_df["label"].to_numpy()
    best_by_prep = {}

    for prep in ["p0", "p1"]:
        col = "text_raw" if prep == "p0" else "text_clean"
        texts = dev_df[col].to_numpy()
        best = None
        for ngram, c in product([(1, 1), (1, 2)], [0.1, 0.5, 1.0, 2.0, 5.0]):
            oof_probs = np.zeros(len(dev_df))
            for k in folds:
                tr_mask = (dev_df["fold"] != k).to_numpy()
                va_mask = (dev_df["fold"] == k).to_numpy()
                vec = TfidfVectorizer(max_features=30000, ngram_range=ngram, sublinear_tf=True)
                X_tr = vec.fit_transform(texts[tr_mask])
                X_va = vec.transform(texts[va_mask])
                clf = LogisticRegression(C=c, class_weight="balanced", max_iter=1000, random_state=cfg["seed"])
                clf.fit(X_tr, y[tr_mask])
                oof_probs[va_mask] = clf.predict_proba(X_va)[:, 1]
            t, metrics = find_best_threshold(y, oof_probs)
            if best is None or metrics["f1_pos"] > best["metrics"]["f1_pos"]:
                best = {"prep": prep, "ngram": ngram, "C": c, "threshold": t, "metrics": metrics, "oof_probs": oof_probs}

        best_by_prep[prep] = best
        with mlflow.start_run(run_name=f"tfidf_{prep}_best"):
            mlflow.log_params({"model": "tfidf_logreg", "prep_mode": prep, "ngram_range": str(best["ngram"]), "C": best["C"]})
            mlflow.log_metrics({f"oof_{k}": v for k, v in best["metrics"].items()})
            with tempfile.TemporaryDirectory() as tmp:
                save_error_analysis(dev_df, best["oof_probs"], best["threshold"], tmp)
                mlflow.log_artifacts(tmp)
        m = best["metrics"]
        print(
            f"TF-IDF [{prep}] ngram={best['ngram']} C={best['C']} -> "
            f"F1={m['f1_pos']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} PR-AUC={m['pr_auc']:.4f} thr={best['threshold']}"
        )

    winner = max(best_by_prep.values(), key=lambda x: x["metrics"]["f1_pos"])
    col = "text_raw" if winner["prep"] == "p0" else "text_clean"
    vec = TfidfVectorizer(max_features=30000, ngram_range=winner["ngram"], sublinear_tf=True)
    clf = LogisticRegression(C=winner["C"], class_weight="balanced", max_iter=1000, random_state=cfg["seed"])
    clf.fit(vec.fit_transform(dev_df[col]), y)
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    print("Top 15 + features:", list(names[np.argsort(coefs)[-15:][::-1]]))
    print("Top 15 - features:", list(names[np.argsort(coefs)[:15]]))


class SentenceDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[idx])
        return item


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)  # probability assigned to the true class
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def make_loss_fn(loss_type, train_labels, device, focal_gamma=2.0):
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    if loss_type == "focal":
        return FocalLoss(gamma=focal_gamma)
    counts = np.bincount(train_labels, minlength=2).astype(float)
    weights = len(train_labels) / (2.0 * np.maximum(counts, 1.0))
    if loss_type == "sqrt_weighted_ce":
        weights = np.sqrt(weights)
    weights = weights / weights.mean()  # keep loss scale comparable to unweighted CE
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))


def encode_texts(tokenizer, df, prep_mode, max_len):
    if prep_mode == "p0":
        return tokenizer(df["text_raw"].tolist(), truncation=True, max_length=max_len)
    if prep_mode == "p1":
        return tokenizer(df["text_clean"].tolist(), truncation=True, max_length=max_len)
    return tokenizer(df["text_clean"].tolist(), df["context_clean"].tolist(), truncation="only_second", max_length=max_len)


def predict_probs(model, loader, device):
    model.eval()
    probs = []
    use_cuda = device.type == "cuda"
    with torch.no_grad():
        for batch in loader:
            batch.pop("labels", None)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_cuda):  # fp16 mixed precision on GPU
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def measure_latency(model, loader, device):
    use_cuda = device.type == "cuda"
    _ = predict_probs(model, loader, device)  # warmup run so timings exclude init overhead
    latencies = []
    for _ in range(5):
        if use_cuda:
            torch.cuda.synchronize()  # wait for GPU kernels to finish before stopping timer
        t0 = time.perf_counter()
        _ = predict_probs(model, loader, device)
        if use_cuda:
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(latencies))


def train_one_fold(dev_df, fold, params, device):
    set_seed(params["seed"])
    tr_df = dev_df[dev_df["fold"] != fold].reset_index(drop=True)
    va_df = dev_df[dev_df["fold"] == fold].reset_index(drop=True)

    max_len = params["max_len_context"] if params["prep_mode"] == "p2" else params["max_len_single"]
    tokenizer = AutoTokenizer.from_pretrained(params["model_name"])
    model_cfg = AutoConfig.from_pretrained(params["model_name"], num_labels=2)
    for attr in ("hidden_dropout_prob", "attention_probs_dropout_prob", "dropout", "cls_dropout"):
        if hasattr(model_cfg, attr):
            setattr(model_cfg, attr, params["dropout"])
    model = AutoModelForSequenceClassification.from_pretrained(params["model_name"], config=model_cfg).to(device)

    collator = DataCollatorWithPadding(tokenizer)
    tr_ds = SentenceDataset(encode_texts(tokenizer, tr_df, params["prep_mode"], max_len), tr_df["label"].to_numpy())
    va_ds = SentenceDataset(encode_texts(tokenizer, va_df, params["prep_mode"], max_len), va_df["label"].to_numpy())
    tr_loader = DataLoader(tr_ds, batch_size=params["batch_size"], shuffle=True, collate_fn=collator)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False, collate_fn=collator)

    loss_fn = make_loss_fn(params["loss_type"], tr_df["label"].to_numpy(), device, params["focal_gamma"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    total_steps = len(tr_loader) * params["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * params["warmup_ratio"]), total_steps)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)  # scales fp16 loss to avoid gradient underflow

    best_f1 = -1.0
    wait = 0
    best_state = None
    best_probs = None
    best_metrics = None
    epoch_times = []

    for ep in range(params["epochs"]):
        t0 = time.perf_counter()
        model.train()
        for batch in tr_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_cuda):  # fp16 forward pass for speed & 8GB VRAM
                logits = model(**batch).logits
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)  # unscale before clipping gradients to real norm
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        ep_time = time.perf_counter() - t0
        epoch_times.append(ep_time)

        va_probs = predict_probs(model, va_loader, device)
        _, metrics = find_best_threshold(va_df["label"].to_numpy(), va_probs)
        print(
            f"    fold {fold} ep {ep + 1}/{params['epochs']}: F1={metrics['f1_pos']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} thr={metrics['threshold']} ({ep_time:.1f}s)",
            flush=True,
        )
        if metrics["f1_pos"] > best_f1:
            best_f1 = metrics["f1_pos"]
            wait = 0
            best_probs = va_probs
            best_metrics = metrics
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= params["patience"]:
                break

    model.load_state_dict(best_state)
    sample_ds = SentenceDataset(encode_texts(tokenizer, va_df.head(30), params["prep_mode"], max_len), va_df["label"].head(30).to_numpy())
    sample_loader = DataLoader(sample_ds, batch_size=32, shuffle=False, collate_fn=collator)
    lat_ms = measure_latency(model, sample_loader, device)

    del model, optimizer, scaler
    if use_cuda:
        torch.cuda.empty_cache()
    return best_probs, best_metrics, best_state, float(np.mean(epoch_times)), lat_ms


def run_transformer_cv(dev_df, cfg, overrides, folds, run_name, save_dir=None):
    params = {**cfg["training"], "seed": cfg["seed"], **overrides}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oof_idx, oof_probs, fold_metrics, latencies = [], [], [], []
    best_fold_score = -1.0
    best_fold_state = None
    for k in folds:
        probs, metrics, state, ep_sec, lat_ms = train_one_fold(dev_df, k, params, device)
        oof_idx.append(dev_df.index[dev_df["fold"] == k].to_numpy())
        oof_probs.append(probs)
        fold_metrics.append(metrics)
        latencies.append(lat_ms)
        print(
            f"  [{run_name}] fold {k}: F1={metrics['f1_pos']:.4f} P={metrics['precision']:.4f} "
            f"R={metrics['recall']:.4f} thr={metrics['threshold']} ({ep_sec:.1f}s/ep, {lat_ms:.1f}ms/30)",
            flush=True,
        )
        if metrics["f1_pos"] > best_fold_score:
            best_fold_score = metrics["f1_pos"]
            best_fold_state = state

    eval_df = dev_df.loc[np.concatenate(oof_idx)].reset_index(drop=True)
    all_probs = np.concatenate(oof_probs)
    oof_thr, oof_metrics = find_best_threshold(eval_df["label"].to_numpy(), all_probs)

    summary = {f"oof_{k}": v for k, v in oof_metrics.items()}
    summary["latency_ms_30"] = float(np.mean(latencies))
    for key in ("f1_pos", "f1_macro", "precision", "recall", "accuracy", "pr_auc"):
        vals = [m[key] for m in fold_metrics]
        summary[f"cv_mean_{key}"] = float(np.mean(vals))
        summary[f"cv_std_{key}"] = float(np.std(vals))

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**params, "folds": str(folds)})
        mlflow.log_metrics(summary)
        with tempfile.TemporaryDirectory() as tmp:
            save_error_analysis(eval_df, all_probs, oof_thr, tmp)
            mlflow.log_artifacts(tmp)

    if save_dir:
        out = Path("models") / save_dir
        out.mkdir(parents=True, exist_ok=True)
        tok = AutoTokenizer.from_pretrained(params["model_name"])
        m_cfg = AutoConfig.from_pretrained(params["model_name"], num_labels=2)
        mdl = AutoModelForSequenceClassification.from_config(m_cfg)
        mdl.load_state_dict(best_fold_state)
        mdl.save_pretrained(out)
        tok.save_pretrained(out)
        with open(out / "threshold.json", "w", encoding="utf-8") as f:
            json.dump({"threshold": oof_thr, "params": params, "metrics": oof_metrics}, f, indent=2)

    print(
        f"Summary [{run_name}]: OOF F1={oof_metrics['f1_pos']:.4f} P={oof_metrics['precision']:.4f} "
        f"R={oof_metrics['recall']:.4f} thr={oof_thr} | CV F1={summary['cv_mean_f1_pos']:.4f}±{summary['cv_std_f1_pos']:.4f}",
        flush=True,
    )
    return summary


def evaluate_test(cfg, save_dir, run_name):
    df = pd.read_csv(cfg["paths"]["processed_csv"], keep_default_na=False)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    model_dir = Path("models") / save_dir
    with open(model_dir / "threshold.json", encoding="utf-8") as f:
        meta = json.load(f)
    threshold = float(meta["threshold"])
    params = meta["params"]
    prep_mode = params["prep_mode"]
    max_len = params["max_len_context"] if prep_mode == "p2" else params["max_len_single"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    collator = DataCollatorWithPadding(tokenizer)

    y_true = test_df["label"].to_numpy()
    test_ds = SentenceDataset(encode_texts(tokenizer, test_df, prep_mode, max_len), y_true)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collator)
    probs = predict_probs(model, test_loader, device)
    preds = (probs >= threshold).astype(int)

    metrics = {
        "test_threshold": threshold,
        "test_f1_pos": float(f1_score(y_true, preds, zero_division=0)),
        "test_f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "test_precision": float(precision_score(y_true, preds, zero_division=0)),
        "test_recall": float(recall_score(y_true, preds, zero_division=0)),
        "test_accuracy": float(accuracy_score(y_true, preds)),
        "test_roc_auc": float(roc_auc_score(y_true, probs)),
        "test_pr_auc": float(average_precision_score(y_true, probs)),
    }

    sample_ds = SentenceDataset(encode_texts(tokenizer, test_df.head(30), prep_mode, max_len), y_true[:30])
    sample_loader = DataLoader(sample_ds, batch_size=32, shuffle=False, collate_fn=collator)
    if device.type == "cuda":
        metrics["gpu_latency_ms_30"] = measure_latency(model, sample_loader, device)
    model_cpu = model.to("cpu")
    metrics["cpu_latency_ms_30"] = measure_latency(model_cpu, sample_loader, torch.device("cpu"))

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**params, "eval_split": "test", "saved_model": str(model_dir)})
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            save_error_analysis(test_df, probs, threshold, tmp)
            mlflow.log_artifacts(tmp)

    del model, model_cpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"Test [{run_name}]: F1={metrics['test_f1_pos']:.4f} P={metrics['test_precision']:.4f} "
        f"R={metrics['test_recall']:.4f} PR-AUC={metrics['test_pr_auc']:.4f} thr={threshold} | "
        f"GPU={metrics.get('gpu_latency_ms_30', -1):.1f}ms/30 CPU={metrics['cpu_latency_ms_30']:.1f}ms/30",
        flush=True,
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate propaganda classifier.")
    parser.add_argument("--config", default="configs/classifier.yaml")
    parser.add_argument("--mode", choices=["tfidf", "train", "ablation", "grid1", "grid2", "test"], default="tfidf")
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--model", default=None)
    parser.add_argument("--prep", choices=["p0", "p1", "p2"], default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--loss", choices=["ce", "weighted_ce", "sqrt_weighted_ce", "focal"], default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--run-name", default="transformer_run")
    parser.add_argument("--save-dir", default=None)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg["seed"])
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    dev_df = load_data(cfg)

    cli_overrides = {
        k: v
        for k, v in {
            "model_name": args.model,
            "prep_mode": args.prep,
            "lr": args.lr,
            "loss_type": args.loss,
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
        }.items()
        if v is not None
    }

    if args.mode == "tfidf":
        run_tfidf_baseline(dev_df, cfg)
    elif args.mode == "train":
        run_transformer_cv(dev_df, cfg, cli_overrides, args.folds, args.run_name, args.save_dir)
    elif args.mode == "test":
        if not args.save_dir:
            raise ValueError("--save-dir is required when --mode test")
        evaluate_test(cfg, args.save_dir, args.run_name)
    elif args.mode == "ablation":
        ablation_runs = [
            ("bert-base-uncased", "p0"),
            ("bert-base-uncased", "p1"),
            ("bert-base-cased", "p1"),
            ("bert-base-uncased", "p2"),
            ("bert-base-cased", "p2"),
        ]
        for model_name, prep in ablation_runs:
            run_transformer_cv(
                dev_df,
                cfg,
                {**cli_overrides, "model_name": model_name, "prep_mode": prep},
                args.folds,
                f"ablation_{model_name}_{prep}",
            )
    elif args.mode == "grid1":
        gs = cfg["grid_search"]
        for lr, loss in product(gs["lrs"], gs["loss_types"]):
            run_transformer_cv(
                dev_df,
                cfg,
                {**cli_overrides, "lr": lr, "loss_type": loss},
                args.folds,
                f"grid1_lr{lr}_{loss}",
            )
    elif args.mode == "grid2":
        gs = cfg["grid_search"]
        for bs, drop, wd in product(gs["batch_sizes"], gs["dropouts"], gs["weight_decays"]):
            run_transformer_cv(
                dev_df,
                cfg,
                {**cli_overrides, "batch_size": bs, "dropout": drop, "weight_decay": wd},
                args.folds,
                f"grid2_bs{bs}_d{drop}_wd{wd}",
            )
