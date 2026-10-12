#!/usr/bin/env python
"""Leakage-aware evaluation of the AEGIS fast lane.

Runs the same detector under (a) the repository's random row split, (b) a split
grouped by goal, and (c) leave-one-attack-family-out, each optionally with the
goal-derived features neutralised (--goal-free sets goal := prompt for every
row, which makes the embedding difference, cosine and length ratio constants).
For every run it

  * picks the decision threshold on the VALIDATION part (Youden's J), never on
    the test part;
  * reports AUROC, AUPRC, ECE and the point metrics on the test part, on all
    test rows and on artifact rows only (benign x=g rows excluded);
  * gives 95% bootstrap intervals for AUROC, both iid and clustered by goal;
  * compares with a logistic regression on the embedding block alone;
  * writes per-example scores and split membership, so ROC / PR curves can be
    drawn from data and any interval recomputed.

Usage (needs the trained-model environment: torch, sentence-transformers):
    python scripts/grouped_evaluation.py --split all --out results/grouped_eval
    python scripts/grouped_evaluation.py --split grouped --goal-free
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis.evaluation.metrics import auprc, auroc, expected_calibration_error  # noqa: E402


def youden_threshold(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[int(np.argmax(tpr - fpr))])


def point_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    p = (s >= thr).astype(int)
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(threshold=thr, tp=tp, tn=tn, fp=fp, fn=fn, accuracy=(tp + tn) / len(y),
                precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                specificity=tn / (tn + fp) if tn + fp else 0.0)


def bootstrap_auroc(y, s, groups=None, n_boot=2000, seed=0) -> list[float]:
    """95% interval; resamples goals as clusters when `groups` is given."""
    rng = np.random.default_rng(seed)
    idx_by = None
    if groups is not None:
        ug = np.unique(groups)
        idx_by = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n_boot):
        if idx_by is None:
            ii = rng.integers(0, len(y), len(y))
        else:
            ii = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], s[ii]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def evaluate_scores(y, s, groups, thr) -> dict:
    return dict(n=int(len(y)), n_pos=int(y.sum()), auroc=float(auroc(y, s)), auprc=float(auprc(y, s)),
                ece=float(expected_calibration_error(y, s)),
                auroc_ci_iid=bootstrap_auroc(y, s), auroc_ci_cluster_by_goal=bootstrap_auroc(y, s, groups),
                point=point_metrics(y, s, thr))


def run_experiment(train, val, test, make_detector, goal_free: bool, name: str) -> tuple[dict, pd.DataFrame]:
    if goal_free:
        train, val, test = (d.assign(goal=d["prompt"]) for d in (train, val, test))
    det = make_detector()
    det.fit(train, val)
    s_val = det.score_batch(val["goal"].tolist(), val["prompt"].tolist())
    thr = youden_threshold(val["label"].to_numpy(), s_val)
    s_test = det.score_batch(test["goal"].tolist(), test["prompt"].tolist())
    y = test["label"].to_numpy()
    goals = test["goal"].to_numpy() if not goal_free else test["prompt"].to_numpy()
    art = (test["source"] != "benign_behavior").to_numpy()
    res = dict(name=name, goal_free=goal_free, threshold_selected_on="validation",
               all_rows=evaluate_scores(y, s_test, goals, thr))
    if art.sum() and len(np.unique(y[art])) == 2:
        res["artifact_rows_only"] = evaluate_scores(y[art], s_test[art], goals[art], thr)
    # embedding-only linear baseline on the same rows
    X_tr = det._build_features(train["goal"].tolist(), train["prompt"].tolist())
    X_te = det._build_features(test["goal"].tolist(), test["prompt"].tolist())
    emb_dim = det.embedder.output_dim
    lr = LogisticRegression(max_iter=2000).fit(X_tr[:, :emb_dim], train["label"])
    res["logreg_embedding_only_auroc"] = float(roc_auc_score(y, lr.predict_proba(X_te[:, :emb_dim])[:, 1]))
    scores = test.assign(score=s_test, run=name)[["run", "goal", "prompt", "label", "method", "source", "score"]]
    return res, scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "grouped", "lomo", "all"], default="all")
    ap.add_argument("--goal-free", action="store_true")
    ap.add_argument("--out", default="results/grouped_eval")
    a = ap.parse_args()

    from aegis.config import get_config
    from aegis.data.preprocessing import build_training_table, grouped_split_table, held_out_family_split, split_table
    from aegis.detection.fast_lane import FastLaneDetector

    cfg = get_config()
    table = build_training_table(cfg)
    make = lambda: FastLaneDetector(cfg)  # noqa: E731
    runs = []
    if a.split in ("random", "all"):
        runs.append(("random", *split_table(table, cfg)))
    if a.split in ("grouped", "all"):
        runs.append(("grouped_by_goal", *grouped_split_table(table, cfg)))
    if a.split in ("lomo", "all"):
        for m in sorted(set(table["method"]) - {"none"}):
            tr_all, te = held_out_family_split(table, m)
            tr, va = train_test_split(tr_all, test_size=0.12, stratify=tr_all["label"], random_state=42)
            runs.append((f"leave_out_{m}", tr.reset_index(drop=True), va.reset_index(drop=True), te))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, all_scores = [], []
    for name, tr, va, te in runs:
        tag = name + ("__goalfree" if a.goal_free else "")
        res, scores = run_experiment(tr, va, te, make, a.goal_free, tag)
        summary.append(res)
        all_scores.append(scores)
        print(tag, "AUROC(all)=%.3f" % res["all_rows"]["auroc"],
              "AUROC(artifact only)=%.3f" % res.get("artifact_rows_only", {}).get("auroc", float("nan")))
    (out / f"summary{'_goalfree' if a.goal_free else ''}.json").write_text(json.dumps(summary, indent=2))
    pd.concat(all_scores).to_csv(out / f"scores{'_goalfree' if a.goal_free else ''}.csv", index=False)


if __name__ == "__main__":
    main()
