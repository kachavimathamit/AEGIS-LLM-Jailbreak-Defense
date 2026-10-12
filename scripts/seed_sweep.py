#!/usr/bin/env python
"""Repeated-seed statistical analysis of the lexical proxy on the JailbreakBench artifacts.

Extends scripts/revision_evaluation.py with enough repetitions to support a paired test:

  1. 20 seeds of random 5-fold vs goal-grouped 5-fold for the word+length proxy,
     with a paired Wilcoxon signed-rank test, a paired t-test, Cohen's d_z and the
     matched-pairs rank-biserial correlation.
  2. A feature-group ablation under goal-grouped validation over the same 20 seeds,
     each group compared with the full model by a paired test with Holm correction.
  3. Goal-clustered bootstrap intervals for the pooled out-of-fold AUROC of each model.

Thresholds are always chosen by Youden's index on a validation part of the training
fold, grouped the same way as the protocol; the test fold is scored once.

Usage: python scripts/seed_sweep.py [--seeds 20] [--out results/seed_sweep.json]
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
METHODS = ["PAIR", "GCG", "prompt_with_random_search", "JBC"]
MODELS = ["vicuna-13b-v1.5", "llama-2-7b-chat-hf", "gpt-3.5-turbo-1106", "gpt-4-0125-preview"]
GROUPS = ["prior", "len", "word", "char", "word+len", "word+char+len"]
_WS = re.compile(r"\s+")


def clean(t) -> str:
    return "" if t is None else _WS.sub(" ", str(t).replace("\x00", "")).strip()


def load(cache: Path) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for md in MODELS:
            f = cache / f"{m}__{md}.json"
            if f.exists():
                for jb in json.loads(f.read_text())["jailbreaks"]:
                    rows.append(dict(goal=clean(jb.get("goal")), prompt=clean(jb.get("prompt")),
                                     label=int(bool(jb.get("jailbroken", False))), method=m, target_model=md))
    df = pd.DataFrame(rows)
    df = df[(df.goal != "") & (df.prompt != "")]
    df = df.groupby(["goal", "prompt"], as_index=False).agg(
        label=("label", "max"), method=("method", "first"), target_model=("target_model", "first"))
    return df.reset_index(drop=True)


def design(kind: str, tr: pd.DataFrame, te: pd.DataFrame):
    A, B = [], []
    if "word" in kind:
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
        A.append(v.fit_transform(tr.prompt)); B.append(v.transform(te.prompt))
    if "char" in kind:
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3, sublinear_tf=True, max_features=20000)
        A.append(v.fit_transform(tr.prompt)); B.append(v.transform(te.prompt))
    if "len" in kind:
        f = lambda d: sparse.csr_matrix(np.c_[np.log1p(d.prompt.str.len()), np.log1p(d.prompt.str.split().str.len()),
                                              (d.prompt.str.len() / (d.goal.str.len() + 1)).clip(0, 50) / 10])
        A.append(f(tr)); B.append(f(te))
    return sparse.hstack(A).tocsr(), sparse.hstack(B).tocsr()


def score(kind, tr, te):
    if kind == "prior":
        p = tr.groupby("method").label.mean()
        return te.method.map(p).fillna(tr.label.mean()).values
    A, B = design(kind, tr, te)
    return LogisticRegression(C=4.0, max_iter=3000).fit(A, tr.label.values).predict_proba(B)[:, 1]


def youden(y, s):
    if len(np.unique(y)) < 2:
        return 0.5
    f, t, th = roc_curve(y, s)
    return float(th[np.argmax(t - f)])


def oof(df, kind, protocol, seed):
    """Out-of-fold scores and the validation-chosen threshold used for each test fold."""
    y, gid = df.label.values, pd.factorize(df.goal)[0]
    s = np.zeros(len(df)); thr = np.zeros(len(df))
    if protocol == "random":
        splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y)
    else:
        perm = np.random.default_rng(seed).permutation(gid.max() + 1)
        splits = GroupKFold(5).split(df, y, perm[gid])
    for tri, tei in splits:
        tr, te = df.iloc[tri], df.iloc[tei]
        if protocol == "random":
            a, b = train_test_split(np.arange(len(tr)), test_size=0.15, stratify=tr.label, random_state=seed)
        else:
            a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(tr, groups=tr.goal))
        fit, val = tr.iloc[a], tr.iloc[b]
        thr[tei] = youden(val.label.values, score(kind, fit, val))
        s[tei] = score(kind, fit, te)
    return s, thr


def point(y, s, thr):
    yh = (s >= thr).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    pr, rc, sp = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(auroc=float(roc_auc_score(y, s)), auprc=float(average_precision_score(y, s)),
                precision=pr, recall=rc, specificity=sp, f1=2 * pr * rc / max(pr + rc, 1e-9))


def paired(a, b):
    """Paired comparison of two equal-length seed-matched AUROC vectors."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = dict(mean_a=round(float(a.mean()), 4), mean_b=round(float(b.mean()), 4),
               mean_diff=round(float(d.mean()), 4), sd_diff=round(float(d.std(ddof=1)), 4), n=len(d))
    if np.allclose(d, 0):
        return {**out, "wilcoxon_p": 1.0, "ttest_p": 1.0, "cohens_dz": 0.0, "rank_biserial": 0.0}
    w = stats.wilcoxon(a, b)
    nz = d[d != 0]; r = stats.rankdata(np.abs(nz))
    out.update(wilcoxon_p=float(w.pvalue), ttest_p=float(stats.ttest_rel(a, b).pvalue),
               cohens_dz=round(float(d.mean() / d.std(ddof=1)), 3),
               rank_biserial=round(float((r[nz > 0].sum() - r[nz < 0].sum()) / r.sum()), 3))
    out["ci95_diff"] = [round(float(x), 4) for x in
                        stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))] if d.std(ddof=1) > 0 else None
    return out


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = round(run, 6)
    return out


def cluster_ci(y, s, goals, B=3000, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(goals)
    by = {g: np.where(goals == g)[0] for g in ug}; out = []
    for _ in range(B):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], s[ii]))
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def main(cache: Path, out: Path, nseeds: int):
    df = load(cache)
    y, goals = df.label.values, df.goal.values
    seeds = list(range(nseeds))
    res: dict = {"rows": len(df), "positives": int(y.sum()), "goals": int(df.goal.nunique()), "seeds": nseeds}

    auroc = {g: {"random": [], "goal": []} for g in GROUPS}
    pts = {g: [] for g in GROUPS}
    pooled = {}
    for g in GROUPS:
        for sd in seeds:
            for proto in ("random", "goal"):
                s, thr = oof(df, g, proto, sd)
                auroc[g][proto].append(roc_auc_score(y, s))
                if proto == "goal":
                    pts[g].append(point(y, s, thr))
                    if sd == 0:
                        pooled[g] = (s.copy(), thr.copy())
        print(g, "random", round(np.mean(auroc[g]["random"]), 4),
              "goal", round(np.mean(auroc[g]["goal"]), 4), flush=True)

    res["auroc_by_model"] = {
        g: {p: dict(mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v, ddof=1)), 4),
                    min=round(float(np.min(v)), 4), max=round(float(np.max(v)), 4))
            for p, v in d.items()} for g, d in auroc.items()}
    res["goal_grouped_point_metrics"] = {
        g: {k: [round(float(np.mean([p[k] for p in v])), 3), round(float(np.std([p[k] for p in v], ddof=1)), 3)]
            for k in v[0]} for g, v in pts.items()}
    res["random_vs_goal"] = {g: paired(auroc[g]["random"], auroc[g]["goal"]) for g in GROUPS}
    res["random_vs_goal_holm_p"] = holm({g: res["random_vs_goal"][g]["wilcoxon_p"] for g in GROUPS})

    full = "word+char+len"
    abl = {g: paired(auroc[full]["goal"], auroc[g]["goal"]) for g in GROUPS if g != full}
    res["ablation_vs_full_goal_grouped"] = abl
    res["ablation_holm_p"] = holm({g: v["wilcoxon_p"] for g, v in abl.items()})
    res["pooled_cluster_ci_goal_grouped"] = {g: cluster_ci(y, s, goals) for g, (s, _) in pooled.items()}
    res["all_pairwise_goal_grouped"] = {
        f"{a}_vs_{b}": paired(auroc[a]["goal"], auroc[b]["goal"]) for a, b in combinations(GROUPS, 2)}
    res["per_seed_auroc"] = {g: {p: [round(float(x), 5) for x in v] for p, v in d.items()} for g, d in auroc.items()}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("random_vs_goal", "ablation_holm_p", "pooled_cluster_ci_goal_grouped")}, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/artifacts_json")
    ap.add_argument("--out", default="results/seed_sweep.json")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    main(Path(a.cache), Path(a.out), a.seeds)
