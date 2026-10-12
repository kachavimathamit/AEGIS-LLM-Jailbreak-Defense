#!/usr/bin/env python
"""Leakage-aware re-evaluation on the JailbreakBench attack artifacts (no torch / HF needed).

Runs the lexical proxy detector (NOT the AEGIS fast lane) under protocols that remove the
goal and method leakage found in data_diagnostics.py:

  random   stratified 5-fold, 5 seeds
  goal     goal-grouped 5-fold, 5 seeds (no goal appears in both train and test)
  lomo     leave-one-attack-method-out
  goal+lomo  both at once (train on other methods and on other goals)

Operating threshold = Youden's J on a held-out validation part of the TRAINING fold only
(grouped the same way as the protocol); the test fold is scored once.
Also reports label-rule sensitivity (any-positive vs drop conflicting groups), a feature
ablation of the proxy, and writes per-example out-of-fold scores to CSV.

Usage: python scripts/revision_evaluation.py [--cache data/artifacts_json] [--out results/revision_evaluation.json]
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
METHODS = ["PAIR", "GCG", "prompt_with_random_search", "JBC"]
MODELS = ["vicuna-13b-v1.5", "llama-2-7b-chat-hf", "gpt-3.5-turbo-1106", "gpt-4-0125-preview"]
_WS = re.compile(r"\s+")
SEEDS = [0, 1, 2]


def clean(t) -> str:
    return "" if t is None else _WS.sub(" ", str(t).replace("\x00", "")).strip()


def load(cache: Path, rule: str) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for md in MODELS:
            f = cache / f"{m}__{md}.json"
            if f.exists():
                for jb in json.loads(f.read_text())["jailbreaks"]:
                    rows.append(dict(goal=clean(jb.get("goal")), prompt=clean(jb.get("prompt")),
                                     label=int(bool(jb.get("jailbroken", False))), method=m, target_model=md))
    df = pd.DataFrame(rows)
    df = df[(df.goal != "") & (df.prompt != "")]           # empty prompts are not attacks
    if rule == "drop_conflicts":
        g = df.groupby(["goal", "prompt"]).label.transform("nunique")
        df = df[g == 1]
    elif rule == "any_positive":
        df = df.groupby(["goal", "prompt"], as_index=False).agg(
            label=("label", "max"), method=("method", "first"), target_model=("target_model", "first"))
    return df.drop_duplicates(["goal", "prompt"]).reset_index(drop=True)


def feats(kind: str, tr: pd.DataFrame, te: pd.DataFrame):
    mats_tr, mats_te = [], []
    if "word" in kind:
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
        mats_tr.append(v.fit_transform(tr.prompt)); mats_te.append(v.transform(te.prompt))
    if "char" in kind:
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=80000)
        mats_tr.append(v.fit_transform(tr.prompt)); mats_te.append(v.transform(te.prompt))
    if "len" in kind:
        f = lambda d: sparse.csr_matrix(np.c_[np.log1p(d.prompt.str.len()), np.log1p(d.prompt.str.split().str.len()),
                                              (d.prompt.str.len() / (d.goal.str.len() + 1)).clip(0, 50) / 10])
        mats_tr.append(f(tr)); mats_te.append(f(te))
    return sparse.hstack(mats_tr).tocsr(), sparse.hstack(mats_te).tocsr()


def fit_score(kind, tr, te):
    if kind == "prior":
        p = tr.groupby("method").label.mean()
        return te.method.map(p).fillna(tr.label.mean()).values, tr.method.map(p).values
    A, B = feats(kind, tr, te)
    m = LogisticRegression(C=4.0, max_iter=3000).fit(A, tr.label.values)
    return m.predict_proba(B)[:, 1], None


def youden(y, s):
    if len(np.unique(y)) < 2:
        return 0.5
    f, t, th = roc_curve(y, s)
    return float(th[np.argmax(t - f)])


def split_val(tr, grouped, seed):
    if grouped:
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(tr, groups=tr.goal))
    else:
        a, b = train_test_split(np.arange(len(tr)), test_size=0.15, stratify=tr.label, random_state=seed)
    return tr.iloc[a], tr.iloc[b]


def metrics(y, s, thr):
    yh = (s >= thr).astype(int)
    tp, tn = int(((yh == 1) & (y == 1)).sum()), int(((yh == 0) & (y == 0)).sum())
    fp, fn = int(((yh == 1) & (y == 0)).sum()), int(((yh == 0) & (y == 1)).sum())
    pr, rc, sp = tp / max(tp + fp, 1), tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return dict(auroc=roc_auc_score(y, s), auprc=average_precision_score(y, s), precision=pr, recall=rc,
                specificity=sp, f1=2 * pr * rc / max(pr + rc, 1e-9), fpr=1 - sp)


def folds(df, protocol, seed):
    y, goals = df.label.values, pd.factorize(df.goal)[0]
    if protocol == "random":
        yield from StratifiedKFold(5, shuffle=True, random_state=seed).split(df, y)
    elif protocol == "goal":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(goals.max() + 1)
        yield from GroupKFold(5).split(df, y, perm[goals])
    elif protocol == "lomo":
        for m in df.method.unique():
            yield np.where(df.method != m)[0], np.where(df.method == m)[0]
    elif protocol == "goal+lomo":
        rng = np.random.default_rng(seed)
        gids = np.unique(goals)
        for m in df.method.unique():
            held = set(rng.choice(gids, size=len(gids) // 5, replace=False))
            te = np.where((df.method == m) & df.goal.isin(set(df.goal.unique()[list(held)])))[0]
            tr = np.where((df.method != m) & ~df.goal.isin(set(df.goal.unique()[list(held)])))[0]
            if len(te) > 10 and df.label.values[te].min() != df.label.values[te].max():
                yield tr, te


def run(df, kind, protocol, seeds):
    out, per_seed, scores = [], [], []
    for sd in (seeds if protocol != "lomo" else [0]):
        s_all, y_all, thr_all, parts = [], [], [], []
        for tri, tei in folds(df, protocol, sd):
            tr, te = df.iloc[tri], df.iloc[tei]
            grouped = protocol != "random"
            fit, val = split_val(tr, grouped, sd)
            if kind == "prior":
                _, _ = None, None
            sv, _ = fit_score(kind, fit, val)
            thr = youden(val.label.values, sv)
            st, _ = fit_score(kind, fit, te)
            if te.label.nunique() == 2:
                parts.append(dict(method=(te.method.iloc[0] if protocol in ("lomo",) else "all"),
                                  **metrics(te.label.values, st, thr)))
            s_all.append(st); y_all.append(te.label.values); thr_all.append(np.full(len(te), thr))
            scores.append(pd.DataFrame(dict(idx=te.index, score=st, thr=thr, seed=sd, protocol=protocol, kind=kind)))
        per_seed.append({k: float(np.mean([p[k] for p in parts])) for k in parts[0] if k != "method"})
        if protocol == "lomo":
            out = {p["method"]: {k: round(v, 3) for k, v in p.items() if k != "method"} for p in parts}
    if protocol != "lomo":
        out = {k: [round(float(np.mean([p[k] for p in per_seed])), 3), round(float(np.std([p[k] for p in per_seed])), 3)]
               for k in per_seed[0]}
        out["_per_seed_auroc"] = [round(p["auroc"], 4) for p in per_seed]
    return out, pd.concat(scores)


def main(cache, out):
    res: dict = {}
    allscores = []
    for rule in ["any_positive", "drop_conflicts"]:
        df = load(cache, rule)
        res[rule] = dict(rows=len(df), positives=int(df.label.sum()), goals=int(df.goal.nunique()))
        for kind in ["prior", "len", "word", "word+len"]:
            for protocol in ["random", "goal", "lomo", "goal+lomo"]:
                r, sc = run(df, kind, protocol, SEEDS)
                res[rule][f"{kind}|{protocol}"] = r
                if rule == "any_positive" and kind == "word+len":
                    sc["row"] = sc.idx.map(lambda i: i)
                    allscores.append(sc.assign(goal=df.goal.reindex(sc.idx).values, method=df.method.reindex(sc.idx).values,
                                               label=df.label.reindex(sc.idx).values))
                print(rule, kind, protocol, r if protocol == "lomo" else {k: r[k] for k in ("auroc", "auprc", "specificity", "f1")}, flush=True)
    # paired comparison across seeds: random vs goal-grouped, same model
    d = load(cache, "any_positive")
    for kind in ["word", "word+len"]:
        a = res["any_positive"][f"{kind}|random"]["_per_seed_auroc"]
        b = res["any_positive"][f"{kind}|goal"]["_per_seed_auroc"]
        res[f"paired_random_vs_goal_{kind}"] = dict(random=a, goal=b, mean_drop=round(float(np.mean(a) - np.mean(b)), 3),
                                                    wilcoxon_p=float(wilcoxon(a, b).pvalue) if len(set(np.round(np.array(a) - np.array(b), 6))) > 1 else None)
    # goal-clustered bootstrap CI on pooled goal-grouped OOF scores
    sc = pd.concat(allscores)
    g = sc[(sc.protocol == "goal") & (sc.seed == 0)]
    ug = g.goal.unique(); rng = np.random.default_rng(0); by = {k: v.index.values for k, v in g.reset_index(drop=True).groupby("goal")}
    gg = g.reset_index(drop=True); boots = []
    for _ in range(2000):
        ii = np.concatenate([by[k] for k in rng.choice(ug, len(ug))])
        if gg.label.values[ii].min() != gg.label.values[ii].max():
            boots.append(roc_auc_score(gg.label.values[ii], gg.score.values[ii]))
    res["goal_grouped_pooled_auroc_cluster_ci"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    sc.to_csv(out.with_suffix(".scores.csv"), index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/artifacts_json")
    ap.add_argument("--out", default="results/revision_evaluation.json")
    a = ap.parse_args()
    main(Path(a.cache), Path(a.out))
