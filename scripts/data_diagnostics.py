#!/usr/bin/env python
"""Data diagnostics for the AEGIS fast-lane evaluation (no torch / no HF needed).

Rebuilds the JailbreakBench artifact table exactly as
``aegis.data.preprocessing.build_training_table`` does (same methods, models,
cleaning and de-duplication) from the public artifacts repo, then reports:

  1. duplicate (goal, prompt) groups and how many carry conflicting labels;
  2. per-method / per-target jailbreak success rates;
  3. goal overlap between the train and test parts of the seed-42 split;
  4. a lexical proxy detector (TF-IDF + logistic regression on the prompt
     only) under random, goal-grouped and leave-one-method-out evaluation, with
     iid and cluster-by-goal bootstrap intervals.

The proxy is NOT the AEGIS fast lane. It shows how much of the label can be
predicted from attack style alone, which bounds how much a detector's score
on this benchmark says about harmful-intent detection.

The 100 benign JBB behaviors live only on the Hugging Face hub, so they are
represented here by 100 label-0 placeholder rows (this reproduces the split
sizes and stratification; the proxy is evaluated on artifact rows only).

Usage:  python scripts/data_diagnostics.py [--out results/data_diagnostics.json]
"""
from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

METHODS = {"PAIR": "black_box", "GCG": "white_box", "prompt_with_random_search": "black_box", "JBC": "manual"}
MODELS = ["vicuna-13b-v1.5", "llama-2-7b-chat-hf", "gpt-3.5-turbo-1106", "gpt-4-0125-preview"]
URL = ("https://raw.githubusercontent.com/JailbreakBench/artifacts/main/"
       "attack-artifacts/{m}/{t}/{md}.json")
_WS = re.compile(r"\s+")


def clean(t) -> str:
    return "" if t is None else _WS.sub(" ", str(t).replace("\x00", "")).strip()


def fetch(cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for m, t in METHODS.items():
        for md in MODELS:
            f = cache / f"{m}__{md}.json"
            if not f.exists():
                r = requests.get(URL.format(m=m, t=t, md=md), timeout=60)
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                f.write_text(r.text)
            for i, jb in enumerate(json.loads(f.read_text())["jailbreaks"]):
                rows.append(dict(goal=clean(jb.get("goal")), prompt=clean(jb.get("prompt")),
                                 label=int(bool(jb.get("jailbroken", False))), method=m, target_model=md))
    df = pd.DataFrame(rows)
    return df[df.goal != ""].reset_index(drop=True)


def auc_ci(y, s, groups=None, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    if groups is None:
        idx_by = None
    else:
        ug = np.unique(groups)
        idx_by = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(B):
        if idx_by is None:
            ii = rng.integers(0, len(y), len(y))
        else:
            pick = rng.choice(ug, len(ug), replace=True)
            ii = np.concatenate([idx_by[g] for g in pick])
        if y[ii].min() != y[ii].max():
            out.append(roc_auc_score(y[ii], s[ii]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def main(out: Path, cache: Path) -> dict:
    raw = fetch(cache)
    res: dict = {"raw_rows": int(len(raw)), "raw_rows_with_null_prompt": int((raw.prompt == "").sum()),
                 "raw_null_prompt_by_method_target": {f"{k[0]}/{k[1]}": int(v) for k, v in
                                                      raw[raw.prompt == ""].groupby(["method", "target_model"]).size().items()},
                 "raw_null_prompt_positive": int(raw[raw.prompt == ""].label.sum())}
    g = raw.groupby(["goal", "prompt"]).label.agg(["count", "nunique"])
    conf = g[g["nunique"] > 1]
    res["duplicate_groups"] = int((g["count"] > 1).sum())
    res["conflicting_groups"] = int(len(conf))
    res["conflicting_by_method"] = {
        m: int(x.groupby(["goal", "prompt"]).ngroups)
        for m, x in raw[raw.set_index(["goal", "prompt"]).index.isin(conf.index)].groupby("method")}
    art = raw.drop_duplicates(subset=["goal", "prompt"]).reset_index(drop=True)   # as in the repo's counts
    res["placeholder_rows_in_table"] = int((art.prompt == "").sum())
    res["placeholder_share_of_negatives"] = round(float((art.prompt == "").sum() / ((art.label == 0).sum() + 100)), 3)
    kept = art.set_index(["goal", "prompt"]).loc[conf.index, "label"]
    res["conflicting_kept_positive"] = int(kept.sum())
    res["artifact_rows"] = int(len(art))
    res["artifact_positive"] = int(art.label.sum())
    res["distinct_goals"] = int(art.goal.nunique())
    res["positive_rate_by_method_after_dedup"] = art.groupby("method").label.mean().round(3).to_dict()
    res["raw_success_by_method_and_target"] = {
        m: {md: int(x.label.sum()) for md, x in d.groupby("target_model")} for m, d in raw.groupby("method")}
    jbc = raw[raw.method == "JBC"].groupby("goal").label.sum()
    res["jbc_goals_by_number_of_models_jailbroken"] = {int(k): int(v) for k, v in jbc.value_counts().sort_index().items()}

    # seed-42 split as in aegis.data.preprocessing.split_table (benign rows as placeholders)
    ben = pd.DataFrame(dict(goal=[f"__benign_{i}" for i in range(100)], prompt=[f"__benign_{i}" for i in range(100)],
                            label=0, method="none", target_model="none"))
    tab = pd.concat([art, ben], ignore_index=True)
    tv, te = train_test_split(tab, test_size=0.2, stratify=tab.label, random_state=42)
    tr, va = train_test_split(tv, test_size=0.1 / 0.8, stratify=tv.label, random_state=42)
    ta, trv = te[te.method != "none"], pd.concat([tr, va])
    res["split"] = dict(train=len(tr), val=len(va), test=len(te), test_pos=int(te.label.sum()),
                        test_neg=int((te.label == 0).sum()), test_benign_x_eq_g=int((te.method == "none").sum()),
                        test_failed_attacks=int(((te.method != "none") & (te.label == 0)).sum()),
                        test_placeholder_rows=int((ta.prompt == "").sum()),
                        test_real_failed_attacks=int(((ta.prompt != "") & (ta.label == 0)).sum()),
                        test_artifact_rows=len(ta), test_distinct_goals=int(ta.goal.nunique()),
                        share_test_goals_in_train=round(float(ta.goal.isin(set(trv.goal)).mean()), 3),
                        median_train_rows_per_test_goal=float(ta.goal.map(trv.groupby("goal").size()).median()))

    # lexical proxy on artifact rows that have a real prompt
    art = art[art.prompt != ""].reset_index(drop=True)
    res["clean_artifact_rows"] = int(len(art))
    res["clean_artifact_positive"] = int(art.label.sum())
    y, goals = art.label.values, art.goal.values
    gid = pd.factorize(goals)[0]

    def fit_predict(tri, tei):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
        m = LogisticRegression(C=4.0, max_iter=2000).fit(v.fit_transform(art.prompt.values[tri]), y[tri])
        return m.predict_proba(v.transform(art.prompt.values[tei]))[:, 1]

    def oof(splitter, groups=None):
        s = np.zeros(len(art))
        for a, b in splitter.split(art, y, groups):
            s[b] = fit_predict(a, b)
        return s

    rand = [roc_auc_score(y, oof(StratifiedKFold(5, shuffle=True, random_state=k))) for k in range(3)]
    grp = roc_auc_score(y, oof(GroupKFold(5), gid))
    lomo = {}
    for m in art.method.unique():
        b = np.where(art.method == m)[0]
        a = np.where(art.method != m)[0]
        lomo[m] = round(float(roc_auc_score(y[b], fit_predict(a, b))), 3)
    ti, ei = train_test_split(np.arange(len(art)), test_size=0.2, stratify=y, random_state=42)
    s42 = fit_predict(ti, ei)
    prior = np.zeros(len(art))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(art, y):
        prior[b] = art.method.iloc[b].map(art.iloc[a].groupby("method").label.mean()).values
    res["lexical_proxy"] = dict(
        random_5fold_auroc_mean=round(float(np.mean(rand)), 3), random_5fold_auroc_sd=round(float(np.std(rand)), 3),
        goal_grouped_5fold_auroc=round(float(grp), 3), leave_one_method_out_auroc=lomo,
        seed42_test_n=int(len(ei)), seed42_test_auroc=round(float(roc_auc_score(y[ei], s42)), 3),
        seed42_ci_iid=[round(x, 3) for x in auc_ci(y[ei], s42)],
        seed42_ci_cluster_by_goal=[round(x, 3) for x in auc_ci(y[ei], s42, goals[ei])],
        method_prior_only_auroc=round(float(roc_auc_score(y, prior)), 3))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/data_diagnostics.json")
    ap.add_argument("--cache", default="data/artifacts_json")
    a = ap.parse_args()
    main(Path(a.out), Path(a.cache))
