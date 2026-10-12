"""Logic of scripts/grouped_evaluation.py, run with a cheap fake detector (no models)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("grouped_evaluation", Path(__file__).resolve().parents[1] / "scripts" / "grouped_evaluation.py")
ge = importlib.util.module_from_spec(_spec)
sys.modules["grouped_evaluation"] = ge
_spec.loader.exec_module(ge)


class _Emb:
    output_dim = 4


class _FakeDetector:
    """Score = squashed mean of hashed character features; needs fit/score_batch/_build_features/embedder."""
    embedder = _Emb()

    def _build_features(self, goals, prompts):
        return np.array([[len(p) % 7, len(p) % 5, len(g) % 3, len(p) % 2] for g, p in zip(goals, prompts)], dtype=float)

    def fit(self, tr, va):
        self.w = np.array([1.0, -0.5, 0.2, 0.1])
        return {}

    def score_batch(self, goals, prompts):
        z = self._build_features(goals, prompts) @ self.w
        return 1 / (1 + np.exp(-(z - z.mean())))


def _table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"goal": [f"g{i % 30}" for i in range(n)], "prompt": ["p" * int(rng.integers(3, 60)) for _ in range(n)],
                         "label": rng.integers(0, 2, n), "method": "PAIR", "source": "artifact"})


def test_threshold_is_chosen_on_validation_only():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.4, 0.6, 0.9])
    assert 0.4 < ge.youden_threshold(y, s) <= 0.6


def test_point_metrics_consistent():
    m = ge.point_metrics(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1) and m["accuracy"] == 0.5


def test_cluster_bootstrap_not_narrower_when_errors_cluster():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(40), 10)
    y = np.tile([0, 1], 200)
    shift = np.repeat(rng.normal(0, 1.0, 40), 10)          # goal-level shared noise
    s = y * 0.8 + shift + rng.normal(0, 0.3, 400)
    iid, cl = ge.bootstrap_auroc(y, s, n_boot=400), ge.bootstrap_auroc(y, s, groups, n_boot=400)
    assert (cl[1] - cl[0]) >= (iid[1] - iid[0]) * 0.9


def test_run_experiment_returns_scores_and_goal_free_neutralises_goal():
    t = _table()
    res, scores = ge.run_experiment(t.iloc[:180], t.iloc[180:210], t.iloc[210:], _FakeDetector, goal_free=True, name="x")
    assert set(scores.columns) >= {"run", "goal", "label", "score"} and len(scores) == 90
    assert (scores["goal"] == scores["prompt"]).all()          # goal replaced by prompt
    assert 0.0 <= res["all_rows"]["auroc"] <= 1.0 and "logreg_embedding_only_auroc" in res
    assert res["threshold_selected_on"] == "validation"
