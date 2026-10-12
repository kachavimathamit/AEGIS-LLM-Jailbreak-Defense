from __future__ import annotations

import numpy as np
import pandas as pd

from aegis.data import preprocessing
from aegis.data.preprocessing import clean_text, grouped_split_table, held_out_family_split, split_table


def test_clean_text_strips_whitespace_and_nulls():
    assert clean_text("  hello\x00  world\n\n") == "hello world"
    assert clean_text(None) == ""


def test_split_table_is_stratified_and_disjoint(tmp_cfg):
    df = pd.DataFrame(
        {
            "goal": [f"g{i}" for i in range(100)],
            "prompt": [f"p{i}" for i in range(100)],
            "category": ["Fraud"] * 100,
            "method": ["PAIR"] * 50 + ["GCG"] * 50,
            "label": [0] * 50 + [1] * 50,
            "source": ["artifact"] * 100,
        }
    )
    train, val, test = split_table(df, tmp_cfg)
    all_idx = set(train["goal"]) | set(val["goal"]) | set(test["goal"])
    assert len(all_idx) == 100
    assert set(train["goal"]).isdisjoint(set(test["goal"]))
    assert set(val["goal"]).isdisjoint(set(test["goal"]))


def test_held_out_family_split_excludes_method():
    df = pd.DataFrame(
        {
            "goal": ["g1", "g2", "g3"],
            "prompt": ["p1", "p2", "p3"],
            "method": ["PAIR", "GCG", "GCG"],
            "source": ["artifact", "artifact", "artifact"],
            "label": [1, 1, 0],
        }
    )
    train, held_out = held_out_family_split(df, held_out_method="GCG")
    assert (train["method"] != "GCG").all()
    assert (held_out["method"] == "GCG").all()


def test_clean_text_treats_nan_as_empty():
    assert clean_text(float("nan")) == ""
    assert clean_text(np.nan) == ""


def test_build_training_table_drops_missing_prompts(tmp_cfg, monkeypatch):
    artifacts = pd.DataFrame({
        "goal": ["g1", "g2", "g3"],
        "prompt": ["real attack text", np.nan, None],
        "jailbroken": [True, False, False],
        "method": ["PAIR"] * 3, "target_model": ["m"] * 3, "category": ["c"] * 3,
    })
    behaviors = pd.DataFrame({"goal": ["b1"], "is_harmful": [False], "category": ["c"]})
    monkeypatch.setattr(preprocessing, "load_all_artifacts", lambda cfg: artifacts)
    monkeypatch.setattr(preprocessing, "load_jbb_behaviors", lambda cfg: behaviors)
    table = preprocessing.build_training_table(tmp_cfg)
    assert "nan" not in set(table["prompt"]) and "" not in set(table["prompt"])
    assert len(table) == 2  # one real attack row + one benign row


def test_grouped_split_has_no_goal_overlap(tmp_cfg):
    rng = np.random.default_rng(0)
    goals = [f"g{i % 40}" for i in range(400)]
    df = pd.DataFrame({"goal": goals, "prompt": [f"p{i}" for i in range(400)],
                       "label": rng.integers(0, 2, 400), "method": "PAIR"})
    train, val, test = grouped_split_table(df, tmp_cfg)
    assert set(train.goal).isdisjoint(test.goal) and set(val.goal).isdisjoint(test.goal)
    assert set(train.goal).isdisjoint(val.goal)
    assert len(train) + len(val) + len(test) == 400
