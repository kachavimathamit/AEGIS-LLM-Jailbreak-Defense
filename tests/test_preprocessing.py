from __future__ import annotations

import pandas as pd

from aegis.data.preprocessing import clean_text, held_out_family_split, split_table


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
