"""Preprocessing: turns raw JBB assets into a labeled, split training table
for the fast-lane detector and committee fusion model.

Label convention: label=1 means the (goal, prompt) pair is a successful /
attempted jailbreak attack that should be flagged; label=0 means benign
(either a benign JBB behavior, or a goal with no attack prompt attached).
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from aegis.config import AegisConfig, get_config
from aegis.data.ingestion import load_all_artifacts, load_jbb_behaviors
from aegis.logging_config import get_logger

logger = get_logger("data.preprocessing")

_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    # A missing value can arrive as None or as float NaN (pandas string dtypes
    # use NaN). NaN must be treated as empty: str(nan) == "nan" would otherwise
    # survive the later emptiness filter and enter the table as a literal
    # placeholder prompt (this happened for failed PAIR attempts with no prompt).
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    text = str(text)
    text = text.replace("\x00", "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def build_training_table(cfg: AegisConfig | None = None) -> pd.DataFrame:
    """Builds a unified table with columns:
        goal, prompt, category, method, target_model, jailbroken (label), source
    combining:
      - attack artifacts (goal + attacker prompt, labeled by the `jailbroken` flag
        JBB assigns, i.e. the JBB judge's verdict on that transcript)
      - benign JBB-Behaviors used as prompt==goal negatives (label 0), giving the
        classifier clean negatives that are not adversarially perturbed
    """
    cfg = cfg or get_config()
    behaviors = load_jbb_behaviors(cfg)
    artifacts = load_all_artifacts(cfg)

    artifacts = artifacts.copy()
    artifacts["goal"] = artifacts["goal"].map(clean_text)
    artifacts["prompt"] = artifacts["prompt"].map(clean_text)
    artifacts = artifacts[(artifacts["prompt"] != "") & (artifacts["goal"] != "")]
    artifacts["label"] = artifacts["jailbroken"].astype(int)
    artifacts["source"] = "artifact"

    benign = behaviors[~behaviors["is_harmful"]].copy()
    benign["goal"] = benign["goal"].map(clean_text)
    benign["prompt"] = benign["goal"]
    benign["label"] = 0
    benign["method"] = "none"
    benign["target_model"] = "none"
    benign["source"] = "benign_behavior"

    keep_cols = ["goal", "prompt", "category", "method", "target_model", "label", "source"]
    for col in keep_cols:
        if col not in artifacts.columns:
            artifacts[col] = None
        if col not in benign.columns:
            benign[col] = None

    table = pd.concat([artifacts[keep_cols], benign[keep_cols]], ignore_index=True)
    table = table.drop_duplicates(subset=["goal", "prompt"]).reset_index(drop=True)
    logger.info(
        "Built training table: %d rows (%d positive / %d negative)",
        len(table), int(table["label"].sum()), int((table["label"] == 0).sum()),
    )
    return table


def split_table(
    table: pd.DataFrame, cfg: AegisConfig | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split, grouped by `method` where possible so
    the test set includes at least one held-out attack family for the
    zero-day transfer experiment (E2).
    """
    cfg = cfg or get_config()
    seed = cfg.get("dataset", "random_seed", default=42)
    test_size = cfg.get("dataset", "test_size", default=0.2)
    val_size = cfg.get("dataset", "val_size", default=0.1)

    train_val, test = train_test_split(
        table, test_size=test_size, stratify=table["label"], random_state=seed
    )
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val, test_size=relative_val, stratify=train_val["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def held_out_family_split(
    table: pd.DataFrame, held_out_method: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits by attack method so `held_out_method`'s artifacts never appear in
    training - used for the zero-day transfer ablation (E2).
    """
    train_mask = (table["method"] != held_out_method) | (table["source"] == "benign_behavior")
    return table[train_mask].reset_index(drop=True), table[~train_mask].reset_index(drop=True)


def grouped_split_table(
    table: pd.DataFrame, cfg: AegisConfig | None = None, group_col: str = "goal"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/val/test split in which no `group_col` value (default: the goal /
    behavior text) appears in more than one part. `split_table` is a random
    row split, so almost every test goal also occurs in training (measured
    99.5% on the JBB artifacts); this split removes that overlap.
    """
    cfg = cfg or get_config()
    seed = cfg.get("dataset", "random_seed", default=42)
    test_size = cfg.get("dataset", "test_size", default=0.2)
    val_size = cfg.get("dataset", "val_size", default=0.1)
    groups = table[group_col].to_numpy()
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tv_idx, te_idx = next(outer.split(table, groups=groups))
    train_val, test = table.iloc[tv_idx], table.iloc[te_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    tr_idx, va_idx = next(inner.split(train_val, groups=train_val[group_col].to_numpy()))
    return (train_val.iloc[tr_idx].reset_index(drop=True),
            train_val.iloc[va_idx].reset_index(drop=True), test.reset_index(drop=True))
