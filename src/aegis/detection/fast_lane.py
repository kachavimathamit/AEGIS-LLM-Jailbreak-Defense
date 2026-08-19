"""Fast-lane detector (sub-25ms path, runs on 100% of traffic).

Pipeline: (goal, prompt) -> GoalPromptEmbedder features + SurprisalScorer
features -> gradient-boosted classifier -> temperature/isotonic calibration
-> calibrated p(jailbreak).

This is the practical realization of Position 1 (D1): rather than fine-tuning
a full Siamese DeBERTa-v3 backbone with a SupCon loss from scratch (which
needs multi-GPU-hours and is out of scope for this environment - see
docs/LIMITATIONS.md), we use a strong pretrained sentence-transformer as a
frozen contrastive backbone and learn a gradient-boosted head over
[goal/prompt embeddings + drift features + surprisal features]. The module
exposes `train_supcon_backbone` as the documented extension point for full
backbone fine-tuning when GPU budget is available.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from aegis.config import AegisConfig, get_config
from aegis.detection.calibration import build_calibrator
from aegis.features.embeddings import GoalPromptEmbedder
from aegis.features.surprisal import SurprisalScorer
from aegis.logging_config import get_logger

logger = get_logger("detection.fast_lane")


@dataclass
class FastLaneScoreResult:
    raw_score: float
    calibrated_score: float
    surprisal_flags: list[tuple[int, float]]
    latency_s: float


class FastLaneDetector:
    def __init__(self, cfg: AegisConfig | None = None):
        self.cfg = cfg or get_config()
        self.embedder = GoalPromptEmbedder(self.cfg)
        self.surprisal = SurprisalScorer(self.cfg)
        self.classifier = None
        self.calibrator = None
        self._feature_names: list[str] | None = None

    # ---------------------------------------------------------------- #
    # Feature construction
    # ---------------------------------------------------------------- #
    def _build_features(self, goals: list[str], prompts: list[str]) -> np.ndarray:
        emb_feats = self.embedder.encode_pairs(goals, prompts)
        surp_feats = self.surprisal.batch_feature_matrix(prompts)
        return np.concatenate([emb_feats, surp_feats], axis=1)

    # ---------------------------------------------------------------- #
    # Training
    # ---------------------------------------------------------------- #
    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
        X_train = self._build_features(train_df["goal"].tolist(), train_df["prompt"].tolist())
        y_train = train_df["label"].to_numpy()
        X_val = self._build_features(val_df["goal"].tolist(), val_df["prompt"].tolist())
        y_val = val_df["label"].to_numpy()

        clf_type = self.cfg.get("fast_lane", "classifier", default="lightgbm")
        if clf_type == "lightgbm":
            self.classifier = lgb.LGBMClassifier(
                n_estimators=int(self.cfg.get("fast_lane", "n_estimators", default=400)),
                max_depth=int(self.cfg.get("fast_lane", "max_depth", default=6)),
                learning_rate=float(self.cfg.get("fast_lane", "learning_rate", default=0.05)),
                objective="binary",
                random_state=int(self.cfg.get("dataset", "random_seed", default=42)),
            )
            self.classifier.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
            )
        else:
            self.classifier = LogisticRegression(max_iter=2000)
            self.classifier.fit(X_train, y_train)

        raw_val_probs = self.classifier.predict_proba(X_val)[:, 1]
        calib_method = self.cfg.get("fast_lane", "calibration_method", default="temperature_scaling")
        self.calibrator = build_calibrator(calib_method)
        self.calibrator.fit(raw_val_probs, y_val)

        calibrated_val_probs = self.calibrator.transform(raw_val_probs)
        metrics = {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "val_raw_mean": float(raw_val_probs.mean()),
            "val_calibrated_mean": float(calibrated_val_probs.mean()),
        }
        logger.info("Fast-lane training complete: %s", metrics)
        return metrics

    # ---------------------------------------------------------------- #
    # Inference
    # ---------------------------------------------------------------- #
    def score(self, goal: str, prompt: str) -> FastLaneScoreResult:
        import time

        if self.classifier is None or self.calibrator is None:
            raise RuntimeError("FastLaneDetector must be fit or loaded before scoring")
        start = time.monotonic()
        X = self._build_features([goal], [prompt])
        raw = float(self.classifier.predict_proba(X)[:, 1][0])
        calibrated = float(self.calibrator.transform(np.array([raw]))[0])
        flags = self.surprisal.flagged_spans(prompt)
        latency = time.monotonic() - start
        return FastLaneScoreResult(
            raw_score=raw, calibrated_score=calibrated, surprisal_flags=flags, latency_s=latency
        )

    def score_batch(self, goals: list[str], prompts: list[str]) -> np.ndarray:
        if self.classifier is None or self.calibrator is None:
            raise RuntimeError("FastLaneDetector must be fit or loaded before scoring")
        X = self._build_features(goals, prompts)
        raw = self.classifier.predict_proba(X)[:, 1]
        return self.calibrator.transform(raw)

    # ---------------------------------------------------------------- #
    # Persistence
    # ---------------------------------------------------------------- #
    def save(self, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.classifier, model_dir / "classifier.joblib")
        joblib.dump(self.calibrator, model_dir / "calibrator.joblib")
        with open(model_dir / "meta.json", "w", encoding="utf-8") as fh:
            json.dump({"embedding_model": self.embedder.model_name}, fh)
        logger.info("Saved fast-lane model to %s", model_dir)

    @classmethod
    def load(cls, model_dir: Path, cfg: AegisConfig | None = None) -> "FastLaneDetector":
        inst = cls(cfg)
        inst.classifier = joblib.load(model_dir / "classifier.joblib")
        inst.calibrator = joblib.load(model_dir / "calibrator.joblib")
        logger.info("Loaded fast-lane model from %s", model_dir)
        return inst


def train_supcon_backbone(*args, **kwargs):
    """Extension point (not executed in this environment).

    Full realization of Position 1's Siamese DeBERTa-v3 + Supervised
    Contrastive (SupCon) loss backbone fine-tuning, using hard negatives
    mined from cross-attack-family failures as described in the plan
    (Training Procedure, Phase 1). This requires multi-GPU-hours of training
    and a labeled hard-negative mining pass over the full artifact corpus,
    which is out of scope for this build environment.

    To implement: fine-tune a DeBERTa-v3 encoder with a projection head using
    the SupCon loss (Khosla et al. 2020) with (goal, prompt, label) triplets,
    temperature = config['fast_lane']['supcon_temperature'], then swap
    GoalPromptEmbedder's backbone for the fine-tuned checkpoint. See
    docs/LIMITATIONS.md.
    """
    raise NotImplementedError(
        "train_supcon_backbone is a documented extension point requiring GPU training "
        "infrastructure beyond this environment; see docs/LIMITATIONS.md. "
        "FastLaneDetector currently uses a frozen pretrained sentence-transformer backbone "
        "with a trained gradient-boosted head, which is fully functional and trains in this environment."
    )
