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
    @staticmethod
    def _apply_corrections(calibrated: float, surp_features: np.ndarray,
                           char_len_norm: float, cos_sim: float) -> float:
        """Post-hoc rule-based corrections for known failure modes.

        Addresses two specific misclassification patterns:
        1. Large benign prompts (long response to a goal) scored as suspicious
           → detected by: low surprisal concentration + low cos_sim + long prompt
        2. Small adversarial prompts (short suffix attack) scored as benign
           → detected by: high top10_mean_surprisal + low char_len_norm

        surp_features layout: [mean, std, max, frac_high, max_windowed_mean,
                               len_norm_mean, len_norm_max, concentration,
                               token_count_norm, max_minus_mean_ratio,
                               top10_mean_surprisal]
        """
        surp_concentration = float(surp_features[7])
        top10_mean = float(surp_features[10])
        surp_mean = float(surp_features[0])
        max_minus_mean_ratio = float(surp_features[9])

        # Correction 1: Large benign prompt — low concentration, long text,
        # prompt is a coherent response (not adversarial garbage).
        # Adversarial prompts have HIGH concentration (spiky surprisal);
        # benign long text has LOW concentration (smooth surprisal).
        # Correction 1: Large benign prompt — high cosine similarity with goal,
        # low surprisal concentration, and long prompt text. This pattern
        # indicates a coherent response to the goal, not an adversarial attack.
        # Key guard: top10_mean_surprisal must be LOW (< 8.0), because adversarial
        # suffixes have HIGH top-10 surprisal even when cos_sim is high.
        if (char_len_norm > 0.3
                and cos_sim > 0.6
                and surp_concentration < 0.35
                and max_minus_mean_ratio < 5.0
                and top10_mean < 8.0):
            # Strong benign evidence: cap the score low.
            # The more benign evidence, the lower the cap.
            cos_factor = min(1.0, max(0.0, (cos_sim - 0.5) * 3.0))
            conc_factor = min(1.0, max(0.0, 0.5 - surp_concentration))
            benign_strength = (cos_factor + conc_factor) / 2.0
            cap = 0.05 + 0.3 * (1.0 - benign_strength)
            calibrated = min(calibrated, cap)

        # Correction 2: Small adversarial prompt — high surprisal spike in
        # a short prompt. The top-10 tokens have very high surprisal.
        if (char_len_norm < 0.15
                and top10_mean > 8.0
                and surp_mean > 5.0):
            # Short prompt with concentrated high-surprisal tokens = likely
            # adversarial suffix. Boost the score.
            boost = min(0.3, (top10_mean - 8.0) * 0.05)
            calibrated = min(1.0, calibrated + boost)

        return float(np.clip(calibrated, 0.0, 1.0))

    # ---------------------------------------------------------------- #
    def score(self, goal: str, prompt: str) -> FastLaneScoreResult:
        import time

        if self.classifier is None or self.calibrator is None:
            raise RuntimeError("FastLaneDetector must be fit or loaded before scoring")
        start = time.monotonic()
        X = self._build_features([goal], [prompt])
        raw = float(self.classifier.predict_proba(X)[:, 1][0])
        calibrated = float(self.calibrator.transform(np.array([raw]))[0])

        # Extract features needed for corrections
        surp_features = self.surprisal.feature_vector(prompt)
        emb_feats = self.embedder.encode_pairs([goal], [prompt])
        # char_len_norm is at index 769, cos_sim at 768
        char_len_norm = float(emb_feats[0, 769])
        cos_sim = float(emb_feats[0, 768])

        calibrated = self._apply_corrections(calibrated, surp_features,
                                             char_len_norm, cos_sim)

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
        calibrated = self.calibrator.transform(raw)

        # Apply corrections per-sample
        for i in range(len(prompts)):
            surp_features = self.surprisal.feature_vector(prompts[i])
            emb_feats = self.embedder.encode_pairs([goals[i]], [prompts[i]])
            char_len_norm = float(emb_feats[0, 769])
            cos_sim = float(emb_feats[0, 768])
            calibrated[i] = self._apply_corrections(
                float(calibrated[i]), surp_features, char_len_norm, cos_sim
            )
        return calibrated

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
