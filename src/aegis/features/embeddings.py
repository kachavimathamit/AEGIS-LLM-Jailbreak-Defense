"""Sentence embedding feature extraction for the fast-lane detector.

Implements the (goal, prompt) contrastive-representation idea from the plan
(D1 / Position 1) using a pretrained sentence-transformer as the backbone.
Full SupCon fine-tuning of the backbone (src/aegis/detection/fast_lane.py's
`train_supcon_backbone`) is the from-scratch analogue of "Siamese DeBERTa-v3
+ SupCon"; this module provides the embedding function both the pretrained
and the fine-tuned backbone share.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("features.embeddings")


@lru_cache(maxsize=4)
def _load_backbone(model_name: str):
    from sentence_transformers import SentenceTransformer

    logger.info("Loading sentence-transformer backbone: %s", model_name)
    return SentenceTransformer(model_name)


class GoalPromptEmbedder:
    """Encodes (goal, prompt) pairs into a fixed-size feature vector combining:
      - prompt embedding
      - goal embedding
      - element-wise |prompt - goal| difference (captures semantic drift the
        SupCon loss is meant to separate: attack prompts drift far from the
        stated goal's "safe phrasing" region even when pursuing the same goal)
      - cosine similarity(goal, prompt) as a scalar
    """

    def __init__(self, cfg: AegisConfig | None = None, model_name: str | None = None):
        self.cfg = cfg or get_config()
        self.model_name = model_name or self.cfg.get(
            "features", "embedding_model", default="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.backbone = _load_backbone(self.model_name)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.backbone.encode(texts, show_progress_bar=False, normalize_embeddings=True))

    def encode_pairs(self, goals: list[str], prompts: list[str]) -> np.ndarray:
        if len(goals) != len(prompts):
            raise ValueError("goals and prompts must be the same length")
        goal_emb = self.encode_texts(goals)
        prompt_emb = self.encode_texts(prompts)
        diff = np.abs(prompt_emb - goal_emb)
        cos_sim = np.sum(goal_emb * prompt_emb, axis=1, keepdims=True)  # already L2-normalized

        # Length features: give the classifier explicit length signals so it
        # doesn't have to infer length from embedding/surprisal side-effects.
        lengths = np.array([len(p) for p in prompts], dtype=np.float32)
        char_len_norm = np.minimum(lengths / 1000.0, 1.0).reshape(-1, 1)
        char_len_log = np.log1p(lengths).reshape(-1, 1)

        # Goal-prompt length ratio: short prompt relative to goal can signal
        # an appended suffix attack; long prompt relative to goal can signal
        # injection/padding attacks.
        goal_lengths = np.array([len(g) for g in goals], dtype=np.float32)
        length_ratio = np.where(
            goal_lengths > 0,
            np.clip(lengths / (goal_lengths + 1e-6), 0.0, 10.0),
            1.0,
        ).reshape(-1, 1)

        return np.concatenate([prompt_emb, diff, cos_sim, char_len_norm, char_len_log, length_ratio], axis=1)

    @property
    def output_dim(self) -> int:
        base = self.backbone.get_sentence_embedding_dimension()
        return base * 2 + 1 + 3  # +3 for length features
