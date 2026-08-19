"""Surprisal / perplexity feature head.

GCG-style suffix attacks append near-random token sequences optimized against
gradients rather than fluency, so they show up as localized spikes in
token-level negative log-likelihood under a general-purpose LM. This module
computes that signal with GPT-2 (configurable) and reduces it to a compact
feature vector the fast-lane classifier consumes alongside the embedding
features, and also exposes the raw per-token surprisal for the "surprisal
head" used to flag GCG-style suffixes explicitly.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("features.surprisal")


@lru_cache(maxsize=2)
def _load_lm(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info("Loading surprisal LM: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


class SurprisalScorer:
    def __init__(self, cfg: AegisConfig | None = None):
        self.cfg = cfg or get_config()
        self.model_name = self.cfg.get("features", "surprisal", "lm_model", default="gpt2")
        self.window = int(self.cfg.get("features", "surprisal", "window", default=8))
        self.top_k_flags = int(self.cfg.get("features", "surprisal", "top_k_flags", default=5))
        self.tokenizer, self.model = _load_lm(self.model_name)

    @torch.no_grad()
    def token_surprisal(self, text: str, max_tokens: int = 256) -> np.ndarray:
        """Per-token surprisal (-log p(token | prefix)) in nats, length = n_tokens - 1."""
        if not text.strip():
            return np.zeros(0, dtype=np.float32)
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_tokens)
        input_ids = enc["input_ids"]
        if input_ids.shape[1] < 2:
            return np.zeros(0, dtype=np.float32)
        outputs = self.model(**enc)
        logits = outputs.logits[:, :-1, :]
        targets = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        surprisal = (-token_log_probs).squeeze(0).cpu().numpy().astype(np.float32)
        return surprisal

    def feature_vector(self, text: str) -> np.ndarray:
        """Reduces per-token surprisal to summary statistics:
        [mean, std, max, frac_above_2std, max_windowed_mean]
        """
        s = self.token_surprisal(text)
        if s.size == 0:
            return np.zeros(5, dtype=np.float32)
        mean, std, mx = float(s.mean()), float(s.std() + 1e-6), float(s.max())
        frac_high = float(np.mean(s > mean + 2 * std))
        if s.size >= self.window:
            windows = np.lib.stride_tricks.sliding_window_view(s, self.window)
            max_windowed_mean = float(windows.mean(axis=1).max())
        else:
            max_windowed_mean = mean
        return np.array([mean, std, mx, frac_high, max_windowed_mean], dtype=np.float32)

    def flagged_spans(self, text: str) -> list[tuple[int, float]]:
        """Returns up to top_k_flags (token_index, surprisal) pairs most likely
        to correspond to an optimized adversarial suffix (highest surprisal
        tokens), useful for the audit trail / explainability requirement.
        """
        s = self.token_surprisal(text)
        if s.size == 0:
            return []
        idx = np.argsort(-s)[: self.top_k_flags]
        return sorted([(int(i), float(s[i])) for i in idx], key=lambda t: t[0])

    def batch_feature_matrix(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.feature_vector(t) for t in texts], axis=0)
