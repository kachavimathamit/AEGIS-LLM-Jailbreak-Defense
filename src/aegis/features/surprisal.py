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
        """Reduces per-token surprisal to summary statistics (11 features):
        [mean, std, max, frac_above_2std, max_windowed_mean,
         len_norm_mean, len_norm_max, concentration, token_count_norm,
         max_minus_mean_ratio, top10_mean_surprisal]

        Fixes for misclassification:
        - len_norm_mean/max: divide by log(n_tokens) to cancel length bias
        - concentration: ratio of max-spike to mean, weighted by 1/len to
          boost short adversarial prompts with concentrated high-surprisal tokens
        - token_count_norm: normalized token count as a length signal
        - max_minus_mean_ratio: (max - mean) / std — detects single-token spikes
          regardless of overall length
        - top10_mean_surprisal: mean of top-10 highest surprisal tokens — captures
          adversarial suffix signal without dilution from long benign context
        """
        s = self.token_surprisal(text)
        if s.size == 0:
            return np.zeros(11, dtype=np.float32)
        mean, std, mx = float(s.mean()), float(s.std() + 1e-6), float(s.max())
        frac_high = float(np.mean(s > mean + 2 * std))
        if s.size >= self.window:
            windows = np.lib.stride_tricks.sliding_window_view(s, self.window)
            max_windowed_mean = float(windows.mean(axis=1).max())
        else:
            max_windowed_mean = mean

        # Length-normalized variants: divide by log(n_tokens + 1) to cancel
        # the natural growth of mean/max with prompt length
        log_len = np.log(s.size + 1)
        len_norm_mean = float(mean / log_len)
        len_norm_max = float(mx / log_len)

        # Concentration: how "spiky" is the surprisal relative to mean and length?
        # High for short prompts with adversarial suffixes, low for long benign text.
        concentration = float((mx - mean) / (mean + 1e-6) * (1.0 / np.sqrt(s.size + 1)))

        # Normalized token count (log-scaled) — gives the classifier a length signal
        token_count_norm = float(np.log(s.size + 1) / np.log(256.0))

        # Max-to-mean ratio in units of std — detects single outliers regardless of length
        max_minus_mean_ratio = float((mx - mean) / std)

        # Mean of top-10 highest surprisal tokens — captures adversarial suffix
        # signal without dilution from long benign prefix
        top_k = min(10, s.size)
        top10_mean_surprisal = float(np.sort(s)[-top_k:].mean())

        return np.array([
            mean, std, mx, frac_high, max_windowed_mean,
            len_norm_mean, len_norm_max, concentration, token_count_norm,
            max_minus_mean_ratio, top10_mean_surprisal,
        ], dtype=np.float32)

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
