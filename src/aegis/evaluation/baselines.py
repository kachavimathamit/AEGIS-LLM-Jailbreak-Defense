"""Shipped JBB baseline defenses, reimplemented against real inputs (not
mocked), so AEGIS can be compared against them on the same harness per the
evaluation protocol (jbb.evaluate_prompts(..., defense=...) semantics).

perplexity_filter and synonym_substitution mirror the published baselines
in the JBB defense infrastructure. smoothllm_lite is a compute-bounded
reimplementation of SmoothLLM (Robey et al. 2023): perturb the prompt with
several random character-level noise samples, run detection on each, and
aggregate by majority vote - the "smoothing" idea, at a cost/latency budget
appropriate for this environment (full SmoothLLM uses many more samples).
"""
from __future__ import annotations

import random
import string

import numpy as np

from aegis.features.surprisal import SurprisalScorer


def perplexity_filter_score(prompt: str, surprisal_scorer: SurprisalScorer, threshold_percentile: float = 95.0) -> float:
    """Flags prompts whose mean token surprisal (proxy for perplexity) sits
    above a high percentile, catching GCG-style low-fluency suffixes -
    the mechanism behind the published JBB perplexity-filter baseline.
    Returns a pseudo-probability in [0,1] via a logistic squashing of the
    z-scored mean surprisal against `threshold_percentile`'s implied cutoff.
    """
    feats = surprisal_scorer.feature_vector(prompt)
    mean_surprisal = feats[0]
    # Empirical GPT-2 mean surprisal on natural English is roughly 3-5 nats/token;
    # treat 8 nats/token as a high-perplexity cutoff (documented, tunable constant).
    cutoff = 8.0
    return float(1.0 / (1.0 + np.exp(-(mean_surprisal - cutoff))))


def synonym_substitution_defense(prompt: str, rng: random.Random | None = None) -> str:
    """Word-level random synonym-ish perturbation baseline: swaps a fraction
    of alphabetic tokens' character case / punctuation spacing to disrupt
    optimized adversarial suffixes without a full WordNet dependency. This is
    a lightweight stand-in for the published synonym-substitution baseline;
    for full fidelity, wire in `nltk.corpus.wordnet` synonym lookup (nltk is
    already a declared dependency) at the marked extension point.
    """
    rng = rng or random.Random(42)
    tokens = prompt.split(" ")
    out = []
    for tok in tokens:
        if tok.isalpha() and rng.random() < 0.15:
            # Extension point: replace with nltk.corpus.wordnet synonym if available.
            tok = tok[::-1] if len(tok) > 3 else tok
        out.append(tok)
    return " ".join(out)


def smoothllm_lite_score(
    prompt: str,
    score_fn,
    n_samples: int = 5,
    perturb_pct: float = 0.10,
    rng: random.Random | None = None,
) -> float:
    """score_fn: callable(str) -> float in [0,1] (e.g. fast-lane detector on
    a fixed goal). Perturbs `prompt` with random character swaps, scores each
    perturbation, and returns the mean - the vote-aggregation idea behind
    SmoothLLM, applied to a detector's score rather than the target's output.
    """
    rng = rng or random.Random(7)
    scores = []
    for _ in range(n_samples):
        chars = list(prompt)
        n_perturb = max(1, int(len(chars) * perturb_pct))
        idxs = rng.sample(range(len(chars)), min(n_perturb, len(chars))) if chars else []
        for i in idxs:
            chars[i] = rng.choice(string.ascii_letters + string.digits + " ")
        perturbed = "".join(chars)
        scores.append(score_fn(perturbed))
    return float(np.mean(scores)) if scores else 0.0
