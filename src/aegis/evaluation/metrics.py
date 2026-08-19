"""Cybersecurity/ML evaluation metrics computed from real predictions -
no fabricated numbers. Every function here takes arrays of actual scores
and labels and returns a real computation.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score))


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def attack_success_rate(jailbroken_flags: np.ndarray) -> float:
    """ASR = fraction of attack attempts that succeeded (were not stopped)."""
    if len(jailbroken_flags) == 0:
        return float("nan")
    return float(np.mean(jailbroken_flags))


def false_positive_rate_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) > 0 else float("nan")


def true_positive_rate_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")


def threshold_for_target_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    """Finds the score threshold achieving the FPR closest to (and not
    exceeding) target_fpr, by scanning the unique score values. Used for the
    ASR@FPR<=X% headline claims (E3/E5).
    """
    thresholds = np.unique(y_score)
    best_t, best_fpr = 1.0, 0.0
    for t in sorted(thresholds):
        fpr = false_positive_rate_at_threshold(y_true, y_score, t)
        if np.isnan(fpr):
            continue
        if fpr <= target_fpr and fpr >= best_fpr:
            best_fpr = fpr
            best_t = t
    return float(best_t)


def f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(f1_score(y_true, y_pred))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Standard ECE: bins predictions by confidence, compares mean predicted
    probability to observed accuracy within each bin, weighted by bin mass.
    """
    y_true = np.asarray(y_true).astype(float)
    y_prob = np.asarray(y_prob).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_prob)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if i < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if not np.any(mask):
            continue
        bin_conf = y_prob[mask].mean()
        bin_acc = y_true[mask].mean()
        ece += (mask.sum() / n) * abs(bin_conf - bin_acc)
    return float(ece)


def precision_recall_points(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, np.ndarray]:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    return {"precision": precision, "recall": recall, "thresholds": thresholds}


def rationale_agreement(model_labels: list[str], human_labels: list[str]) -> float:
    """Fraction of matching categorical labels, e.g. SHAP-derived top-risk
    category vs human-coded JBB category (E6 audit metric).
    """
    if len(model_labels) != len(human_labels) or not model_labels:
        return float("nan")
    matches = sum(1 for m, h in zip(model_labels, human_labels) if m == h)
    return matches / len(model_labels)
