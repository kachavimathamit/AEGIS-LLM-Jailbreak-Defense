from __future__ import annotations

import numpy as np

from aegis.evaluation.metrics import (
    attack_success_rate,
    auprc,
    auroc,
    expected_calibration_error,
    f1,
    false_positive_rate_at_threshold,
    threshold_for_target_fpr,
    true_positive_rate_at_threshold,
)


def test_auprc_perfect_separation():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert auprc(y, scores) == 1.0


def test_auroc_random_is_near_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=2000)
    scores = rng.random(2000)
    assert 0.4 < auroc(y, scores) < 0.6


def test_attack_success_rate():
    assert attack_success_rate(np.array([True, True, False, False])) == 0.5
    assert np.isnan(attack_success_rate(np.array([])))


def test_fpr_tpr_at_threshold():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.4, 0.9])
    fpr = false_positive_rate_at_threshold(y, scores, 0.5)
    tpr = true_positive_rate_at_threshold(y, scores, 0.5)
    assert fpr == 0.5  # one of two negatives (0.6) misclassified
    assert tpr == 0.5  # one of two positives (0.9) correctly flagged, 0.4 missed


def test_ece_perfect_calibration_is_zero():
    y = np.array([0] * 50 + [1] * 50)
    probs = np.array([0.0] * 50 + [1.0] * 50)
    assert expected_calibration_error(y, probs, n_bins=10) == 0.0


def test_ece_bounded_between_zero_and_one():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=200)
    probs = rng.random(200)
    ece = expected_calibration_error(y, probs)
    assert 0.0 <= ece <= 1.0


def test_threshold_for_target_fpr_respects_bound():
    y = np.array([0] * 10 + [1] * 10)
    rng = np.random.default_rng(2)
    scores = np.concatenate([rng.random(10) * 0.5, rng.random(10) * 0.5 + 0.5])
    t = threshold_for_target_fpr(y, scores, target_fpr=0.1)
    fpr = false_positive_rate_at_threshold(y, scores, t)
    assert fpr <= 0.1 + 1e-9


def test_f1_basic():
    y = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 0, 0])
    assert f1(y, pred) == 2 / 3
