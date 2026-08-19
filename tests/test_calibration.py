from __future__ import annotations

import numpy as np
import pytest

from aegis.detection.calibration import IsotonicCalibrator, TemperatureScaler, build_calibrator


def test_temperature_scaler_fits_and_transforms():
    rng = np.random.default_rng(0)
    raw = rng.random(200)
    labels = (raw + rng.normal(0, 0.1, 200) > 0.5).astype(int)
    scaler = TemperatureScaler().fit(raw, labels)
    out = scaler.transform(raw)
    assert out.shape == raw.shape
    assert np.all((out >= 0) & (out <= 1))


def test_temperature_scaler_requires_fit_before_transform():
    scaler = TemperatureScaler()
    with pytest.raises(RuntimeError):
        scaler.transform(np.array([0.5]))


def test_isotonic_calibrator_monotonic_on_sorted_input():
    raw = np.linspace(0, 1, 50)
    labels = (raw > 0.5).astype(int)
    calib = IsotonicCalibrator().fit(raw, labels)
    out = calib.transform(raw)
    assert np.all(np.diff(out) >= -1e-9)


def test_build_calibrator_unknown_method_raises():
    with pytest.raises(ValueError):
        build_calibrator("nonexistent_method")
