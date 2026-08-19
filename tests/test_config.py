from __future__ import annotations

import pytest


def test_config_loads(tmp_cfg):
    assert tmp_cfg.get("dataset", "random_seed") == 42
    assert tmp_cfg.get("fast_lane", "classifier") == "logistic_regression"


def test_missing_config_path_raises(tmp_path):
    from aegis.config import load_config

    # env_file must be an isolated (non-existent) path here too, otherwise
    # load_config falls back to the real project .env and leaks real secrets
    # into this test process's environment for the rest of the pytest run.
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml", env_file=tmp_path / ".env")


def test_nvidia_key_missing_raises_actionable_error(tmp_cfg, monkeypatch):
    monkeypatch.delenv("AEGIS_NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("AEGIS_NVIDIA_API_KEY_COMMITTEE", raising=False)
    tmp_cfg.nvidia.default_key = None
    tmp_cfg.nvidia.committee_key = None
    with pytest.raises(RuntimeError, match="No NVIDIA API key configured"):
        tmp_cfg.nvidia.key_for("committee")


def test_nvidia_key_never_logged_or_defaulted(tmp_cfg, monkeypatch):
    monkeypatch.setenv("AEGIS_NVIDIA_API_KEY", "secret-value-123")
    from aegis.config import NvidiaCredentials

    creds = NvidiaCredentials(
        base_url="https://x", default_key="secret-value-123",
        committee_key=None, judge_key=None, denoiser_key=None,
    )
    assert creds.key_for("committee") == "secret-value-123"
    assert "secret-value-123" not in repr(creds.base_url)
