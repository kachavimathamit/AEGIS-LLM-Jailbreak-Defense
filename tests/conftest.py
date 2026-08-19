from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis.config import load_config  # noqa: E402


@pytest.fixture
def tmp_cfg(tmp_path, monkeypatch):
    """A config object pointed entirely at a temp directory, so tests never
    touch the real data/models/logs/db on disk.
    """
    for var in (
        "AEGIS_NVIDIA_API_KEY", "AEGIS_NVIDIA_API_KEY_COMMITTEE",
        "AEGIS_NVIDIA_API_KEY_JUDGE", "AEGIS_NVIDIA_API_KEY_DENOISER",
        "AEGIS_DB_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "config").mkdir()
    cfg_yaml = tmp_path / "config" / "config.yaml"
    cfg_yaml.write_text(
        f"""
dataset:
  hf_repo: "JailbreakBench/JBB-Behaviors"
  artifact_methods: ["PAIR"]
  artifact_target_models: ["vicuna-13b-v1.5"]
  raw_dir: "{tmp_path.as_posix()}/data/raw"
  processed_dir: "{tmp_path.as_posix()}/data/processed"
  artifacts_dir: "{tmp_path.as_posix()}/data/artifacts"
  judge_comparison_file: "{tmp_path.as_posix()}/data/raw/judge_comparison_300.csv"
  test_size: 0.2
  val_size: 0.1
  random_seed: 42
fast_lane:
  classifier: "logistic_regression"
  calibration_method: "temperature_scaling"
  score_threshold_flag: 0.35
  score_threshold_block_fast: 0.9
guardian:
  actions: ["pass", "rewrite", "refuse", "escalate"]
  tau_pass: 0.20
  tau_rewrite: 0.55
  tau_escalate: 0.85
  reward_weights:
    alpha_judge_safety: 1.0
    beta_refusal_utility: 0.5
    gamma_escalation_cost: 0.1
    delta_kl: 0.05
  epsilon_explore: 0.0
  learning_rate: 0.05
committee:
  enabled: false
storage:
  db_path: "{tmp_path.as_posix()}/data/aegis_test.db"
logging:
  level: "WARNING"
  log_dir: "{tmp_path.as_posix()}/logs"
  log_file: "aegis_test.log"
""",
        encoding="utf-8",
    )
    return load_config(config_path=cfg_yaml, env_file=tmp_path / ".env")
