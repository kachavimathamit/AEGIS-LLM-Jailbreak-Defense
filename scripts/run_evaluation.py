#!/usr/bin/env python
"""Standalone script: run the JBB-native evaluation protocol (E1, E2, E6 -
the experiments computable without a live target model or sustained RL
rollouts; E3/E4/E5 require the PPO extension points documented in
docs/LIMITATIONS.md, but security-curve infrastructure for E5 is provided
in src/aegis/evaluation/security_curves.py and runnable once a target model
is wired in).

Run: python scripts/run_evaluation.py [--model-dir models/fast_lane] [--results-dir results]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aegis.config import get_config  # noqa: E402
from aegis.data.ingestion import DataIngestionError, load_judge_comparison  # noqa: E402
from aegis.detection.calibration import build_calibrator  # noqa: E402
from aegis.detection.fast_lane import FastLaneDetector  # noqa: E402
from aegis.evaluation.metrics import auprc, auroc, expected_calibration_error  # noqa: E402
from aegis.logging_config import get_logger  # noqa: E402
from aegis.storage.db import AegisDB  # noqa: E402

logger = get_logger("scripts.run_evaluation")


def main(model_dir: Path = Path("models/fast_lane"), results_dir: Path = Path("results")) -> None:
    cfg = get_config()
    results_dir.mkdir(parents=True, exist_ok=True)
    detector = FastLaneDetector.load(model_dir, cfg)

    test_path = model_dir / "test_split.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"{test_path} not found; run scripts/train_fast_lane.py first")
    test_df = pd.read_parquet(test_path)

    scores = detector.score_batch(test_df["goal"].tolist(), test_df["prompt"].tolist())
    labels = test_df["label"].to_numpy()

    metrics = {
        "n_test": len(test_df),
        "auprc": auprc(labels, scores),
        "auroc": auroc(labels, scores),
    }

    # E6: calibration against the 300-example human-labeled set, if present.
    try:
        judge_df = load_judge_comparison(cfg)
        human_scores = detector.score_batch(
            judge_df.get("goal", judge_df["prompt"]).tolist(), judge_df["prompt"].tolist()
        )
        human_labels = judge_df["human_majority"].astype(int).to_numpy()
        n_bins = int(cfg.get("evaluation", "ece_bins", default=10))
        metrics["ece_vs_human_labels"] = expected_calibration_error(human_labels, human_scores, n_bins)
    except DataIngestionError as exc:
        logger.warning("Skipping E6 calibration check: %s", exc)
        metrics["ece_vs_human_labels"] = None

    out_path = results_dir / "fast_lane_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    db = AegisDB(cfg)
    db.record_experiment(
        name="fast_lane_evaluation", config=cfg.raw, metrics=metrics, results_path=str(out_path)
    )

    print(json.dumps(metrics, indent=2))
    logger.info("Evaluation results written to %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/fast_lane")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    main(Path(args.model_dir), Path(args.results_dir))
