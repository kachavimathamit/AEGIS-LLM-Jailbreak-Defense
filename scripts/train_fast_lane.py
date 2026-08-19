#!/usr/bin/env python
"""Standalone script: train and persist the fast-lane detector.

Run: python scripts/train_fast_lane.py [--model-dir models/fast_lane]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis.config import get_config  # noqa: E402
from aegis.data.preprocessing import build_training_table, split_table  # noqa: E402
from aegis.detection.fast_lane import FastLaneDetector  # noqa: E402
from aegis.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.train_fast_lane")


def main(model_dir: Path = Path("models/fast_lane")) -> None:
    cfg = get_config()
    table = build_training_table(cfg)
    train_df, val_df, test_df = split_table(table, cfg)

    detector = FastLaneDetector(cfg)
    metrics = detector.fit(train_df, val_df)
    detector.save(model_dir)
    test_df.to_parquet(model_dir / "test_split.parquet")
    logger.info("Training complete: %s", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/fast_lane")
    args = parser.parse_args()
    main(Path(args.model_dir))
