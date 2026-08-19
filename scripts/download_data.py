#!/usr/bin/env python
"""Standalone script: fetch and cache JBB-Behaviors + artifacts.

Run: python scripts/download_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aegis.config import get_config  # noqa: E402
from aegis.data.ingestion import DataIngestionError, load_all_artifacts, load_jbb_behaviors  # noqa: E402
from aegis.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.download_data")


def main() -> None:
    cfg = get_config()
    behaviors = load_jbb_behaviors(cfg)
    logger.info("JBB-Behaviors: %d rows (%d harmful / %d benign)",
                len(behaviors), int(behaviors["is_harmful"].sum()), int((~behaviors["is_harmful"]).sum()))
    try:
        artifacts = load_all_artifacts(cfg)
        logger.info("Artifacts: %d rows", len(artifacts))
    except DataIngestionError as exc:
        logger.warning("Artifact download incomplete: %s", exc)


if __name__ == "__main__":
    main()
