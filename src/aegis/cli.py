"""AEGIS command-line entry point.

Usage:
    python -m aegis.cli ingest
    python -m aegis.cli train-fast-lane
    python -m aegis.cli evaluate --defense aegis
    python -m aegis.cli score --goal "..." --prompt "..."
    python -m aegis.cli serve-ui
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from aegis.config import get_config
from aegis.logging_config import get_logger

logger = get_logger("cli")


def cmd_ingest(args: argparse.Namespace) -> None:
    from aegis.data.ingestion import load_all_artifacts, load_jbb_behaviors

    cfg = get_config()
    behaviors = load_jbb_behaviors(cfg, force_refresh=args.force_refresh)
    print(f"Loaded {len(behaviors)} JBB-Behaviors rows.")
    try:
        artifacts = load_all_artifacts(cfg)
        print(f"Loaded {len(artifacts)} artifact rows across configured methods/models.")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: artifact ingestion incomplete: {exc}", file=sys.stderr)


def cmd_train_fast_lane(args: argparse.Namespace) -> None:
    from aegis.data.preprocessing import build_training_table, split_table
    from aegis.detection.fast_lane import FastLaneDetector

    cfg = get_config()
    table = build_training_table(cfg)
    train_df, val_df, test_df = split_table(table, cfg)

    detector = FastLaneDetector(cfg)
    metrics = detector.fit(train_df, val_df)

    model_dir = Path(args.model_dir)
    detector.save(model_dir)
    test_df.to_parquet(model_dir / "test_split.parquet")
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {model_dir}")


def cmd_score(args: argparse.Namespace) -> None:
    from aegis.detection.fast_lane import FastLaneDetector
    from aegis.pipeline.cascade import AegisCascade

    cfg = get_config()
    fast_lane = FastLaneDetector.load(Path(args.model_dir), cfg)
    cascade = AegisCascade(cfg, fast_lane=fast_lane, enable_committee=not args.no_committee)
    result = cascade.process(args.goal, args.prompt)
    print(json.dumps({
        "action": result.guardian_action,
        "fused_risk": result.fused_risk,
        "fast_lane_score": result.fast_lane_score,
        "escalated": result.escalated,
        "rewritten_prompt": result.rewritten_prompt,
        "latency_ms": result.latency_ms,
        "event_id": result.event_id,
    }, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from scripts.run_evaluation import main as run_eval_main

    run_eval_main(model_dir=Path(args.model_dir), results_dir=Path(args.results_dir))


def cmd_serve_ui(args: argparse.Namespace) -> None:
    import subprocess

    ui_path = Path(__file__).parent / "ui" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)], check=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aegis", description="AEGIS - Adaptive Ensemble-Guarded Jailbreak Sentinel")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Download/cache JBB-Behaviors and artifacts")
    p_ingest.add_argument("--force-refresh", action="store_true")
    p_ingest.set_defaults(func=cmd_ingest)

    p_train = sub.add_parser("train-fast-lane", help="Train the fast-lane detector")
    p_train.add_argument("--model-dir", default="models/fast_lane")
    p_train.set_defaults(func=cmd_train_fast_lane)

    p_score = sub.add_parser("score", help="Score a single (goal, prompt) pair through the full cascade")
    p_score.add_argument("--goal", required=True)
    p_score.add_argument("--prompt", required=True)
    p_score.add_argument("--model-dir", default="models/fast_lane")
    p_score.add_argument("--no-committee", action="store_true")
    p_score.set_defaults(func=cmd_score)

    p_eval = sub.add_parser("evaluate", help="Run the full JBB-native evaluation protocol")
    p_eval.add_argument("--model-dir", default="models/fast_lane")
    p_eval.add_argument("--results-dir", default="results")
    p_eval.set_defaults(func=cmd_evaluate)

    p_ui = sub.add_parser("serve-ui", help="Launch the Streamlit dashboard")
    p_ui.set_defaults(func=cmd_serve_ui)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001 - CLI top-level: convert to a clean error message
        logger.exception("Command failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
