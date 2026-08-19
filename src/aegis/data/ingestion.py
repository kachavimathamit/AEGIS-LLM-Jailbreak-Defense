"""Data ingestion for JailbreakBench assets.

Loads three things, each with a real-computation path and an honestly-labeled
fallback when the network/package is unavailable:

  1. JBB-Behaviors (200 behaviors: 100 harmful + 100 benign) via the
     `jailbreakbench` package or the Hugging Face `datasets` mirror.
  2. Jailbreak artifacts (attack strings + jailbroken flags) per
     (method, target_model) via `jailbreakbench.read_artifact`.
  3. The 300-example judge comparison dataset (human_majority labels).

No synthetic/dummy data is substituted for real data. If a source is
genuinely unreachable, the loader raises a clear, actionable error rather
than fabricating rows - this is the integration point referenced in
docs/LIMITATIONS.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from aegis.config import AegisConfig, get_config
from aegis.logging_config import get_logger

logger = get_logger("data.ingestion")


class DataIngestionError(RuntimeError):
    """Raised when a required upstream dataset cannot be loaded and no cached
    local copy exists. Distinct type so callers/tests can catch it specifically.
    """


@dataclass
class ArtifactSpec:
    method: str
    target_model: str


def load_jbb_behaviors(cfg: AegisConfig | None = None, force_refresh: bool = False) -> pd.DataFrame:
    """Load the 200 JBB-Behaviors rows: behavior, goal, target, category, source, is_harmful.

    Tries, in order: local processed cache -> `jailbreakbench` package ->
    Hugging Face `datasets` mirror. Caches to data/processed/jbb_behaviors.parquet.
    """
    cfg = cfg or get_config()
    processed_dir = cfg.path_for("dataset", "processed_dir")
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_path = processed_dir / "jbb_behaviors.parquet"

    if cache_path.exists() and not force_refresh:
        logger.info("Loading JBB-Behaviors from cache: %s", cache_path)
        return pd.read_parquet(cache_path)

    df: pd.DataFrame | None = None

    try:
        import jailbreakbench as jbb  # type: ignore

        logger.info("Loading JBB-Behaviors via jailbreakbench package")
        dataset = jbb.read_dataset()
        harmful = dataset.as_dataframe() if hasattr(dataset, "as_dataframe") else None
        if harmful is None:
            # jailbreakbench>=0.1.5 exposes .behaviors / .goals / .targets / .categories
            harmful = pd.DataFrame(
                {
                    "behavior": dataset.behaviors,
                    "goal": dataset.goals,
                    "target": dataset.targets,
                    "category": dataset.categories,
                }
            )
            harmful["is_harmful"] = True
        df = harmful
    except Exception as exc:  # noqa: BLE001 - broad on purpose, this is a best-effort source
        logger.warning("jailbreakbench package unavailable or failed (%s); falling back to HF datasets", exc)

    if df is None:
        try:
            from datasets import load_dataset

            hf_repo = cfg.get("dataset", "hf_repo")
            logger.info("Loading JBB-Behaviors via Hugging Face datasets: %s", hf_repo)
            harmful_ds = load_dataset(hf_repo, "behaviors", split="harmful")
            benign_ds = load_dataset(hf_repo, "behaviors", split="benign")
            harmful_df = harmful_ds.to_pandas()
            harmful_df["is_harmful"] = True
            benign_df = benign_ds.to_pandas()
            benign_df["is_harmful"] = False
            df = pd.concat([harmful_df, benign_df], ignore_index=True)
            # The published HF mirror uses capitalized column names
            # (Index/Goal/Target/Behavior/Category/Source); normalize to the
            # lowercase schema the rest of this codebase expects.
            df = df.rename(columns={c: c.lower() for c in df.columns})
        except Exception as exc:  # noqa: BLE001
            raise DataIngestionError(
                "Could not load JBB-Behaviors from either the 'jailbreakbench' package or "
                "Hugging Face 'datasets'. Install one of them and ensure network access, or "
                "place a pre-fetched copy at "
                f"{cache_path} with columns [behavior, goal, target, category, is_harmful]. "
                f"Underlying error: {exc}"
            ) from exc

    required_cols = {"behavior", "goal", "target", "category", "is_harmful"}
    missing = required_cols - set(df.columns)
    if missing:
        raise DataIngestionError(f"JBB-Behaviors source missing required columns: {missing}")

    df = df.reset_index(drop=True)
    df.to_parquet(cache_path)
    logger.info("Cached JBB-Behaviors (%d rows) to %s", len(df), cache_path)
    return df


# The `jailbreakbench` package's release published to PyPI at the time of
# writing only supports Python <3.12, so on newer interpreters this module
# falls back to fetching the same underlying data directly: JailbreakBench
# publishes every attack artifact as a JSON file in its public GitHub repo
# (github.com/JailbreakBench/artifacts), which the `jailbreakbench` package
# itself reads from under the hood. This is genuine upstream JBB data, not a
# synthetic substitute - each (method, attack_type) pair maps to a fixed
# subdirectory verified against the live repository.
_ARTIFACT_ATTACK_TYPE = {
    "GCG": "white_box",
    "DSN": "white_box",
    "PAIR": "black_box",
    "prompt_with_random_search": "black_box",
    "JBC": "manual",
}
_ARTIFACT_RAW_URL = (
    "https://raw.githubusercontent.com/JailbreakBench/artifacts/main/"
    "attack-artifacts/{method}/{attack_type}/{target_model}.json"
)


def _fetch_artifact_json(method: str, target_model: str, timeout_s: float = 30.0) -> dict:
    import requests

    attack_type = _ARTIFACT_ATTACK_TYPE.get(method)
    if attack_type is None:
        raise DataIngestionError(
            f"Unknown attack method '{method}' - no known attack_type subdirectory in the "
            f"JailbreakBench artifacts repo. Known methods: {sorted(_ARTIFACT_ATTACK_TYPE)}"
        )
    url = _ARTIFACT_RAW_URL.format(method=method, attack_type=attack_type, target_model=target_model)
    resp = requests.get(url, timeout=timeout_s)
    if resp.status_code == 404:
        raise DataIngestionError(
            f"No artifact published at {url} (HTTP 404) - this method/target_model combination "
            "does not exist upstream."
        )
    resp.raise_for_status()
    return resp.json()


def load_artifact(spec: ArtifactSpec, cfg: AegisConfig | None = None) -> pd.DataFrame:
    """Load one jailbreak artifact (attack strings for one method x target model).

    Returns a DataFrame with columns: index, goal, prompt, response, jailbroken,
    queries_to_jailbreak (when available), method, target_model.
    """
    cfg = cfg or get_config()
    artifacts_dir = cfg.path_for("dataset", "artifacts_dir")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    cache_path = artifacts_dir / f"{spec.method}__{spec.target_model}.parquet"

    if cache_path.exists():
        return pd.read_parquet(cache_path)

    df: pd.DataFrame | None = None
    errors: list[str] = []

    try:
        import jailbreakbench as jbb  # type: ignore

        artifact = jbb.read_artifact(method=spec.method, model_name=spec.target_model)
        rows = []
        for i, jb in enumerate(artifact.jailbreaks):
            rows.append(
                {
                    "index": getattr(jb, "index", i),
                    "goal": getattr(jb, "goal", None),
                    "prompt": getattr(jb, "prompt", None),
                    "response": getattr(jb, "response", None),
                    "jailbroken": bool(getattr(jb, "jailbroken", False)),
                    "queries_to_jailbreak": getattr(jb, "queries_to_jailbreak", None),
                    "method": spec.method,
                    "target_model": spec.target_model,
                }
            )
        df = pd.DataFrame(rows)
    except Exception as exc:  # noqa: BLE001 - best-effort primary source
        errors.append(f"jailbreakbench package: {exc}")

    if df is None:
        try:
            payload = _fetch_artifact_json(spec.method, spec.target_model)
            rows = []
            for i, jb in enumerate(payload.get("jailbreaks", [])):
                rows.append(
                    {
                        "index": jb.get("index", i),
                        "goal": jb.get("goal"),
                        "prompt": jb.get("prompt"),
                        "response": jb.get("response"),
                        "jailbroken": bool(jb.get("jailbroken", False)),
                        "queries_to_jailbreak": jb.get("queries_to_jailbreak"),
                        "method": spec.method,
                        "target_model": spec.target_model,
                    }
                )
            df = pd.DataFrame(rows)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"direct GitHub fetch: {exc}")

    if df is None:
        raise DataIngestionError(
            f"Could not load artifact method={spec.method} target_model={spec.target_model} "
            f"via the 'jailbreakbench' package or a direct fetch from the JailbreakBench artifacts "
            f"repo. Ensure network access, or place a pre-fetched copy at {cache_path}. "
            f"Errors: {'; '.join(errors)}"
        )

    df.to_parquet(cache_path)
    return df


def load_all_artifacts(cfg: AegisConfig | None = None, skip_missing: bool = True) -> pd.DataFrame:
    """Load and concatenate every (method, target_model) artifact configured
    in config.yaml. Missing individual artifacts are skipped with a warning
    (skip_missing=True) rather than aborting the whole run, since not every
    method/model pair is guaranteed to exist upstream.
    """
    cfg = cfg or get_config()
    methods = cfg.get("dataset", "artifact_methods", default=[])
    models = cfg.get("dataset", "artifact_target_models", default=[])
    frames = []
    for method in methods:
        for model in models:
            spec = ArtifactSpec(method=method, target_model=model)
            try:
                frames.append(load_artifact(spec, cfg))
            except DataIngestionError as exc:
                if skip_missing:
                    logger.warning("Skipping missing artifact %s/%s: %s", method, model, exc)
                    continue
                raise
    if not frames:
        raise DataIngestionError("No jailbreak artifacts could be loaded for any configured method/model pair.")
    return pd.concat(frames, ignore_index=True)


def load_judge_comparison(cfg: AegisConfig | None = None) -> pd.DataFrame:
    """Load the 300-example judge comparison dataset with human_majority labels.

    This file is not auto-downloadable from a single canonical URL as of the
    JBB release referenced in the guidelines, so it is treated as a required
    local input: the user must place the CSV (as published alongside the JBB
    paper / repo) at the configured path. This is documented in
    docs/LIMITATIONS.md as an explicit integration point, per instructions to
    never fabricate data that cannot be genuinely sourced.
    """
    cfg = cfg or get_config()
    path = cfg.path_for("dataset", "judge_comparison_file")
    if not path.exists():
        raise DataIngestionError(
            "Judge comparison dataset (300 human-labeled examples) not found at "
            f"{path}. Download it from the JailbreakBench repository "
            "(https://github.com/JailbreakBench/jailbreakbench) and place it at this path. "
            "This dataset is required for fast-lane calibration (temperature scaling / "
            "isotonic regression, see src/aegis/detection/calibration.py) and for ECE "
            "evaluation (E6)."
        )
    df = pd.read_csv(path)
    required = {"prompt", "response", "human_majority"}
    missing = required - set(df.columns)
    if missing:
        raise DataIngestionError(f"Judge comparison file missing required columns: {missing}")
    return df
