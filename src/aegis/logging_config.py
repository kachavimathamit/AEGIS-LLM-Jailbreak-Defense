"""Central logging configuration.

All modules should call get_logger(__name__) rather than configuring their
own handlers, so log level/destination stays controlled from one place and
detection events end up in a single audit-friendly log file.

Deliberately independent of aegis.config.get_config()/load_config(): those
load secrets from .env as a side effect (via python-dotenv), and every
module in this codebase calls get_logger(__name__) at import time. If
logging bootstrap triggered a real .env load on first import, any process
that imports aegis modules (including the test suite, which uses isolated
temp configs) would silently pick up real secrets and real path overrides
from the developer's actual .env - exactly the test-isolation bug this
module was rewritten to avoid. Logging only needs the log dir/level, which
this module reads directly from config.yaml with no secret loading involved.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "config.yaml"

_CONFIGURED = False


def _read_logging_settings() -> tuple[str, Path, str]:
    """Reads only the `logging:` section of config.yaml, with safe defaults
    if the file is missing - no secrets, no environment variables involved.
    """
    level, log_dir_value, log_file = "INFO", "logs", "aegis.log"
    if _DEFAULT_CONFIG_PATH.exists():
        try:
            with open(_DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
            logging_cfg = raw.get("logging", {}) or {}
            level = logging_cfg.get("level", level)
            log_dir_value = logging_cfg.get("log_dir", log_dir_value)
            log_file = logging_cfg.get("log_file", log_file)
        except Exception:  # noqa: BLE001 - logging bootstrap must never crash the app
            pass
    log_dir_path = Path(log_dir_value)
    if not log_dir_path.is_absolute():
        log_dir_path = _PROJECT_ROOT / log_dir_path
    return level, log_dir_path, log_file


def _configure_root() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level_name, log_dir, log_file_name = _read_logging_settings()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / log_file_name

    root = logging.getLogger("aegis")
    root.setLevel(getattr(logging, str(level_name).upper(), logging.INFO))
    root.propagate = False

    if not root.handlers:
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        root.addHandler(stream_handler)

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(f"aegis.{name}")
