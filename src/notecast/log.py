"""Logging setup: a rotating file in the log dir plus stderr."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from notecast.paths import APP_NAME, AppPaths

LOG_LEVEL_ENV_VAR = "NOTECAST_LOG_LEVEL"
LOG_FILE_NAME = "notecast.log"
DEFAULT_LEVEL = "INFO"
_MAX_BYTES = 1_000_000
_BACKUP_COUNT = 3
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def resolve_level(level: str | int | None = None) -> int:
    """Turns a level name or number into a logging level.

    Args:
        level: A name such as ``"DEBUG"``, a number, or None to read
            ``NOTECAST_LOG_LEVEL`` (default ``INFO``).

    Returns:
        The numeric logging level.

    Raises:
        ValueError: If the name is not a known logging level.
    """
    if level is None:
        level = os.environ.get(LOG_LEVEL_ENV_VAR) or DEFAULT_LEVEL
    if isinstance(level, int):
        return level
    numeric = logging.getLevelName(level.strip().upper())
    if not isinstance(numeric, int):
        raise ValueError(f"Unknown log level: {level!r}")
    return numeric


def setup_logging(level: str | int | None = None, paths: AppPaths | None = None) -> Path:
    """Configures the ``notecast`` logger; safe to call more than once.

    The file gets every record at ``level``. Stderr shows only warnings and
    errors, so command output such as the doctor table stays readable.

    Args:
        level: Log level; None reads ``NOTECAST_LOG_LEVEL``.
        paths: App directories; None builds them from the environment.

    Returns:
        The path of the log file.
    """
    numeric_level = resolve_level(level)
    log_dir = (paths or AppPaths.from_env()).log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / LOG_FILE_NAME

    logger = logging.getLogger(APP_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = logging.Formatter(_FORMAT)
    file_handler = RotatingFileHandler(
        log_file, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stderr_handler = logging.StreamHandler()
    stderr_handler.setLevel(max(numeric_level, logging.WARNING))
    stderr_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stderr_handler)
    return log_file
