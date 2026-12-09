"""Shared pytest fixtures."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from notecast.paths import APP_NAME, HOME_ENV_VAR


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Points all app data at a fresh temp dir so tests never touch real user folders."""
    monkeypatch.setenv(HOME_ENV_VAR, str(tmp_path))
    yield tmp_path
    logger = logging.getLogger(APP_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(logging.NOTSET)
    logger.propagate = True
