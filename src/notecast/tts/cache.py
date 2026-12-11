"""Per-line audio cache, so re-rendering a script synthesizes only changed lines.

An entry is keyed by ``sha256(engine|voice|rate|text)``: any change to the
words, the voice, the engine or the speed gives a new key, and the old entry
is simply never read again.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from notecast.paths import AppPaths

CACHE_SUBDIR = "tts"

T = TypeVar("T")

logger = logging.getLogger(__name__)


def cache_key(engine: str, voice: str, rate_pct: int, text: str) -> str:
    """Returns the cache key of one synthesized text.

    Args:
        engine: Engine name, e.g. ``edge``.
        voice: Engine voice id.
        rate_pct: Speed change in percent.
        text: Exact text sent to the engine.

    Returns:
        A 64-character hex digest.
    """
    return hashlib.sha256(f"{engine}|{voice}|{rate_pct}|{text}".encode()).hexdigest()


class LineCache:
    """Audio files of synthesized lines, stored by cache key."""

    def __init__(self, root: Path) -> None:
        """Creates a cache rooted at ``root`` (created on first write)."""
        self.root = root

    @classmethod
    def default(cls, paths: AppPaths | None = None) -> LineCache:
        """Returns the cache in the app cache dir (``<cache>/tts``)."""
        return cls((paths or AppPaths.from_env()).cache_dir / CACHE_SUBDIR)

    def _dir(self, key: str) -> Path:
        # Two-character shards keep directories small on long scripts.
        return self.root / key[:2]

    def path(self, key: str) -> Path | None:
        """Returns the stored file for ``key``, or None if there is none."""
        return next(self._dir(key).glob(f"{key}.*"), None)

    def get(self, key: str, decode: Callable[[Path], T]) -> T | None:
        """Loads an entry through ``decode``, treating broken entries as misses.

        A zero-size file or one ``decode`` rejects (raises) is deleted, so the
        caller re-synthesizes the line.

        Args:
            key: Cache key from ``cache_key``.
            decode: Reads the audio file, e.g. into PCM; raises if it cannot.

        Returns:
            ``decode(path)``, or None on a miss.
        """
        path = self.path(key)
        if path is None:
            return None
        try:
            if path.stat().st_size == 0:
                raise ValueError("empty file")
            return decode(path)
        except Exception as exc:  # Any decode failure means "re-synthesize".
            logger.warning("tts cache: dropping broken entry %s (%s)", path.name, exc)
            self.discard(key)
            return None

    def put(self, key: str, source: Path) -> Path:
        """Moves ``source`` into the cache atomically.

        The file is copied to a temp name in the target folder and renamed,
        so a crash never leaves a half-written entry under the real name.

        Args:
            key: Cache key from ``cache_key``.
            source: Freshly synthesized audio file; it is removed afterwards.

        Returns:
            The cached file path (the source suffix is kept).
        """
        target_dir = self._dir(key)
        target_dir.mkdir(parents=True, exist_ok=True)
        self.discard(key)
        target = target_dir / f"{key}{source.suffix or '.audio'}"
        fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".tmp-")
        os.close(fd)
        try:
            shutil.copyfile(source, tmp_name)
            os.replace(tmp_name, target)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        source.unlink(missing_ok=True)
        return target

    def size_bytes(self) -> int:
        """Returns the total size of the stored files (0 for an empty or missing cache)."""
        if not self.root.is_dir():
            return 0
        return sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())

    def clear(self) -> int:
        """Deletes every stored line; the next render synthesizes them again.

        Returns:
            The number of bytes freed.
        """
        freed = self.size_bytes()
        if self.root.is_dir():
            shutil.rmtree(self.root)
        logger.info("tts cache: cleared %d bytes", freed)
        return freed

    def discard(self, key: str) -> None:
        """Deletes every stored file for ``key``."""
        for path in self._dir(key).glob(f"{key}.*"):
            path.unlink(missing_ok=True)
