"""edge-tts engine: Microsoft Edge's online read-aloud voices (text is sent to Microsoft)."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import aiohttp
import edge_tts
from edge_tts.constants import BASE_URL

from notecast.tts.base import TTSEngine, register_engine
from notecast.tts.errors import SynthesisError

TRIES = 3
BACKOFF_S = 1.0
REACHABLE_TIMEOUT_S = 3.0
SERVICE_HOST = BASE_URL.split("/", 1)[0]
_RETRYABLE = (edge_tts.exceptions.EdgeTTSException, aiohttp.ClientError, asyncio.TimeoutError,
              OSError)  # fmt: skip

logger = logging.getLogger(__name__)


def format_rate(rate_pct: int) -> str:
    """Returns the edge-tts rate string, e.g. ``"+10%"``, ``"-5%"``, ``"+0%"``."""
    return f"{rate_pct:+d}%"


def reachable(timeout_s: float = REACHABLE_TIMEOUT_S) -> bool:
    """Returns whether the edge-tts service accepts a TCP connection on port 443."""
    try:
        with socket.create_connection((SERVICE_HOST, 443), timeout=timeout_s):
            return True
    except OSError:
        return False


class EdgeEngine(TTSEngine):
    """edge-tts behind the ``TTSEngine`` Strategy, with retries and backoff."""

    name = "edge"

    def __init__(
        self,
        tries: int = TRIES,
        backoff_s: float = BACKOFF_S,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Creates the engine.

        Args:
            tries: Attempts per line before giving up.
            backoff_s: Delay after the first failure; doubles after each one.
            sleep: Injected for tests.
        """
        self._tries = tries
        self._backoff_s = backoff_s
        self._sleep = sleep

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        """Speaks ``text`` unchanged and writes an MP3 (24 kHz mono) in ``out_dir``.

        Raises:
            SynthesisError: If every try fails (network loss, service error).
        """
        fd, name = tempfile.mkstemp(dir=out_dir, prefix="edge-", suffix=".mp3")
        os.close(fd)
        out = Path(name)
        last_error: BaseException | None = None
        for attempt in range(self._tries):
            try:
                edge_tts.Communicate(text, voice, rate=format_rate(rate_pct)).save_sync(str(out))
                if out.stat().st_size == 0:
                    raise edge_tts.exceptions.NoAudioReceived("empty audio")
                return out
            except _RETRYABLE as exc:
                last_error = exc
                logger.warning("edge-tts try %d/%d failed: %s", attempt + 1, self._tries, exc)
                if attempt + 1 < self._tries:
                    self._sleep(self._backoff_s * 2**attempt)
        out.unlink(missing_ok=True)
        raise SynthesisError(f"edge-tts failed after {self._tries} tries: {last_error}") from (
            last_error
        )

    def available(self) -> bool:
        """Returns whether the service is reachable now."""
        return reachable()


register_engine(EdgeEngine.name, EdgeEngine)
