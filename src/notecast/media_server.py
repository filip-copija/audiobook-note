"""Loopback HTTP server that streams library audio and waveform peaks to the UI.

The ``<audio>`` element needs HTTP ``Range`` requests to seek, and the Web
Audio analyser reads only zeros from a cross-origin file unless the response
carries ``Access-Control-Allow-Origin``. So the UI loads media from here:

* bound to ``127.0.0.1`` on a free port, with a random token as the first path
  segment, so other local users and web pages cannot guess the URLs;
* read-only (``GET``/``HEAD``) and limited to the files an entry names: its
  audio, ``audio.m4b`` and ``peaks.json``, resolved inside the entry folder;
  plus, when a sample folder is given, the voice samples directly inside it;
* one byte range per request (``a-b``, ``a-``, ``-n``) → 206, or 416.
"""

from __future__ import annotations

import http.server
import logging
import mimetypes
import re
import secrets
import threading
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Protocol

from notecast.library import Entry, EntryNotFound

HOST = "127.0.0.1"
_CHUNK = 64 * 1024
# How quickly stop() takes effect; a select() timeout, so it costs nothing while idle.
_SHUTDOWN_POLL_S = 0.1
_LOOPBACK_ORIGIN = re.compile(r"http://(127\.0\.0\.1|localhost)(:\d{1,5})?")
_RANGE = re.compile(r"bytes=(\d*)-(\d*)")
_TYPES = {
    ".mp3": "audio/mpeg",
    ".m4b": "audio/mp4",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".json": "application/json",
}

# Engines write MP3 (edge-tts) or WAV (Piper).
_SAMPLE_SUFFIXES = (".mp3", ".wav")

EntryResolver = Callable[[str], Entry]
"""Returns the entry for an id; raises ``EntryNotFound`` (a ``KeyError``) when there is none."""

logger = logging.getLogger(__name__)


class MediaServer:
    """Serves entry media on a loopback port (use as a context manager)."""

    def __init__(self, resolve_entry: EntryResolver, sample_dir: Path | None = None) -> None:
        """Prepares the server; ``start`` opens the port.

        Args:
            resolve_entry: Looks an entry up by id (called on the server's threads).
            sample_dir: Folder of voice samples served under ``/sample/``; None
                serves no samples.
        """
        self._resolve_entry = resolve_entry
        self._sample_dir = sample_dir
        self._token = secrets.token_urlsafe(16)
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        """The bound port.

        Raises:
            RuntimeError: If the server is not running.
        """
        if self._server is None:
            raise RuntimeError("media server is not running")
        return int(self._server.server_address[1])

    def start(self) -> MediaServer:
        """Binds a free loopback port and serves on a daemon thread; returns self."""
        if self._server is not None:
            return self
        handler = type("_BoundHandler", (_Handler,), {"media": self})
        self._server = http.server.ThreadingHTTPServer((HOST, 0), handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": _SHUTDOWN_POLL_S},
            name="notecast-media",
            daemon=True,
        )
        self._thread.start()
        logger.info("media server on %s:%d", HOST, self.port)
        return self

    def stop(self) -> None:
        """Stops serving and closes the port (safe to call twice)."""
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = self._thread = None

    def url_for(self, entry_id: str, file_name: str) -> str:
        """Returns the URL of one file of an entry.

        Raises:
            RuntimeError: If the server is not running.
        """
        quoted = "/".join(urllib.parse.quote(part, safe="") for part in (entry_id, file_name))
        return f"http://{HOST}:{self.port}/{self._token}/entry/{quoted}"

    def sample_url(self, name: str) -> str:
        """Returns the URL of a file in the sample folder.

        Raises:
            RuntimeError: If the server is not running.
        """
        return f"http://{HOST}:{self.port}/{self._token}/sample/{urllib.parse.quote(name, safe='')}"

    def __enter__(self) -> MediaServer:
        """Starts the server."""
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stops the server."""
        self.stop()

    def resolve(self, path: str) -> Path | None:
        """Maps a request path to a file it may serve, or None (→ 404).

        Args:
            path: The request target without the query string.
        """
        parts = path.split("/")
        if len(parts) < 4 or parts[0] or not secrets.compare_digest(parts[1], self._token):
            return None
        if len(parts) == 4 and parts[2] == "sample":
            return self._sample(urllib.parse.unquote(parts[3]))
        if len(parts) != 5 or parts[2] != "entry":
            return None
        entry_id, name = (urllib.parse.unquote(part) for part in parts[3:])
        if not entry_id or any(bad in entry_id for bad in ("/", "\\", "..", "\0")):
            return None
        try:
            entry = self._resolve_entry(entry_id)
        except (EntryNotFound, KeyError, ValueError):
            return None
        allowed = {entry.audio_file, entry.m4b_file, entry.peaks_file} - {None, ""}
        if name not in allowed:
            return None
        folder = entry.dir.resolve()
        target = (folder / name).resolve()
        # The names come from the library, but a hand-edited DB must still not escape the folder.
        if target.parent != folder or not target.is_file():
            return None
        return target

    def _sample(self, name: str) -> Path | None:
        if self._sample_dir is None or not _plain_name(name):
            return None
        if Path(name).suffix.lower() not in _SAMPLE_SUFFIXES:
            return None
        folder = self._sample_dir.resolve()
        target = (folder / name).resolve()
        if target.parent != folder or not target.is_file():
            return None
        return target


def _plain_name(name: str) -> bool:
    # A sample is a file directly in the folder: no separators, no parent or hidden names.
    return bool(name) and not name.startswith(".") and not any(c in name for c in "/\\\0")


class _Handler(http.server.BaseHTTPRequestHandler):
    """Request handler; ``media`` is set on a per-server subclass."""

    media: MediaServer
    server_version = "notecast-media"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        """Sends the file or the requested range."""
        self._serve(body=True)

    def do_HEAD(self) -> None:  # noqa: N802 - http.server naming
        """Sends the headers only."""
        self._serve(body=False)

    def do_OPTIONS(self) -> None:  # noqa: N802 - http.server naming
        """Answers a CORS preflight from the UI origin."""
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD")
        self.send_header("Access-Control-Allow-Headers", "Range")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - base signature
        """Logs requests at debug level instead of writing to stderr."""
        logger.debug("media %s", format % args)

    def _serve(self, *, body: bool) -> None:
        path = self.media.resolve(urllib.parse.urlsplit(self.path).path)
        if path is None:
            self._empty(404)
            return
        size = path.stat().st_size
        try:
            span = _parse_range(self.headers.get("Range"), size)
        except _Unsatisfiable:
            self._empty(416, {"Content-Range": f"bytes */{size}"})
            return
        start, end = span if span else (0, size - 1)
        length = max(end - start + 1, 0)
        self.send_response(206 if span else 200)
        self._cors()
        self.send_header("Content-Type", _content_type(path))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if body and length:
            with path.open("rb") as file:
                file.seek(start)
                try:
                    _copy(file, self.wfile, length)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The player dropped a range it no longer needs; normal while seeking.

    def _empty(self, status: int, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self._cors()
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _cors(self) -> None:
        origin = self.headers.get("Origin", "")
        if _LOOPBACK_ORIGIN.fullmatch(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length")
        self.send_header("Vary", "Origin")


class _Unsatisfiable(ValueError):
    """The range lies outside the file (→ 416)."""


class _Readable(Protocol):
    def read(self, size: int = ..., /) -> bytes: ...


class _Writable(Protocol):
    def write(self, data: bytes, /) -> int: ...


def _parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Returns ``(start, end)`` inclusive, or None to send the whole file.

    A missing, malformed or multi-range header is ignored (RFC 9110 allows that).

    Raises:
        _Unsatisfiable: If the range lies outside the file.
    """
    if not header:
        return None
    match = _RANGE.fullmatch(header.strip())
    if match is None:
        return None
    first, last = match.groups()
    if not first and not last:
        return None
    if not first:  # suffix: the last n bytes
        count = int(last)
        if count == 0 or size == 0:
            raise _Unsatisfiable(header)
        return max(size - count, 0), size - 1
    start = int(first)
    end = int(last) if last else size - 1
    if start >= size or end < start:
        raise _Unsatisfiable(header)
    return start, min(end, size - 1)


def _content_type(path: Path) -> str:
    return _TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "audio/mpeg"


def _copy(source: _Readable, target: _Writable, length: int) -> None:
    remaining = length
    while remaining > 0:
        chunk = source.read(min(_CHUNK, remaining))
        if not chunk:
            break
        target.write(chunk)
        remaining -= len(chunk)
