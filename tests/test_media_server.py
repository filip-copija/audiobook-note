import http.client
import json
import urllib.parse
from collections.abc import Iterator
from pathlib import Path

import pytest

from notecast.library import Entry, EntryNotFound
from notecast.media_server import MediaServer

AUDIO = bytes(range(256)) * 4  # 1024 bytes with a recognisable pattern
PEAKS = json.dumps({"version": 1, "peaks": [0.5]}).encode()


def _entry(root: Path, entry_id: str = "e1") -> Entry:
    folder = root / entry_id
    folder.mkdir()
    (folder / "audio.mp3").write_bytes(AUDIO)
    (folder / "peaks.json").write_bytes(PEAKS)
    (folder / "script.txt").write_text("L: tajne\n", encoding="utf-8")  # exists, never served
    return Entry(
        id=entry_id, kind="tts", title="t", created_at="2026-12-11T00:00:00+00:00",
        duration_s=1.0, engine="edge", voice="v", dir=folder, audio_file="audio.mp3",
        peaks_file="peaks.json", script_file="script.txt",
    )  # fmt: skip


@pytest.fixture
def server(tmp_path: Path) -> Iterator[MediaServer]:
    entries = {"e1": _entry(tmp_path)}

    def resolve(entry_id: str) -> Entry:
        if entry_id not in entries:
            raise EntryNotFound(entry_id)
        return entries[entry_id]

    with MediaServer(resolve) as media:
        yield media


def _request(
    url: str, method: str = "GET", headers: dict[str, str] | None = None
) -> tuple[int, dict[str, str], bytes]:
    parts = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
    try:
        conn.request(method, parts.path, headers=headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        conn.close()


def _path_url(server: MediaServer, path: str) -> str:
    return f"http://127.0.0.1:{server.port}{path}"


def test_binds_loopback_only(server: MediaServer) -> None:
    assert server.url_for("e1", "audio.mp3").startswith(f"http://127.0.0.1:{server.port}/")


def test_full_get(server: MediaServer) -> None:
    status, headers, body = _request(server.url_for("e1", "audio.mp3"))
    assert status == 200 and body == AUDIO
    assert headers["Content-Type"] == "audio/mpeg"
    assert headers["Content-Length"] == "1024" and headers["Accept-Ranges"] == "bytes"


def test_head_sends_headers_only(server: MediaServer) -> None:
    status, headers, body = _request(server.url_for("e1", "audio.mp3"), "HEAD")
    assert (status, body) == (200, b"") and headers["Content-Length"] == "1024"


@pytest.mark.parametrize(
    ("spec", "start", "end"),
    [("bytes=0-99", 0, 99), ("bytes=100-", 100, 1023), ("bytes=-50", 974, 1023),
     ("bytes=1000-5000", 1000, 1023)],
)  # fmt: skip
def test_single_ranges(server: MediaServer, spec: str, start: int, end: int) -> None:
    status, headers, body = _request(server.url_for("e1", "audio.mp3"), headers={"Range": spec})
    assert status == 206
    assert headers["Content-Range"] == f"bytes {start}-{end}/1024"
    assert body == AUDIO[start : end + 1]


@pytest.mark.parametrize("spec", ["bytes=1024-", "bytes=2000-3000", "bytes=-0", "bytes=50-10"])
def test_unsatisfiable_range(server: MediaServer, spec: str) -> None:
    status, headers, body = _request(server.url_for("e1", "audio.mp3"), headers={"Range": spec})
    assert (status, body) == (416, b"")
    assert headers["Content-Range"] == "bytes */1024"


def test_malformed_or_multi_range_sends_whole_file(server: MediaServer) -> None:
    for spec in ("bytes=0-1,5-6", "items=1-2", "bytes=-"):
        status, _, body = _request(server.url_for("e1", "audio.mp3"), headers={"Range": spec})
        assert (status, body) == (200, AUDIO)


def test_peaks_json(server: MediaServer) -> None:
    status, headers, body = _request(server.url_for("e1", "peaks.json"))
    assert status == 200 and headers["Content-Type"] == "application/json" and body == PEAKS


def test_wrong_token_is_not_found(server: MediaServer) -> None:
    url = server.url_for("e1", "audio.mp3")
    token = urllib.parse.urlsplit(url).path.split("/")[1]
    status, _, body = _request(url.replace(token, "x" * len(token)))
    assert status in (403, 404) and body == b""


@pytest.mark.parametrize(
    "suffix",
    ["entry/nope/audio.mp3", "entry/e1/script.txt", "entry/e1/../e1/audio.mp3",
     "entry/..%2Fe1/audio.mp3", "entry/e1/..%2Fe1%2Faudio.mp3", "entry/e1/", "entry/e1",
     "entry", "", "other/e1/audio.mp3"],
)  # fmt: skip
def test_unknown_traversal_and_other_files_are_not_found(server: MediaServer, suffix: str) -> None:
    token = urllib.parse.urlsplit(server.url_for("e1", "audio.mp3")).path.split("/")[1]
    status, _, body = _request(_path_url(server, f"/{token}/{suffix}"))
    assert (status, body) == (404, b"")


def test_no_listing_at_root_or_token(server: MediaServer) -> None:
    token = urllib.parse.urlsplit(server.url_for("e1", "audio.mp3")).path.split("/")[1]
    for path in ("/", f"/{token}/", f"/{token}/entry/"):
        assert _request(_path_url(server, path))[0] == 404


def test_read_only(server: MediaServer) -> None:
    status, _, _ = _request(server.url_for("e1", "audio.mp3"), "PUT")
    assert status in (405, 501)


@pytest.mark.parametrize("origin", ["http://127.0.0.1:41234", "http://localhost:8000"])
def test_cors_echoes_loopback_origin(server: MediaServer, origin: str) -> None:
    _, headers, _ = _request(server.url_for("e1", "audio.mp3"), headers={"Origin": origin})
    assert headers["Access-Control-Allow-Origin"] == origin
    assert headers["Vary"] == "Origin"


@pytest.mark.parametrize(
    "origin", ["https://example.com", "http://127.0.0.1.example.com", "null", "http://0.0.0.0:8000"]
)
def test_cors_header_absent_for_other_origins(server: MediaServer, origin: str) -> None:
    _, headers, _ = _request(server.url_for("e1", "audio.mp3"), headers={"Origin": origin})
    assert "Access-Control-Allow-Origin" not in headers
    assert headers["Vary"] == "Origin"


def test_preflight_from_loopback_origin(server: MediaServer) -> None:
    origin = "http://127.0.0.1:41234"
    status, headers, _ = _request(server.url_for("e1", "audio.mp3"), "OPTIONS", {"Origin": origin})
    assert status == 204 and headers["Access-Control-Allow-Origin"] == origin


def test_file_replaced_on_disk_is_served_fresh(server: MediaServer, tmp_path: Path) -> None:
    (tmp_path / "e1" / "audio.mp3").write_bytes(b"new")
    status, headers, body = _request(server.url_for("e1", "audio.mp3"))
    assert (status, body) == (200, b"new") and headers["Cache-Control"] == "no-store"


def test_stop_closes_the_port(tmp_path: Path) -> None:
    media = MediaServer(lambda entry_id: _entry(tmp_path)).start()
    port = media.port
    media.stop()
    media.stop()  # twice is fine
    with pytest.raises(OSError):
        _request(f"http://127.0.0.1:{port}/x")
    with pytest.raises(RuntimeError):
        media.url_for("e1", "audio.mp3")
