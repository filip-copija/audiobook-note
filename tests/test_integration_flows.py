"""The CLI flows end to end: fake TTS and STT engines, real ffmpeg, real rclone.

rclone only ever sees a temp config with an ``alias`` remote pointing at a temp
folder (``RCLONE_CONFIG``), never the user's own remotes. Without rclone the
upload part is skipped and the rest still runs.
"""

import json
import shutil
import sqlite3
import subprocess
import wave
from pathlib import Path

import pytest

from notecast import config, flows, library
from notecast.cli import main
from notecast.config import Settings, SyncSettings
from notecast.jobs import JobContext
from notecast.library import Entry, Library
from notecast.script_parser import parse_file
from notecast.stt import commands as stt_commands
from notecast.stt.base import Segment, STTEngine, Transcript, Word
from notecast.tts import pipeline
from notecast.tts.base import TTSEngine

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed"),
]

HAS_RCLONE = shutil.which("rclone") is not None
REMOTE = "notecastit"
SCRIPT = """# TYTUL: Integracja
# GLOSY: L=zenski

[ROZDZIAL: Pierwszy]
L: Pierwsza linia.
L: Druga linia.
L: Trzecia linia.
[PAUZA: 1]
L: Czwarta linia.
"""
LINE_7 = "Trzecia linia."


class ToneEngine(TTSEngine):
    """0.4 s of a square wave per call, a little louder each call, so new audio differs."""

    name = "edge"

    def __init__(self) -> None:
        self.sent: list[str] = []

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.sent.append(text)
        level = 10 + len(self.sent)
        out = out_dir / f"tone-{len(self.sent)}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes((bytes([0, level]) * 30 + bytes([0, 256 - level]) * 30) * 160)
        return out

    def available(self) -> bool:
        return True


class ScriptEcho(STTEngine):
    """Hears exactly the script's words."""

    name = "fake"

    def __init__(self, script: Path) -> None:
        self.script = script

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        text = " ".join(u.text for u in parse_file(self.script).utterances)
        words = tuple(Word(float(i), i + 0.5, w) for i, w in enumerate(text.split()))
        return Transcript((Segment(0.0, 9.0, text, words),), language, "whisper", "fake")

    def available(self) -> bool:
        return True


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, ToneEngine, Path]:
    """Script, fake engines, temp rclone remote and ``sync.auto``; returns script, TTS, cloud."""
    script = tmp_path / "notatki" / "integracja.txt"
    script.parent.mkdir()
    script.write_text(SCRIPT, encoding="utf-8")
    tts, stt = ToneEngine(), ScriptEcho(script)
    monkeypatch.setattr(pipeline, "pick_engine", lambda name: tts)
    monkeypatch.setattr(flows, "default_stt", lambda settings, paths=None: stt)
    monkeypatch.setattr(stt_commands, "_make_engine", lambda args, settings: stt)
    monkeypatch.setattr(library, "_system_trash", lambda path: False)
    cloud = tmp_path / "cloud"
    cloud.mkdir()
    if HAS_RCLONE:
        rclone_conf = tmp_path / "rclone.conf"
        rclone_conf.write_text(f"[{REMOTE}]\ntype = alias\nremote = {cloud}\n", encoding="utf-8")
        monkeypatch.setenv("RCLONE_CONFIG", str(rclone_conf))
        config.save(Settings(sync=SyncSettings(remote=REMOTE, path="notecast", auto=True)))
    return script, tts, cloud


def _row(entry_id: str) -> dict[str, object]:
    with Library.open() as lib:
        conn = sqlite3.connect(lib.db_path)
    conn.row_factory = sqlite3.Row
    row = dict(conn.execute("SELECT * FROM entries WHERE id = ?", (entry_id,)).fetchone())
    conn.close()
    return row


def _only_entry() -> Entry:
    [entry] = Library.open().entries()
    return entry


def _chapters(path: Path) -> list[str]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(path)],
        check=True,
        capture_output=True,
    ).stdout
    return [chapter["tags"]["title"] for chapter in json.loads(out)["chapters"]]


def test_read_verify_sync_and_regenerate(
    setup: tuple[Path, ToneEngine, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    script, tts, cloud = setup

    # read → library entry, verified, uploaded.
    assert main(["read", str(script), "--verify"]) == 0
    out = capsys.readouterr().out
    entry = _only_entry()
    assert "match: 100.0 %" in out
    assert sorted(p.name for p in entry.dir.iterdir()) == [
        "audio.mp3", "meta.json", "peaks.json", "script.txt", "verify.json",
    ]  # fmt: skip
    assert _chapters(entry.audio_path) == ["Pierwszy"]
    assert (entry.dir / "script.txt").read_text(encoding="utf-8") == SCRIPT
    assert [line for line, _ in entry.line_starts] == [5, 6, 7, 9]
    verify_json = json.loads((entry.dir / "verify.json").read_text(encoding="utf-8"))
    assert verify_json == {"match_pct": 100.0, "diffs": []}
    assert entry.verify_match_pct == 100.0
    meta = json.loads((entry.dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["source_path"] == "integracja.txt"
    assert not {"position_s", "opened", "sync_status"} & meta.keys()
    if HAS_RCLONE:
        assert entry.sync_status == "synced"
        assert f"uploaded to {REMOTE}:notecast/{entry.id}" in out
        remote_dir = cloud / "notecast" / entry.id
        assert sorted(p.name for p in remote_dir.iterdir()) == sorted(
            p.name for p in entry.dir.iterdir()
        )
        assert (remote_dir / "audio.mp3").read_bytes() == entry.audio_path.read_bytes()

    # regenerate without --replace: nothing changes.
    tts.sent.clear()
    before = (entry.audio_path.read_bytes(), (entry.dir / "meta.json").read_bytes(), _row(entry.id))
    assert main(["verify", entry.id, "--regenerate", "7"]) == 0
    out = capsys.readouterr().out
    assert tts.sent == [LINE_7]
    assert "lines: 1 synthesized, 3 cached" in out and "kept current" in out
    after = (entry.audio_path.read_bytes(), (entry.dir / "meta.json").read_bytes(), _row(entry.id))
    assert after == before

    # regenerate with --replace: one line synthesized, audio swapped, uploaded again.
    tts.sent.clear()
    assert main(["verify", entry.id, "--regenerate", "7", "--replace"]) == 0
    out = capsys.readouterr().out
    assert tts.sent == [LINE_7]
    assert "lines: 1 synthesized, 3 cached" in out and f"replaced: {entry.audio_path}" in out
    updated = _only_entry()
    assert updated.audio_path.read_bytes() != before[0]
    assert updated.verify_match_pct == 100.0
    assert _chapters(updated.audio_path) == ["Pierwszy"]
    if HAS_RCLONE:
        assert updated.sync_status == "synced"
        remote_audio = cloud / "notecast" / entry.id / "audio.mp3"
        assert remote_audio.read_bytes() == updated.audio_path.read_bytes()

    assert main(["library", "list"]) == 0
    listed = capsys.readouterr().out
    assert entry.id in listed and "Integracja" in listed
