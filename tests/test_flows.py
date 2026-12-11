import dataclasses
import json
import shutil
import wave
from pathlib import Path
from typing import Any

import pytest

from notecast import config, flows, library, sync
from notecast.config import Settings, SyncSettings, TTSSettings
from notecast.jobs import JobCancelled, JobContext
from notecast.library import Entry, Library
from notecast.paths import AppPaths
from notecast.script_parser import parse_file
from notecast.stt.base import Segment, STTEngine, Transcript, Word
from notecast.tts.base import RenderSettings, TTSEngine

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SCRIPT = """# TYTUL: Próba przepływu
# GLOSY: L=zenski

L: Pierwsza linia tekstu.
[ROZDZIAL: Rozdział drugi]
L: Druga linia.
L: Trzecia linia z liczbą 2026.
"""
UTTERANCE_LINES = (4, 6, 7)


class ToneEngine(TTSEngine):
    """Writes 0.3 s of a square wave per call; each call is a little louder, so audio differs."""

    name = "edge"

    def __init__(self) -> None:
        self.sent: list[tuple[str, str, int]] = []

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.sent.append((text, voice, rate_pct))
        level = 8 + len(self.sent) % 50
        out = out_dir / f"tone-{len(self.sent)}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes((bytes([0, level]) * 27 + bytes([0, 256 - level]) * 27) * 133)
        return out

    def available(self) -> bool:
        return True


class ScriptEcho(STTEngine):
    """Hears exactly the words of ``script``, except for words listed in ``swap``."""

    name = "fake"

    def __init__(self, script: Path, swap: dict[str, str] | None = None) -> None:
        self.script = script
        self.swap = swap or {}
        self.calls: list[Path] = []

    def transcribe(self, path: Path, language: str, ctx: JobContext) -> Transcript:
        self.calls.append(path)
        ctx.report(0.5, "słucham")
        ctx.check()
        text = " ".join(u.text for u in parse_file(self.script).utterances)
        heard = [self.swap.get(word, word) for word in text.split()]
        words = tuple(Word(float(i), i + 0.5, w) for i, w in enumerate(heard))
        return Transcript((Segment(0.0, float(len(words)), " ".join(heard), words),), language,
                          "whisper", "fake")  # fmt: skip

    def available(self) -> bool:
        return True


class Ctx:
    """A JobContext stand-in that can cancel itself after a number of reports."""

    job_id = "test"

    def __init__(self, cancel_after: int | None = None) -> None:
        self.cancel_after = cancel_after
        self.reports: list[tuple[float, str | None]] = []
        self.data: list[dict[str, Any]] = []

    @property
    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.reports) >= self.cancel_after

    def check(self) -> None:
        if self.cancelled:
            raise JobCancelled

    def report(
        self, progress: float, message: str | None = None, *, data: dict[str, Any] | None = None
    ) -> None:
        self.reports.append((progress, message))
        if data is not None:
            self.data.append(data)


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def script(tmp_path: Path) -> Path:
    path = tmp_path / "notatki" / "skrypt.txt"
    path.parent.mkdir()
    path.write_text(SCRIPT, encoding="utf-8")
    return path


@pytest.fixture
def stt(script: Path) -> ScriptEcho:
    return ScriptEcho(script)


@pytest.fixture
def tts() -> ToneEngine:
    return ToneEngine()


def _ctx(cancel_after: int | None = None) -> Any:
    return Ctx(cancel_after)


def _read(script: Path, tts: ToneEngine, **kwargs: Any) -> flows.ReadOutcome:
    settings = kwargs.pop("settings", Settings())
    render = kwargs.pop("render", RenderSettings(engine="auto"))
    return flows.read_to_library(script, render, settings, _ctx(), tts_engine=tts, **kwargs)


def _work_dirs() -> list[Path]:
    cache = AppPaths.from_env().cache_dir
    return [p for p in cache.iterdir() if p.name.startswith(".")] if cache.exists() else []


def test_read_to_library_creates_one_entry(script: Path, tts: ToneEngine) -> None:
    outcome = _read(script, tts)
    entry = outcome.entry
    assert Library.open().entries() == [entry]
    assert (entry.kind, entry.title, entry.engine) == ("tts", "Próba przepływu", "edge")
    assert entry.voice == "pl-PL-MarekNeural"
    assert sorted(p.name for p in entry.dir.iterdir()) == [
        "audio.mp3", "meta.json", "peaks.json", "script.txt",
    ]  # fmt: skip
    assert (entry.dir / "script.txt").read_text(encoding="utf-8") == SCRIPT
    assert [line for line, _ in entry.line_starts] == list(UTTERANCE_LINES)
    assert entry.source_path == str(script.resolve())
    assert entry.render_settings == {
        **dataclasses.asdict(RenderSettings()), "engine": "edge", "voice": "pl-PL-MarekNeural",
    }  # fmt: skip
    assert (outcome.report, outcome.upload) == (None, None)
    assert outcome.render.mp3_path == entry.audio_path and entry.audio_path.stat().st_size > 0
    assert outcome.render.peaks_path == entry.dir / "peaks.json"
    assert outcome.render.chapters[0][0] == "Rozdział drugi"
    assert [text for text, _, _ in tts.sent] == [
        "Pierwsza linia tekstu.", "Druga linia.", "Trzecia linia z liczbą 2026.",
    ]  # fmt: skip
    assert _work_dirs() == []
    assert not script.with_suffix(".mp3").exists()  # nothing next to the script


def test_read_with_m4b_and_render_options(script: Path, tts: ToneEngine) -> None:
    render = RenderSettings(engine="edge", voice="pl-PL-ZofiaNeural", rate_pct=-10, m4b=True)
    outcome = _read(script, tts, render=render)
    entry = outcome.entry
    assert entry.m4b_file == "audio.m4b" and (entry.dir / "audio.m4b").stat().st_size > 0
    assert outcome.render.m4b_path == entry.dir / "audio.m4b"
    assert entry.render_settings == dataclasses.asdict(render)
    assert {(voice, rate) for _, voice, rate in tts.sent} == {("pl-PL-ZofiaNeural", -10)}


def test_read_with_verify_stores_the_report(script: Path, tts: ToneEngine, stt: ScriptEcho) -> None:
    outcome = _read(script, tts, verify=True, stt=stt)
    assert outcome.report is not None and outcome.report.match_pct == 100.0
    entry = outcome.entry
    assert entry.verify_match_pct == 100.0
    stored = json.loads((entry.dir / "verify.json").read_text(encoding="utf-8"))
    assert stored == {"match_pct": 100.0, "diffs": []}
    assert stt.calls == [entry.audio_path]


def test_read_uploads_after_verify(
    script: Path, tts: ToneEngine, stt: ScriptEcho, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, bool]] = []

    def fake_upload(entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        seen.append((entry.id, (entry.dir / "verify.json").exists()))
        return sync.SyncResult(entry.id, f"{remote}:{path}/{entry.id}", transferred=6)

    monkeypatch.setattr(sync, "upload", fake_upload)
    settings = Settings(sync=SyncSettings(remote="chmura", auto=True))
    outcome = _read(script, tts, settings=settings, verify=True, stt=stt)
    assert seen == [(outcome.entry.id, True)]
    assert outcome.upload is not None and outcome.upload.ok
    assert outcome.entry.sync_status == "synced"


@pytest.mark.parametrize("cancel_after", [1, 3])
def test_cancel_during_render_leaves_nothing(
    script: Path, tts: ToneEngine, cancel_after: int
) -> None:
    ctx = _ctx(cancel_after)
    with pytest.raises(JobCancelled):
        flows.read_to_library(script, RenderSettings(), Settings(), ctx, tts_engine=tts)
    assert Library.open().entries() == []
    assert list(Library.open().root.iterdir()) == []
    assert _work_dirs() == []


def test_progress_is_spread_over_the_steps(script: Path, tts: ToneEngine, stt: ScriptEcho) -> None:
    ctx = Ctx()
    flows.read_to_library(
        script, RenderSettings(), Settings(), ctx, verify=True, stt=stt, tts_engine=tts
    )  # type: ignore[arg-type]
    messages = [message for _, message in ctx.reports]
    split = messages.index("słucham")
    render = [progress for progress, _ in ctx.reports[:split]]
    assert render == sorted(render) and 0.0 <= render[0] and render[-1] <= flows._RENDER_SHARE
    assert ctx.reports[split][0] == pytest.approx(
        flows._RENDER_SHARE + (1 - flows._RENDER_SHARE) / 2
    )


def test_verify_entry_reports_and_stores(script: Path, tts: ToneEngine) -> None:
    entry = _read(script, tts).entry
    with Library.open() as lib:
        lib.set_sync_status(entry.id, "synced")
        report = flows.verify_entry(
            lib, entry.id, Settings(), _ctx(), stt=ScriptEcho(script, {"linia.": "lina"})
        )
        assert [(d.op, d.line_no, d.script_words, d.heard_words) for d in report.diffs] == [
            ("changed", 6, ("linia.",), ("lina",)),
        ]
        updated = lib.get(entry.id)
    assert updated.verify_match_pct == report.match_pct < 100
    assert updated.sync_status == "pending"
    stored = json.loads((entry.dir / "verify.json").read_text(encoding="utf-8"))
    assert stored["diffs"][0]["heard_words"] == ["lina"]


def test_verify_entry_needs_a_script(tmp_path: Path, stt: ScriptEcho) -> None:
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"x")
    with Library.open() as lib:
        entry = lib.add_entry("transcript", "a", audio, duration_s=1.0, engine="whisper")
        with pytest.raises(ValueError, match="has no script"):
            flows.verify_entry(lib, entry.id, Settings(), _ctx(), stt=stt)


def test_regenerate_one_line_hits_the_cache(script: Path, tts: ToneEngine, stt: ScriptEcho) -> None:
    entry = _read(script, tts).entry
    before = (entry.audio_path.read_bytes(), (entry.dir / "meta.json").read_bytes())
    tts.sent.clear()
    with Library.open() as lib:
        outcome = flows.regenerate(
            lib, entry.id, [6], Settings(), _ctx(), replace=False, stt=stt, tts_engine=tts
        )
        assert lib.get(entry.id) == entry
    assert [text for text, _, _ in tts.sent] == ["Druga linia."]
    assert (outcome.render.synthesized_lines, outcome.render.cached_lines) == (1, 2)
    assert outcome.replaced is False and outcome.upload is None
    assert outcome.report.match_pct == 100.0
    assert (entry.audio_path.read_bytes(), (entry.dir / "meta.json").read_bytes()) == before
    assert not (entry.dir / "verify.json").exists()
    assert _work_dirs() == []


def test_regenerate_with_replace_swaps_the_audio(
    script: Path, tts: ToneEngine, stt: ScriptEcho, monkeypatch: pytest.MonkeyPatch
) -> None:
    uploads: list[str] = []

    def fake_upload(entry: Entry, remote: str, path: str, ctx: object, **kwargs: object):
        uploads.append(entry.id)
        return sync.SyncResult(entry.id, f"{remote}:{path}/{entry.id}", transferred=3)

    monkeypatch.setattr(sync, "upload", fake_upload)
    settings = Settings(sync=SyncSettings(remote="chmura", auto=True))
    entry = _read(script, tts, settings=settings, render=RenderSettings(m4b=True)).entry
    old_audio = entry.audio_path.read_bytes()
    tts.sent.clear()
    with Library.open() as lib:
        outcome = flows.regenerate(
            lib, entry.id, {7}, settings, _ctx(), replace=True, stt=stt, tts_engine=tts
        )
    assert len(tts.sent) == 1 and tts.sent[0][0] == "Trzecia linia z liczbą 2026."
    assert outcome.replaced is True
    updated = outcome.entry
    assert updated.audio_path.read_bytes() != old_audio
    assert updated.m4b_file == "audio.m4b"
    assert updated.verify_match_pct == 100.0 and (updated.dir / "verify.json").exists()
    assert updated.sync_status == "synced" and uploads == [entry.id, entry.id]
    assert outcome.render.mp3_path == updated.audio_path
    assert _work_dirs() == []


def test_regenerate_reuses_the_stored_render_settings(
    script: Path, tts: ToneEngine, stt: ScriptEcho
) -> None:
    render = RenderSettings(engine="edge", voice="pl-PL-ZofiaNeural", rate_pct=15)
    entry = _read(script, tts, render=render).entry
    tts.sent.clear()
    # Defaults changed since the read: a fix must still use the entry's voice and rate.
    config.save(Settings(tts=TTSSettings(rate_pct=-30, lector_voice_edge="pl-PL-MarekNeural")))
    settings = config.load()
    with Library.open() as lib:
        outcome = flows.regenerate(
            lib, entry.id, [4], settings, _ctx(), replace=False, stt=stt, tts_engine=tts
        )
    assert tts.sent == [("Pierwsza linia tekstu.", "pl-PL-ZofiaNeural", 15)]
    assert outcome.render.cached_lines == 2


@pytest.mark.parametrize(
    ("lines", "message"),
    [([1, 5, 6], "not utterance lines in the script: 1, 5"), ([], "no lines")],
)
def test_regenerate_rejects_bad_lines(
    script: Path, tts: ToneEngine, stt: ScriptEcho, lines: list[int], message: str
) -> None:
    entry = _read(script, tts).entry
    tts.sent.clear()
    with Library.open() as lib, pytest.raises(ValueError, match=message):
        flows.regenerate(
            lib, entry.id, lines, Settings(), _ctx(), replace=True, stt=stt, tts_engine=tts
        )
    assert tts.sent == []


def test_regenerate_cancel_keeps_the_entry(script: Path, tts: ToneEngine, stt: ScriptEcho) -> None:
    entry = _read(script, tts).entry
    with Library.open() as lib, pytest.raises(JobCancelled):
        flows.regenerate(
            lib, entry.id, [4], Settings(), _ctx(2), replace=True, stt=stt, tts_engine=tts
        )
    with Library.open() as lib:
        assert lib.get(entry.id) == entry
    assert _work_dirs() == []


def _entry_files(entry: Entry) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(entry.dir.iterdir())}


def test_candidate_render_then_accept(
    script: Path, tts: ToneEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    entry = _read(script, tts).entry
    old_audio = entry.audio_path.read_bytes()
    tts.sent.clear()
    stt = ScriptEcho(script, {"linia.": "lina"})
    with Library.open() as lib:
        candidate = flows.render_candidate(
            lib, entry.id, [6], Settings(), _ctx(), stt=stt, tts_engine=tts
        )
        assert lib.get(entry.id) == entry  # nothing changes before accept
        assert candidate.dir.parent == AppPaths.from_env().cache_dir / flows.CANDIDATES_DIR
        assert candidate.render.mp3_path.parent == candidate.dir
        assert (candidate.entry_id, candidate.lines) == (entry.id, (6,))
        assert [(d.op, d.line_no) for d in candidate.report.diffs] == [("changed", 6)]
        assert [text for text, _, _ in tts.sent] == ["Druga linia."]
        uploads: list[str] = []
        monkeypatch.setattr(sync, "auto_upload", lambda lib, eid, s: uploads.append(eid))
        outcome = flows.accept_candidate(lib, candidate, Settings())
    updated = outcome.entry
    assert outcome.replaced and updated.audio_path.read_bytes() != old_audio
    assert updated.verify_match_pct == candidate.report.match_pct
    stored = json.loads((updated.dir / "verify.json").read_text(encoding="utf-8"))
    assert stored["diffs"][0]["line_no"] == 6
    assert uploads == [entry.id]
    assert not candidate.dir.exists()


def test_candidate_discard_leaves_the_entry_byte_identical(
    script: Path, tts: ToneEngine, stt: ScriptEcho
) -> None:
    entry = _read(script, tts).entry
    before = _entry_files(entry)
    with Library.open() as lib:
        candidate = flows.render_candidate(
            lib, entry.id, [4, 7], Settings(), _ctx(), stt=stt, tts_engine=tts
        )
        flows.discard_candidate(candidate)
        assert lib.get(entry.id) == entry
    assert not candidate.dir.exists()
    assert _entry_files(entry) == before


def test_candidate_cancel_leaves_no_folder(script: Path, tts: ToneEngine, stt: ScriptEcho):
    entry = _read(script, tts).entry
    with Library.open() as lib, pytest.raises(JobCancelled):
        flows.render_candidate(lib, entry.id, [4], Settings(), _ctx(2), stt=stt, tts_engine=tts)
    root = AppPaths.from_env().cache_dir / flows.CANDIDATES_DIR
    assert list(root.iterdir()) == []


def test_accept_after_the_entry_was_removed_cleans_up(
    script: Path, tts: ToneEngine, stt: ScriptEcho
) -> None:
    entry = _read(script, tts).entry
    with Library.open() as lib:
        candidate = flows.render_candidate(
            lib, entry.id, [4], Settings(), _ctx(), stt=stt, tts_engine=tts
        )
        lib.remove(entry.id)
        with pytest.raises(library.EntryNotFound):
            flows.accept_candidate(lib, candidate, Settings())
    assert not candidate.dir.exists()


def test_entry_without_stored_settings_falls_back_to_defaults(script: Path, tts: ToneEngine):
    entry = dataclasses.replace(_read(script, tts).entry, render_settings=None)
    settings = Settings(tts=TTSSettings(rate_pct=5))
    assert flows._stored_render_settings(entry, settings) == RenderSettings(
        engine="edge", rate_pct=5
    )
    unknown = dataclasses.replace(entry, render_settings={"engine": "piper", "future": 1})
    assert flows._stored_render_settings(unknown, settings) == RenderSettings(engine="piper")


def test_regenerate_keeps_the_voice_after_the_default_changes(
    script: Path, tts: ToneEngine, stt: ScriptEcho
) -> None:
    entry = _read(script, tts).entry  # no --voice: the default lector voice (Marek) reads it
    tts.sent.clear()
    config.save(Settings(tts=TTSSettings(lector_voice_edge="pl-PL-ZofiaNeural")))
    with Library.open() as lib:
        outcome = flows.regenerate(
            lib, entry.id, [6], config.load(), _ctx(), replace=False, stt=stt, tts_engine=tts
        )
    assert tts.sent == [("Druga linia.", "pl-PL-MarekNeural", 0)]
    assert outcome.render.cached_lines == 2


def test_two_voice_render_keeps_the_voices_mapping(tmp_path: Path, tts: ToneEngine) -> None:
    script = tmp_path / "podcast.txt"
    script.write_text(
        "# TYTUL: Rozmowa\n# TRYB: podcast\n# GLOSY: A=zenski, B=meski\n\nA: Cześć.\nB: Hej.\n",
        encoding="utf-8",
    )
    entry = _read(script, tts).entry
    assert entry.voice == "pl-PL-ZofiaNeural, pl-PL-MarekNeural"
    assert entry.render_settings is not None and entry.render_settings["voice"] == ""


def test_read_forwards_structured_progress(script: Path, tts: ToneEngine) -> None:
    ctx = Ctx()
    flows.read_to_library(script, RenderSettings(), Settings(), ctx, tts_engine=tts)  # type: ignore[arg-type]
    lines = [d for d in ctx.data if "phase" not in d]
    total = lines[0]["lines"]
    assert [d["line"] for d in lines] == list(range(1, total + 1))
    assert {"phase": "encoding", "line": total, "lines": total, "cached": 0} in ctx.data
    assert ctx.data[-1] == {"phase": "waveform"}


def test_context_without_data_parameter_still_works(script: Path, tts: ToneEngine) -> None:
    reports: list[tuple[float, str | None]] = []

    class OldCtx:
        job_id = "old"
        cancelled = False

        def check(self) -> None:
            return None

        def report(self, progress: float, message: str | None = None) -> None:
            reports.append((progress, message))

    flows.read_to_library(script, RenderSettings(), Settings(), OldCtx(), tts_engine=tts)  # type: ignore[arg-type]
    assert reports and reports[-1][1] == "waveform"
