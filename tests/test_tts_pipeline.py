import array
import json
import math
import shutil
import subprocess
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from notecast import audio
from notecast.jobs import Job, JobContext, JobManager, JobStatus
from notecast.script_parser import Script, Utterance, parse, split_long
from notecast.tts import edge, pipeline
from notecast.tts.base import RenderResult, RenderSettings, TTSEngine
from notecast.tts.cache import LineCache
from notecast.tts.errors import SynthesisError

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SAMPLES_PER_CHAR = 240  # 10 ms of audio per character keeps offsets predictable
LONG = " ".join(f"Zdanie numer {n} ma kilka słów i kończy się kropką." for n in range(12))
SCRIPT = f"""# TYTUL: Próba – nagłówek
# GLOSY: L=zenski

L: Wstęp przed rozdziałem.

[ROZDZIAL: RSA i krzywe eliptyczne]
L: Er-es-a, 256-bitowy klucz.
L: {LONG}

[PAUZA: 1]
L: Ostatnia linia!
"""
SETTINGS = RenderSettings(engine="edge", paragraph_pause_s=0.6, chapter_pause_s=1.5)


class FakeEngine(TTSEngine):
    # Poses as edge so the edge voices from the settings apply; nothing goes online.
    name = "edge"

    def __init__(self, on_call: Callable[[int], None] | None = None) -> None:
        self.sent: list[tuple[str, str, int]] = []
        self.on_call = on_call

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        self.sent.append((text, voice, rate_pct))
        if self.on_call:
            self.on_call(len(self.sent))
        count = SAMPLES_PER_CHAR * len(text)
        samples = array.array(
            "h", (int(8000 * math.sin(2 * math.pi * 440 * i / 24000)) for i in range(count))
        )
        out = out_dir / f"fake-{len(self.sent)}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes(samples.tobytes())
        return out

    def available(self) -> bool:
        return True


def _run(fn: Callable[[JobContext], Any]) -> Job:
    manager = JobManager()
    try:
        return manager.wait(manager.submit("tts", fn), timeout=60)
    finally:
        manager.shutdown()


def _render(
    tmp_path: Path,
    engine: TTSEngine,
    script: Script | None = None,
    settings: RenderSettings = SETTINGS,
    **kwargs: Any,
) -> Job:
    script = script or parse(SCRIPT)
    cache = LineCache(tmp_path / "cache")
    out = tmp_path / "out" / "x.mp3"
    return _run(
        lambda ctx: pipeline.render(
            script, settings, ctx, out_path=out, cache=cache, engine=engine, **kwargs
        )
    )


def _result(job: Job) -> RenderResult:
    assert job.status is JobStatus.DONE, job.error
    assert isinstance(job.result, RenderResult)
    return job.result


def test_texts_sent_are_exactly_the_utterances(tmp_path: Path) -> None:
    engine = FakeEngine()
    result = _result(_render(tmp_path, engine))
    script = parse(SCRIPT)
    sent = [text for text, _, _ in engine.sent]
    assert " ".join(sent).split() == " ".join(u.text for u in script.utterances).split()
    # Every chunk is a verbatim slice of its utterance; the long line was split.
    assert len(sent) > len(script.utterances)
    assert all(any(t in u.text for u in script.utterances) for t in sent)
    assert {voice for _, voice, _ in engine.sent} == {"pl-PL-MarekNeural"}
    assert result.voice == "pl-PL-MarekNeural" and result.engine == "edge"
    assert (result.cached_lines, result.synthesized_lines) == (0, 4)


def test_second_run_is_all_cache_hits(tmp_path: Path) -> None:
    _result(_render(tmp_path, FakeEngine()))
    engine = FakeEngine()
    result = _result(_render(tmp_path, engine))
    assert engine.sent == []
    assert (result.cached_lines, result.synthesized_lines) == (4, 0)


def test_changed_line_resynthesizes_only_that_line(tmp_path: Path) -> None:
    _result(_render(tmp_path, FakeEngine()))
    engine = FakeEngine()
    changed = parse(SCRIPT.replace("Ostatnia linia!", "Ostatnia linia, poprawiona!"))
    result = _result(_render(tmp_path, engine, changed))
    assert [text for text, _, _ in engine.sent] == ["Ostatnia linia, poprawiona!"]
    assert (result.cached_lines, result.synthesized_lines) == (3, 1)


def test_force_lines_bypass_cache(tmp_path: Path) -> None:
    _result(_render(tmp_path, FakeEngine()))
    engine = FakeEngine()
    result = _result(_render(tmp_path, engine, force_lines={7}))
    assert [text for text, _, _ in engine.sent] == ["Er-es-a, 256-bitowy klucz."]
    assert (result.cached_lines, result.synthesized_lines) == (3, 1)


def test_rate_and_voice_override_change_cache_key(tmp_path: Path) -> None:
    _result(_render(tmp_path, FakeEngine()))
    engine = FakeEngine()
    settings = RenderSettings(engine="edge", voice="other", rate_pct=10)
    result = _result(_render(tmp_path, engine, settings=settings))
    assert {(v, r) for _, v, r in engine.sent} == {("other", 10)}
    assert result.synthesized_lines == 4


def _expected_timeline() -> tuple[list[tuple[int, float]], list[tuple[str, float]], float]:
    script = parse(SCRIPT)
    rate = audio.SAMPLE_RATE
    para, chap = round(0.6 * rate), round(1.5 * rate)

    def length(u: Utterance) -> int:
        return sum(SAMPLES_PER_CHAR * len(c) for c in split_long(u.text))

    u1, u2, u3, u4 = script.utterances
    t = length(u1) + chap
    chapter = t
    starts = [(u1.line_no, 0), (u2.line_no, t)]
    t += length(u2) + para
    starts.append((u3.line_no, t))
    t += length(u3) + rate  # [PAUZA: 1] replaces the paragraph gap
    starts.append((u4.line_no, t))
    t += length(u4)
    return (
        [(n, s / rate) for n, s in starts],
        [("RSA i krzywe eliptyczne", chapter / rate)],
        t / rate,
    )


def test_line_starts_and_chapters_match_sample_offsets(tmp_path: Path) -> None:
    result = _result(_render(tmp_path, FakeEngine()))
    starts, chapters, duration = _expected_timeline()
    assert list(result.line_starts) == starts
    assert list(result.chapters) == chapters
    assert result.duration_s == duration
    assert len(audio.decode_pcm(result.mp3_path)) == round(duration * audio.SAMPLE_RATE) * 2

    probe = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json",
             str(result.mp3_path)],
            check=True, capture_output=True,
        ).stdout
    )  # fmt: skip
    assert probe["format"]["tags"]["title"] == "Próba – nagłówek"
    assert [(c["tags"]["title"], float(c["start_time"])) for c in probe["chapters"]] == [
        (title, round(start, 3)) for title, start in chapters
    ]


def test_outputs_peaks_and_m4b(tmp_path: Path) -> None:
    settings = RenderSettings(engine="edge", m4b=True)
    result = _result(_render(tmp_path, FakeEngine(), settings=settings))
    assert result.peaks_path == tmp_path / "out" / "x.peaks.json"
    peaks = json.loads(result.peaks_path.read_text())
    assert len(peaks["peaks"]) == audio.PEAK_BUCKETS
    assert peaks["duration_s"] == pytest.approx(result.duration_s, abs=0.002)
    assert all(0 <= v <= 1 for v in peaks["peaks"])
    assert result.m4b_path == tmp_path / "out" / "x.m4b" and result.m4b_path.exists()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "x.m4b", "x.mp3", "x.peaks.json",
    ]  # fmt: skip


def test_cancel_mid_render_leaves_no_output(tmp_path: Path) -> None:
    manager = JobManager()
    job_id = ""

    def cancel_on_second(call: int) -> None:
        if call == 2:
            manager.cancel(job_id)

    engine = FakeEngine(on_call=cancel_on_second)
    out = tmp_path / "out" / "x.mp3"
    cache = LineCache(tmp_path / "cache")
    script = parse(SCRIPT)
    try:
        job_id = manager.submit(
            "tts",
            lambda ctx: pipeline.render(
                script, SETTINGS, ctx, out_path=out, cache=cache, engine=engine
            ),
        )
        job = manager.wait(job_id, timeout=60)
    finally:
        manager.shutdown()
    assert job.status is JobStatus.CANCELLED
    assert list(out.parent.iterdir()) == []
    # The lines finished before the cancel stay cached, so a rerun resumes.
    assert len(list(cache.root.rglob("*.wav"))) == 2


class RecordingCtx:
    """Collects progress reports; never cancelled."""

    job_id = "rec"
    cancelled = False

    def __init__(self) -> None:
        self.messages: list[str | None] = []
        self.data: list[dict[str, Any]] = []

    def check(self) -> None:
        return None

    def report(
        self, progress: float, message: str | None = None, *, data: dict[str, Any] | None = None
    ) -> None:
        self.messages.append(message)
        self.data.append(data or {})


def _render_recorded(tmp_path: Path, engine: TTSEngine) -> RecordingCtx:
    ctx = RecordingCtx()
    pipeline.render(
        parse(SCRIPT), SETTINGS, ctx,  # type: ignore[arg-type]
        out_path=tmp_path / "out" / "x.mp3", cache=LineCache(tmp_path / "cache"), engine=engine,
    )  # fmt: skip
    return ctx


def test_progress_data_per_line_then_phases(tmp_path: Path) -> None:
    first = _render_recorded(tmp_path, FakeEngine())
    total = len(parse(SCRIPT).utterances)
    per_line = first.data[:total]
    assert per_line == [{"line": n, "lines": total, "cached": 0} for n in range(1, total + 1)]
    assert first.data[total:] == [
        {"line": total, "lines": total, "cached": 0, "phase": "encoding"},
        {"phase": "waveform"},
    ]
    # The CLI progress line reads only the messages; they did not change.
    assert first.messages[0] == "line 4 (1/4)"
    assert first.messages[total:] == ["encoding", "waveform"]

    second = _render_recorded(tmp_path, FakeEngine())
    encoding = second.data[total]
    assert encoding["phase"] == "encoding" and encoding["cached"] == encoding["lines"] == total
    assert [d["cached"] for d in second.data[:total]] == list(range(total))


def test_cancel_during_encoding_stops_ffmpeg_and_leaves_no_output(tmp_path: Path) -> None:
    # Ten one-minute pauses make the encode long enough to cancel in the middle of it.
    script = parse("# TYTUL: Długo\nL: Start.\n" + "[PAUZA: 60]\n" * 10 + "L: Koniec.\n")
    out = tmp_path / "out" / "x.mp3"
    manager = JobManager()
    try:
        job_id = manager.submit(
            "tts",
            lambda ctx: pipeline.render(
                script, SETTINGS, ctx, out_path=out, cache=LineCache(tmp_path / "cache"),
                engine=FakeEngine(),
            ),
        )  # fmt: skip
        deadline = time.monotonic() + 30
        while manager.get(job_id).message != "encoding" and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.2)  # inside the first ffmpeg step
        cancelled_at = time.monotonic()
        manager.cancel(job_id)
        job = manager.wait(job_id, timeout=30)
        latency = time.monotonic() - cancelled_at
    finally:
        manager.shutdown()
    assert job.status is JobStatus.CANCELLED
    assert latency < 1.0
    assert list(out.parent.iterdir()) == []


def test_engine_failure_is_resumable(tmp_path: Path) -> None:
    def fail_third(call: int) -> None:
        if call == 3:
            raise SynthesisError("network down")

    job = _render(tmp_path, FakeEngine(on_call=fail_third))
    assert job.status is JobStatus.FAILED
    assert job.error is not None and job.error.startswith("SynthesisError")
    assert list((tmp_path / "out").iterdir()) == []

    engine = FakeEngine()
    result = _result(_render(tmp_path, engine))
    assert result.synthesized_lines == 2 and result.cached_lines == 2


def test_voice_follows_glosy(tmp_path: Path) -> None:
    engine = FakeEngine()
    script = parse("# TYTUL: T\n# GLOSY: L=meski\nL: Jedno zdanie.\n")
    result = _result(_render(tmp_path, engine, script))
    assert result.voice == "pl-PL-MarekNeural"
    assert result.chapters == () and result.line_starts == ((3, 0.0),)


@pytest.mark.parametrize(("online", "expected"), [(True, "edge"), (False, "piper")])
def test_auto_picks_engine_once(
    monkeypatch: pytest.MonkeyPatch, online: bool, expected: str
) -> None:
    monkeypatch.setattr(edge, "reachable", lambda *_: online)
    assert pipeline.pick_engine("auto").name == expected
    assert pipeline.pick_engine("piper").name == "piper"


def test_render_settings_from_saved_settings() -> None:
    from notecast.config import TTSSettings

    tts = TTSSettings(engine="piper", rate_pct=5, m4b=True)
    settings = pipeline.render_settings(tts, rate_pct=None, voice="v")
    assert settings == RenderSettings(engine="piper", voice="v", rate_pct=5, m4b=True)
