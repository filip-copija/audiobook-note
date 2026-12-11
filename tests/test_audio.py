import json
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from notecast import audio
from notecast.jobs import JobCancelled

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

RATE = audio.SAMPLE_RATE
samples = audio.samples_for


def _tone(path: Path, seconds: float, rate: int = RATE, freq: int = 440) -> Path:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", f"sine=frequency={freq}:duration={seconds}:sample_rate={rate}",
         "-ac", "1", str(path)],
        check=True,
    )  # fmt: skip
    return path


def _probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-show_format", "-of", "json", str(path)],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)


def test_decode_gives_exact_sample_count(tmp_path: Path) -> None:
    pcm = audio.decode_pcm(_tone(tmp_path / "a.wav", 0.5))
    assert len(pcm) == 12_000 * audio.SAMPLE_WIDTH


def test_decode_resamples_other_rates(tmp_path: Path) -> None:
    pcm = audio.decode_pcm(_tone(tmp_path / "a.mp3", 0.5, rate=22_050))
    assert abs(len(pcm) / audio.SAMPLE_WIDTH - 12_000) < 0.02 * RATE


def test_decode_rejects_garbage(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(audio.AudioError):
        audio.decode_pcm(bad)


def test_missing_ffmpeg_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio, "FFMPEG", "ffmpeg-does-not-exist")
    with pytest.raises(audio.AudioError, match="install ffmpeg"):
        audio.decode_pcm(tmp_path / "x.wav")


def test_silences_are_sample_accurate(tmp_path: Path) -> None:
    tone = audio.decode_pcm(_tone(tmp_path / "a.wav", 0.5))
    raw = tmp_path / "out.pcm"
    with audio.PcmWriter(raw) as writer:
        assert writer.add(tone) == 0.0
        writer.add_silence(0.6)
        second = writer.add(tone)
        writer.add_silence(1.5)
        third = writer.add(tone + b"\x01")  # an odd trailing byte is dropped
    assert second == (12_000 + 14_400) / RATE
    assert third == (2 * 12_000 + 14_400 + 36_000) / RATE
    data = raw.read_bytes()
    assert len(data) == (3 * 12_000 + 14_400 + 36_000) * audio.SAMPLE_WIDTH
    gap = data[12_000 * 2 : (12_000 + 14_400) * 2]
    assert gap == bytes(len(gap))
    assert data[(12_000 + 14_400) * 2 :][: len(tone)] == tone


def test_ffmetadata_escapes_and_chains_chapter_ends() -> None:
    text = audio.ffmetadata("A=B; #1\\", [("Wstęp", 0.0), ("Dalej", 1.2345)], 3.0)
    assert text.startswith(";FFMETADATA1\ntitle=A\\=B\\; \\#1\\\\\n")
    assert "START=0\nEND=1234\ntitle=Wstęp" in text  # round(1234.5) is banker's 1234
    assert "START=1234\nEND=3000\ntitle=Dalej" in text


def _render(tmp_path: Path, m4b: bool = False) -> tuple[Path, Path | None, list[tuple[str, float]]]:
    tone = audio.decode_pcm(_tone(tmp_path / "a.wav", 1.0))
    raw = tmp_path / "out.pcm"
    chapters: list[tuple[str, float]] = []
    with audio.PcmWriter(raw) as writer:
        writer.add(tone)
        writer.add_silence(1.5)
        chapters.append(("RSA i krzywe eliptyczne", writer.position_s))
        writer.add(tone)
        writer.add_silence(0.6)
        chapters.append(("Dwa; =#", writer.position_s))
        writer.add(tone)
    mp3 = tmp_path / "out.mp3"
    m4b_path = tmp_path / "out.m4b" if m4b else None
    audio.encode(raw, mp3, title="Przykład – tytuł", chapters=chapters, m4b_path=m4b_path)
    return mp3, m4b_path, chapters


def test_mp3_has_title_and_chapters(tmp_path: Path) -> None:
    mp3, _, chapters = _render(tmp_path)
    assert mp3.read_bytes()[:4] == b"ID3\x03"  # ID3v2.3
    probe = _probe(mp3)
    assert probe["format"]["tags"]["title"] == "Przykład – tytuł"
    got = [(c["tags"]["title"], float(c["start_time"])) for c in probe["chapters"]]
    assert got == [(title, round(start, 3)) for title, start in chapters]
    assert chapters[0][1] == 2.5
    # Gapless decode gives back exactly the rendered samples; ffprobe's container
    # duration also counts the encoder delay.
    assert len(audio.decode_pcm(mp3)) == samples(5.1) * audio.SAMPLE_WIDTH
    assert abs(audio.duration(mp3) - 5.1) < 0.1
    assert not list(tmp_path.glob("notecast-enc-*"))


def test_m4b_has_chapters(tmp_path: Path) -> None:
    _, m4b, chapters = _render(tmp_path, m4b=True)
    assert m4b is not None
    probe = _probe(m4b)
    got = [(c["tags"]["title"], float(c["start_time"])) for c in probe["chapters"]]
    assert got == [("Przykład – tytuł", 0.0), *((t, round(s, 3)) for t, s in chapters)]


def test_loudness_is_normalized(tmp_path: Path) -> None:
    mp3, _, _ = _render(tmp_path)
    raw = tmp_path / "check.pcm"
    raw.write_bytes(audio.decode_pcm(mp3))
    stats = audio.measure_loudness(raw)
    assert stats is not None
    assert abs(float(stats["input_i"]) - audio.LOUDNESS_I) < 2.0


def test_silent_input_skips_loudnorm(tmp_path: Path) -> None:
    raw = tmp_path / "silence.pcm"
    with audio.PcmWriter(raw) as writer:
        writer.add_silence(1.0)
    assert audio.measure_loudness(raw) is None
    mp3 = tmp_path / "s.mp3"
    audio.encode(raw, mp3, title="Cisza", chapters=[])
    assert len(audio.decode_pcm(mp3)) == samples(1.0) * audio.SAMPLE_WIDTH


def test_peaks_json(tmp_path: Path) -> None:
    raw = tmp_path / "p.pcm"
    tone = audio.decode_pcm(_tone(tmp_path / "a.wav", 1.0))
    with audio.PcmWriter(raw) as writer:
        writer.add_silence(1.0)
        writer.add(tone)
    wav = tmp_path / "p.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
         "-i", str(raw), str(wav)],
        check=True,
    )  # fmt: skip
    out = audio.write_peaks(wav, tmp_path / "peaks.json")
    data = json.loads(out.read_text())
    assert data["buckets"] == audio.PEAK_BUCKETS == len(data["peaks"])
    assert all(0.0 <= value <= 1.0 for value in data["peaks"])
    assert max(data["peaks"][: audio.PEAK_BUCKETS // 2 - 5]) == 0.0
    assert max(data["peaks"][audio.PEAK_BUCKETS // 2 + 5 :]) > 0.1
    assert abs(data["duration_s"] - 2.0) < 0.01


def test_peaks_more_buckets_than_samples(tmp_path: Path) -> None:
    values = audio.peaks(_tone(tmp_path / "a.wav", 0.01), buckets=500)
    assert len(values) == 500
    with pytest.raises(ValueError):
        audio.peaks(tmp_path / "a.wav", buckets=0)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def _video(path: Path, with_audio: bool = True) -> Path:
    sources = ["-f", "lavfi", "-i", "testsrc=d=1:s=64x48:r=10"]
    if with_audio:
        sources += ["-f", "lavfi", "-i", "sine=d=1", "-shortest", "-c:a", "aac"]
    _ffmpeg(*sources, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path))
    return path


def _streams(path: Path) -> list[dict]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
    ).stdout
    return json.loads(out)["streams"]


def test_has_video(tmp_path: Path) -> None:
    assert audio.has_video(_video(tmp_path / "v.mp4")) is True
    mp3 = _tone(tmp_path / "a.mp3", 1.0)
    assert audio.has_video(mp3) is False
    cover = tmp_path / "c.png"
    _ffmpeg("-f", "lavfi", "-i", "color=c=red:s=16x16", "-frames:v", "1", str(cover))
    with_cover = tmp_path / "okladka.mp3"
    _ffmpeg("-i", str(mp3), "-i", str(cover), "-map", "0", "-map", "1", "-c", "copy",
            "-disposition:v", "attached_pic", "-id3v2_version", "3", str(with_cover))  # fmt: skip
    assert [s["codec_type"] for s in _streams(with_cover)] == ["audio", "video"]
    assert audio.has_video(with_cover) is False  # a cover picture is not a video
    bad = tmp_path / "zly.mp4"
    bad.write_bytes(b"not media")
    with pytest.raises(audio.AudioError):
        audio.has_video(bad)


def test_extract_audio(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    out = audio.extract_audio(_video(tmp_path / "v.mkv"), tmp_path / "out" / "a.mp3")
    assert out == tmp_path / "out" / "a.mp3"
    [stream] = _streams(out)
    assert (stream["codec_type"], stream["codec_name"], stream["channels"]) == ("audio", "mp3", 1)
    assert int(stream["sample_rate"]) == audio.SAMPLE_RATE
    assert audio.duration(out) == pytest.approx(1.0, abs=0.2)  # MP3 encoder padding
    with pytest.raises(audio.AudioError):
        audio.extract_audio(_video(tmp_path / "cisza.mp4", with_audio=False), tmp_path / "x.mp3")


def _cancel_after(seconds: float) -> Callable[[], bool]:
    deadline = time.monotonic() + seconds
    return lambda: time.monotonic() >= deadline


def test_cancel_stops_a_long_ffmpeg_run_and_removes_its_output(tmp_path: Path) -> None:
    out = tmp_path / "long.mp3"
    started = time.monotonic()
    with pytest.raises(JobCancelled):
        audio._ffmpeg(
            "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "600",
            "-c:a", "libmp3lame", "-b:a", "64k", str(out),
            cancelled=_cancel_after(0.3), partial=[out],
        )  # fmt: skip
    assert time.monotonic() - started < 1.3  # cancel requested at 0.3 s, honoured within 1 s
    assert not out.exists()


def test_cancel_during_encode_leaves_no_mp3_or_m4b(tmp_path: Path) -> None:
    pcm = tmp_path / "all.pcm"
    pcm.write_bytes(bytes(audio.samples_for(600) * audio.SAMPLE_WIDTH))  # 10 min of silence
    mp3, m4b = tmp_path / "out.mp3", tmp_path / "out.m4b"
    started = time.monotonic()
    with pytest.raises(JobCancelled):
        audio.encode(pcm, mp3, title="t", chapters=[], m4b_path=m4b, cancelled=_cancel_after(0.3))
    assert time.monotonic() - started < 1.3
    assert not mp3.exists() and not m4b.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["all.pcm"]  # temp work folder gone too


def test_without_cancel_callback_runs_to_the_end(tmp_path: Path) -> None:
    out = tmp_path / "short.mp3"
    audio._ffmpeg("-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono", "-t", "1", str(out),
                  cancelled=lambda: False)  # fmt: skip
    assert out.stat().st_size > 0
