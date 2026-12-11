"""ffmpeg/ffprobe wrapper: decode, exact-silence concatenation, loudnorm, MP3/M4B, peaks.

Lines are decoded to raw PCM and concatenated in Python, so every silence and
chapter offset is an exact number of samples. ffmpeg only runs as a
subprocess with an argv list.
"""

from __future__ import annotations

import array
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"
SAMPLE_RATE = 24_000
SAMPLE_WIDTH = 2  # s16le
PEAK_BUCKETS = 1000
PEAKS_FORMAT_VERSION = 1
# Peaks only feed a waveform drawing, so a low decode rate is plenty and fast.
_PEAKS_RATE = 8_000
# EBU R128 targets common for spoken-word podcasts.
LOUDNESS_I = -16.0
LOUDNESS_TP = -1.5
LOUDNESS_LRA = 11.0
MP3_BITRATE = "64k"
AAC_BITRATE = "64k"
_PCM_INPUT = ["-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1"]
_STDERR_TAIL = 800


class AudioError(RuntimeError):
    """ffmpeg or ffprobe failed or is missing."""


def _run(argv: Sequence[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        proc = subprocess.run(list(argv), capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise AudioError(f"{argv[0]} not found; install ffmpeg (e.g. apt install ffmpeg)") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip()[-_STDERR_TAIL:]
        raise AudioError(f"{argv[0]} exited with {proc.returncode}: {tail}")
    return proc


def _ffmpeg(*args: str) -> subprocess.CompletedProcess[bytes]:
    return _run([FFMPEG, "-hide_banner", "-nostdin", "-y", *args])


def samples_for(seconds: float) -> int:
    """Returns the number of samples closest to ``seconds`` at ``SAMPLE_RATE``."""
    return round(seconds * SAMPLE_RATE)


def decode_pcm(path: Path) -> bytes:
    """Decodes any audio file to PCM s16le mono at ``SAMPLE_RATE``.

    Raises:
        AudioError: If ffmpeg fails or the file holds no audio.
    """
    proc = _ffmpeg("-v", "error", "-i", str(path), *_PCM_INPUT, "-")
    if not proc.stdout:
        raise AudioError(f"{path.name}: no audio decoded")
    return proc.stdout


class PcmWriter:
    """Streams PCM segments and exact silences into one raw file.

    Use as a context manager; ``position_s`` is the start time of whatever is
    added next, which is how line and chapter offsets are recorded.
    """

    def __init__(self, path: Path) -> None:
        """Opens ``path`` for writing (truncates it)."""
        self.path = path
        self.samples = 0
        self._file: BinaryIO = path.open("wb")

    @property
    def position_s(self) -> float:
        """Current length in seconds."""
        return self.samples / SAMPLE_RATE

    def add(self, pcm: bytes) -> float:
        """Appends PCM (s16le mono at ``SAMPLE_RATE``).

        Returns:
            The start time of the appended audio in seconds.
        """
        start = self.position_s
        # A stray odd byte would shift every later sample by half a sample.
        usable = len(pcm) - len(pcm) % SAMPLE_WIDTH
        self._file.write(pcm[:usable])
        self.samples += usable // SAMPLE_WIDTH
        return start

    def add_silence(self, seconds: float) -> None:
        """Appends exactly ``samples_for(seconds)`` zero samples."""
        count = samples_for(seconds)
        if count > 0:
            self._file.write(bytes(count * SAMPLE_WIDTH))
            self.samples += count

    def close(self) -> None:
        """Flushes and closes the file."""
        self._file.close()

    def __enter__(self) -> PcmWriter:
        """Returns the writer."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Closes the file."""
        self.close()


def _escape_meta(value: str) -> str:
    for char in ("\\", "=", ";", "#", "\n"):
        value = value.replace(char, "\\" + char)
    return value


def ffmetadata(title: str, chapters: Sequence[tuple[str, float]], duration_s: float) -> str:
    """Builds an ffmetadata document with the title and chapter marks.

    Each chapter ends where the next begins; the last ends at ``duration_s``.
    Times use a millisecond timebase, the resolution of ID3 CHAP frames.

    Args:
        title: Recording title.
        chapters: ``(title, start_s)`` pairs in order.
        duration_s: Total length.

    Returns:
        The file content.
    """
    lines = [";FFMETADATA1", f"title={_escape_meta(title)}"]
    end_ms = round(duration_s * 1000)
    for index, (name, start_s) in enumerate(chapters):
        start_ms = round(start_s * 1000)
        next_ms = round(chapters[index + 1][1] * 1000) if index + 1 < len(chapters) else end_ms
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start_ms}",
                  f"END={max(next_ms, start_ms)}", f"title={_escape_meta(name)}"]  # fmt: skip
    return "\n".join(lines) + "\n"


def _loudnorm_args(measured: dict[str, str] | None) -> str:
    base = f"loudnorm=I={LOUDNESS_I}:TP={LOUDNESS_TP}:LRA={LOUDNESS_LRA}"
    if measured is None:
        return base + ":print_format=json"
    return (
        f"{base}:measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
        f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
        f":offset={measured['target_offset']}:linear=true"
    )


def measure_loudness(pcm_path: Path) -> dict[str, str] | None:
    """Runs the first loudnorm pass over raw PCM.

    Returns:
        loudnorm's JSON stats, or None when the input is silent or the
        stats are not finite (then the audio is encoded without normalizing).
    """
    proc = _ffmpeg(*_PCM_INPUT, "-i", str(pcm_path), "-af", _loudnorm_args(None), "-f", "null", "-")
    stderr = proc.stderr.decode(errors="replace")
    start, end = stderr.rfind("{"), stderr.rfind("}")
    if start < 0 or end < start:
        return None
    stats: dict[str, str] = json.loads(stderr[start : end + 1])
    keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    try:
        if not all(math.isfinite(float(stats[key])) for key in keys):
            return None
    except (KeyError, ValueError):
        return None
    return stats


def encode(
    pcm_path: Path,
    mp3_path: Path,
    *,
    title: str,
    chapters: Sequence[tuple[str, float]],
    m4b_path: Path | None = None,
) -> None:
    """Normalizes raw PCM (two-pass loudnorm) and writes the MP3 and optional M4B.

    The MP3 gets ID3v2.3 tags with the title and CHAP/CTOC frames; the M4B
    gets AAC audio and MP4 chapters from the same metadata.

    Args:
        pcm_path: Raw s16le mono PCM at ``SAMPLE_RATE``.
        mp3_path: MP3 to write.
        title: ID3 title.
        chapters: ``(title, start_s)`` pairs.
        m4b_path: Optional M4B to write.

    Raises:
        AudioError: If ffmpeg fails.
    """
    duration_s = pcm_path.stat().st_size / SAMPLE_WIDTH / SAMPLE_RATE
    measured = measure_loudness(pcm_path)
    with tempfile.TemporaryDirectory(prefix="notecast-enc-", dir=mp3_path.parent) as tmp:
        work = Path(tmp)
        meta = work / "meta.txt"
        meta.write_text(ffmetadata(title, chapters, duration_s), encoding="utf-8")
        normalized = work / "normalized.wav"
        filters = ["-af", _loudnorm_args(measured)] if measured else []
        # loudnorm resamples to 192 kHz internally; -ar brings it back.
        _ffmpeg(*_PCM_INPUT, "-i", str(pcm_path), *filters, "-ar", str(SAMPLE_RATE),
                "-c:a", "pcm_s16le", str(normalized))  # fmt: skip
        tags = ["-i", str(meta), "-map", "0:a", "-map_metadata", "1", "-map_chapters", "1"]
        _ffmpeg("-i", str(normalized), *tags, "-c:a", "libmp3lame", "-b:a", MP3_BITRATE,
                "-id3v2_version", "3", "-write_id3v1", "0", "-f", "mp3", str(mp3_path))  # fmt: skip
        if m4b_path is not None:
            # MP4 chapter tracks always start at 0, which would pull the first mark
            # back to 0; a leading title chapter keeps the real marks in place.
            m4b_chapters = list(chapters)
            if m4b_chapters and m4b_chapters[0][1] > 0:
                m4b_chapters.insert(0, (title, 0.0))
            meta.write_text(ffmetadata(title, m4b_chapters, duration_s), encoding="utf-8")
            _ffmpeg("-i", str(normalized), *tags, "-c:a", "aac", "-b:a", AAC_BITRATE,
                    "-f", "ipod", str(m4b_path))  # fmt: skip


def duration(path: Path) -> float:
    """Returns the duration of a media file in seconds, via ffprobe.

    Raises:
        AudioError: If ffprobe fails or reports no duration.
    """
    proc = _run([FFPROBE, "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(path)])  # fmt: skip
    try:
        return float(proc.stdout.decode().strip())
    except ValueError as exc:
        raise AudioError(f"{path.name}: ffprobe reported no duration") from exc


def has_video(path: Path) -> bool:
    """Returns whether a media file has a video stream (attached cover pictures do not count).

    Raises:
        AudioError: If ffprobe fails, e.g. on a file it cannot read.
    """
    proc = _run([FFPROBE, "-v", "error", "-select_streams", "v",
                 "-show_entries", "stream=index:stream_disposition=attached_pic",
                 "-of", "json", str(path)])  # fmt: skip
    try:
        streams = json.loads(proc.stdout.decode(errors="replace")).get("streams", [])
    except json.JSONDecodeError as exc:
        raise AudioError(f"{path.name}: ffprobe output is not JSON") from exc
    return any(not stream.get("disposition", {}).get("attached_pic") for stream in streams)


def extract_audio(src: Path, dst: Path) -> Path:
    """Writes the first audio track of ``src`` as an MP3 (mono, the TTS bitrate), without video.

    Args:
        src: Any media file with an audio track.
        dst: MP3 to write; overwritten if it exists.

    Returns:
        ``dst``.

    Raises:
        AudioError: If ffmpeg fails or ``src`` has no audio track.
    """
    _ffmpeg("-v", "error", "-i", str(src), "-map", "0:a:0", "-vn", "-sn", "-dn",
            "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "libmp3lame", "-b:a", MP3_BITRATE,
            "-f", "mp3", str(dst))  # fmt: skip
    return dst


def _peak_samples(path: Path) -> array.array[int]:
    proc = _ffmpeg("-v", "error", "-i", str(path), "-f", "s16le", "-ac", "1",
                   "-ar", str(_PEAKS_RATE), "-")  # fmt: skip
    samples = array.array("h")
    samples.frombytes(proc.stdout[: len(proc.stdout) - len(proc.stdout) % SAMPLE_WIDTH])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def _bucket_peaks(samples: array.array[int], buckets: int) -> list[float]:
    if buckets <= 0:
        raise ValueError("buckets must be positive")
    total = len(samples)
    result: list[float] = []
    for index in range(buckets):
        chunk = samples[index * total // buckets : (index + 1) * total // buckets]
        peak = max(max(chunk), -min(chunk)) if chunk else 0
        result.append(round(min(peak / 32768, 1.0), 4))
    return result


def peaks(path: Path, buckets: int = PEAK_BUCKETS) -> list[float]:
    """Computes waveform peaks: the max absolute amplitude per time bucket.

    Args:
        path: Any audio file.
        buckets: Number of values to return.

    Returns:
        ``buckets`` floats in 0–1 (full scale), rounded to 4 decimals.

    Raises:
        AudioError: If ffmpeg fails.
        ValueError: If ``buckets`` is not positive.
    """
    if buckets <= 0:
        raise ValueError("buckets must be positive")
    return _bucket_peaks(_peak_samples(path), buckets)


def write_peaks(audio_path: Path, out_path: Path, buckets: int = PEAK_BUCKETS) -> Path:
    """Writes ``peaks.json``: ``{"version", "buckets", "duration_s", "peaks"}``.

    The duration comes from the decoded samples, not the container, so it
    matches the rendered length without the MP3 encoder delay.

    Returns:
        ``out_path``.
    """
    samples = _peak_samples(audio_path)
    data = {
        "version": PEAKS_FORMAT_VERSION,
        "buckets": buckets,
        "duration_s": round(len(samples) / _PEAKS_RATE, 3),
        "peaks": _bucket_peaks(samples, buckets),
    }
    out_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return out_path
