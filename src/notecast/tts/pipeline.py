"""Render pipeline: script → per-line synthesis (cached) → one MP3 with chapters.

Timeline rules (all silences are exact sample counts):
    * an utterance that directly follows another utterance gets
      ``paragraph_pause_s`` of silence before it;
    * a chapter gets ``chapter_pause_s`` before its mark, unless it is the
      very start of the recording;
    * ``[PAUZA: s]`` adds exactly ``s`` seconds and replaces the paragraph gap.

Every utterance's text goes to the engine unchanged; a line over the length
limit is cut by ``script_parser.split_long`` only at whitespace.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import tempfile
from collections.abc import Collection
from pathlib import Path
from typing import Any

from notecast import audio
from notecast.config import TTSSettings
from notecast.jobs import JobContext
from notecast.script_parser import Chapter, Pause, Script, Utterance, split_long
from notecast.tts import edge
from notecast.tts import piper as _piper  # noqa: F401  # Imported to register the engine.
from notecast.tts.base import RenderResult, RenderSettings, TTSEngine, engine_for
from notecast.tts.cache import LineCache, cache_key
from notecast.tts.voices import voices_for_script

AUTO_ENGINE = "auto"
ONLINE_ENGINE = "edge"
OFFLINE_ENGINE = "piper"
# Share of the progress bar spent on synthesis; the rest is encoding.
_SYNTH_SHARE = 0.85

logger = logging.getLogger(__name__)


def render_settings(tts: TTSSettings, **overrides: Any) -> RenderSettings:
    """Builds ``RenderSettings`` from the saved TTS settings plus overrides.

    Args:
        tts: Saved settings.
        **overrides: ``RenderSettings`` fields to replace; None values are ignored.
    """
    base = RenderSettings(
        engine=tts.engine,
        rate_pct=tts.rate_pct,
        paragraph_pause_s=tts.paragraph_pause_s,
        chapter_pause_s=tts.chapter_pause_s,
        m4b=tts.m4b,
    )
    return dataclasses.replace(base, **{k: v for k, v in overrides.items() if v is not None})


def pick_engine(name: str) -> TTSEngine:
    """Returns the engine for a job; ``auto`` is edge when online, else Piper.

    The choice is made once per job and never changes mid-render, so a
    recording never mixes voices.
    """
    if name == AUTO_ENGINE:
        name = ONLINE_ENGINE if edge.reachable() else OFFLINE_ENGINE
        logger.info("auto engine: picked %s", name)
    return engine_for(name)


def default_peaks_path(mp3_path: Path) -> Path:
    """Returns ``<stem>.peaks.json`` next to the MP3."""
    return mp3_path.with_name(f"{mp3_path.stem}.peaks.json")


@dataclasses.dataclass
class _Counts:
    cached: int = 0
    synthesized: int = 0


class _LineRenderer:
    """Turns one utterance into PCM through the cache or the engine."""

    def __init__(self, engine: TTSEngine, rate_pct: int, cache: LineCache, work_dir: Path) -> None:
        self.engine = engine
        self.rate_pct = rate_pct
        self.cache = cache
        self.work_dir = work_dir
        self.counts = _Counts()

    def pcm(self, utterance: Utterance, voice: str, force: bool) -> list[bytes]:
        synthesized = False
        chunks: list[bytes] = []
        for text in split_long(utterance.text):
            key = cache_key(self.engine.name, voice, self.rate_pct, text)
            pcm = None if force else self.cache.get(key, audio.decode_pcm)
            if pcm is None:
                produced = self.engine.synthesize(text, voice, self.rate_pct, self.work_dir)
                pcm = audio.decode_pcm(self.cache.put(key, produced))
                synthesized = True
            chunks.append(pcm)
        if synthesized:
            self.counts.synthesized += 1
        else:
            self.counts.cached += 1
        return chunks


def render(
    script: Script,
    settings: RenderSettings,
    ctx: JobContext,
    force_lines: Collection[int] = (),
    *,
    out_path: Path,
    tts: TTSSettings | None = None,
    peaks_path: Path | None = None,
    cache: LineCache | None = None,
    engine: TTSEngine | None = None,
) -> RenderResult:
    """Renders a script to an MP3 with ID3 chapters, ``peaks.json`` and optional M4B.

    Outputs are built in a temp folder next to ``out_path`` and renamed into
    place only at the end, so a cancel or failure leaves no partial file.
    Lines synthesized before a failure stay cached, so a rerun resumes.

    Args:
        script: Parsed script.
        settings: Engine, voice override, rate, pauses and M4B flag.
        ctx: Job context for progress and cancellation.
        force_lines: Script line numbers that bypass the cache (re-synthesized).
        out_path: MP3 to write; the M4B gets the same name with ``.m4b``.
        tts: Voice settings used when ``settings.voice`` is empty.
        peaks_path: Where to write the peaks; default ``<stem>.peaks.json``.
        cache: Line cache; default the app cache.
        engine: Engine to use instead of ``settings.engine`` (tests, previews).

    Returns:
        Paths, timings and cache counters of the render.

    Raises:
        JobCancelled: If cancelled; nothing is written to ``out_path``.
        SynthesisError: If the engine fails after its retries.
        EngineUnavailable: If the engine cannot run.
        AudioError: If ffmpeg fails.
    """
    engine = engine or pick_engine(settings.engine)
    voices = voices_for_script(script, engine.name, tts or TTSSettings(), settings.voice or None)
    cache = cache or LineCache.default()
    peaks_path = peaks_path or default_peaks_path(out_path)
    m4b_path = out_path.with_suffix(".m4b") if settings.m4b else None
    forced = set(force_lines)
    utterances = script.utterances
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".notecast-render-", dir=out_path.parent) as tmp:
        work = Path(tmp)
        lines = _LineRenderer(engine, settings.rate_pct, cache, work)
        chapters: list[tuple[str, float]] = []
        line_starts: list[tuple[int, float]] = []
        done = 0
        with audio.PcmWriter(work / "all.pcm") as writer:
            previous: object = None
            for item in script.items:
                ctx.check()
                if isinstance(item, Utterance):
                    ctx.report(
                        _SYNTH_SHARE * done / max(len(utterances), 1),
                        f"line {item.line_no} ({done + 1}/{len(utterances)})",
                        data={
                            "line": done + 1,
                            "lines": len(utterances),
                            "cached": lines.counts.cached,
                        },
                    )
                    chunks = lines.pcm(item, voices[item.speaker], item.line_no in forced)
                    if isinstance(previous, Utterance):
                        writer.add_silence(settings.paragraph_pause_s)
                    line_starts.append((item.line_no, writer.position_s))
                    for pcm in chunks:
                        writer.add(pcm)
                    done += 1
                elif isinstance(item, Chapter):
                    if writer.samples:
                        writer.add_silence(settings.chapter_pause_s)
                    chapters.append((item.title, writer.position_s))
                elif isinstance(item, Pause):
                    writer.add_silence(item.seconds)
                previous = item
            duration_s = writer.position_s

        ctx.check()
        counts = lines.counts
        ctx.report(
            _SYNTH_SHARE,
            "encoding",
            data={"line": done, "lines": len(utterances), "cached": counts.cached,
                  "phase": "encoding"},
        )  # fmt: skip
        tmp_mp3, tmp_m4b, tmp_peaks = work / "out.mp3", work / "out.m4b", work / "peaks.json"
        # A cancel stops the running ffmpeg step too, not only the gaps between steps.
        cancelled = lambda: ctx.cancelled  # noqa: E731
        audio.encode(
            writer.path,
            tmp_mp3,
            title=script.title,
            chapters=chapters,
            m4b_path=tmp_m4b if m4b_path else None,
            cancelled=cancelled,
        )
        ctx.check()
        ctx.report(0.97, "waveform", data={"phase": "waveform"})
        audio.write_peaks(tmp_mp3, tmp_peaks, cancelled=cancelled)
        ctx.check()
        os.replace(tmp_peaks, peaks_path)
        if m4b_path:
            os.replace(tmp_m4b, m4b_path)
        os.replace(tmp_mp3, out_path)

    logger.info(
        "render %s: engine=%s cached=%d synthesized=%d duration=%.1fs",
        out_path.name,
        engine.name,
        counts.cached,
        counts.synthesized,
        duration_s,
    )
    return RenderResult(
        mp3_path=out_path,
        m4b_path=m4b_path,
        peaks_path=peaks_path,
        duration_s=duration_s,
        chapters=tuple(chapters),
        line_starts=tuple(line_starts),
        engine=engine.name,
        voice=", ".join(dict.fromkeys(voices[u.speaker] for u in utterances)),
        cached_lines=counts.cached,
        synthesized_lines=counts.synthesized,
    )
