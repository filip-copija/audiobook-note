import dataclasses

import pytest

from notecast import jobs, library
from notecast.stt import base as stt_base
from notecast.tts import base as tts_base


@pytest.mark.parametrize("module", [tts_base, stt_base])
def test_unknown_engine_lists_registered(module, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(module, "_ENGINES", type(module._ENGINES)("X"))
    with pytest.raises(KeyError, match="available: none"):
        module.engine_for("nope")

    sentinel = object()
    module.register_engine("b", lambda: sentinel)
    module.register_engine("a", lambda: sentinel)
    assert module.engine_for("a") is sentinel
    with pytest.raises(KeyError, match="'nope'; available: a, b"):
        module.engine_for("nope")


def test_engines_are_abstract() -> None:
    with pytest.raises(TypeError):
        tts_base.TTSEngine()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        stt_base.STTEngine()  # type: ignore[abstract]


def _field_names(cls: type) -> list[str]:
    return [field.name for field in dataclasses.fields(cls)]


def test_field_lists_match_design() -> None:
    assert _field_names(tts_base.RenderSettings) == [
        "engine", "voice", "rate_pct", "paragraph_pause_s", "chapter_pause_s", "m4b",
    ]  # fmt: skip
    assert _field_names(tts_base.RenderResult) == [
        "mp3_path", "m4b_path", "peaks_path", "duration_s", "chapters", "line_starts",
        "engine", "voice", "cached_lines", "synthesized_lines",
    ]  # fmt: skip
    assert _field_names(stt_base.Transcript) == ["segments", "language", "engine", "model"]
    assert _field_names(stt_base.Segment) == ["start_s", "end_s", "text", "words"]
    assert _field_names(stt_base.Word) == ["start_s", "end_s", "word"]
    assert _field_names(stt_base.VerifyReport) == ["match_pct", "diffs"]
    assert _field_names(stt_base.WordDiff) == [
        "op", "line_no", "script_words", "heard_words", "approx_time_s",
    ]  # fmt: skip
    assert _field_names(library.Entry) == [
        "id", "kind", "title", "created_at", "duration_s", "engine", "voice", "dir",
        "audio_file", "peaks_file", "line_starts", "script_file", "source_path",
        "transcript_files", "verify_match_pct", "position_s", "opened", "sync_status",
        "sync_error", "m4b_file", "render_settings",
    ]  # fmt: skip
    assert library.LOCAL_FIELDS == {"sync_status", "sync_error", "position_s", "opened"}
    assert _field_names(jobs.Job) == [
        "id", "kind", "status", "progress", "message", "result", "error", "data",
    ]  # fmt: skip
