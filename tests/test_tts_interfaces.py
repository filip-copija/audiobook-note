import dataclasses
from pathlib import Path

from notecast.tts.base import RenderResult


def test_render_result_fields_match_design() -> None:
    assert [field.name for field in dataclasses.fields(RenderResult)] == [
        "mp3_path", "m4b_path", "peaks_path", "duration_s", "chapters", "line_starts",
        "engine", "voice", "cached_lines", "synthesized_lines",
    ]  # fmt: skip


def test_render_result_holds_line_starts() -> None:
    result = RenderResult(
        mp3_path=Path("a.mp3"),
        m4b_path=None,
        peaks_path=Path("peaks.json"),
        duration_s=2.0,
        chapters=(("Intro", 0.0),),
        line_starts=((3, 0.0), (5, 1.25)),
        engine="edge",
        voice="v",
        cached_lines=1,
        synthesized_lines=1,
    )
    assert dict(result.line_starts) == {3: 0.0, 5: 1.25}
