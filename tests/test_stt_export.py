from pathlib import Path

import pytest

from notecast.stt import export
from notecast.stt.base import Segment, Transcript

TRANSCRIPT = Transcript(
    segments=(
        Segment(0.0, 2.5, "Dzień dobry."),
        Segment(2.5, 2.5, ""),
        Segment(3.0004, 3661.9996, "Zażółć gęślą jaźń, 256-bitowy klucz."),
    ),
    language="pl",
    engine="whisper",
    model="small",
)

GOLDEN_TXT = "Dzień dobry.\nZażółć gęślą jaźń, 256-bitowy klucz.\n"

GOLDEN_SRT = """\
1
00:00:00,000 --> 00:00:02,500
Dzień dobry.

2
00:00:03,000 --> 01:01:02,000
Zażółć gęślą jaźń, 256-bitowy klucz.
"""

GOLDEN_MD = """\
# Wykład 1

*whisper, model small, język pl*

**[00:00:00]** Dzień dobry.

**[00:00:03]** Zażółć gęślą jaźń, 256-bitowy klucz.
"""


def test_golden_outputs() -> None:
    assert export.to_txt(TRANSCRIPT) == GOLDEN_TXT
    assert export.to_srt(TRANSCRIPT) == GOLDEN_SRT
    assert export.to_md(TRANSCRIPT, "Wykład 1") == GOLDEN_MD


def test_empty_transcript() -> None:
    empty = Transcript((), "pl", "whisper", "small")
    assert export.to_txt(empty) == ""
    assert export.to_srt(empty) == ""
    assert export.to_md(empty).startswith("# Transkrypcja\n")


def test_write_all_formats(tmp_path: Path) -> None:
    paths = export.write(TRANSCRIPT, tmp_path / "out" / "nagranie.mp3", title="Wykład 1")
    assert [p.name for p in paths] == ["nagranie.mp3.txt", "nagranie.mp3.srt", "nagranie.mp3.md"]
    assert [p.read_text(encoding="utf-8") for p in paths] == [GOLDEN_TXT, GOLDEN_SRT, GOLDEN_MD]


def test_write_selected_and_unknown(tmp_path: Path) -> None:
    assert [p.name for p in export.write(TRANSCRIPT, tmp_path / "a", ["srt", "srt"])] == ["a.srt"]
    with pytest.raises(ValueError, match="unknown format"):
        export.write(TRANSCRIPT, tmp_path / "b", ["txt", "docx"])
    assert not (tmp_path / "b.txt").exists()
