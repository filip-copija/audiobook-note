from pathlib import Path

import pytest

from notecast.script_parser import parse, parse_file
from notecast.stt.base import Segment, Transcript, Word, WordDiff
from notecast.stt.verify import base_form, spelling_form, verify

HEADER = "# TYTUL: T\n"
EXAMPLE = (
    Path(__file__).resolve().parents[1] / "skill/audiobook-note/references/przyklad_scenariusza.txt"
)


def _heard(text: str, step: float = 1.0) -> Transcript:
    """Transcript with one word every ``step`` seconds, in one segment."""
    words = tuple(Word(i * step, i * step + 0.5, w) for i, w in enumerate(text.split()))
    return Transcript((Segment(0.0, len(words) * step, text, words),), "pl", "whisper", "small")


def test_identical_texts_are_100_percent() -> None:
    script = parse(HEADER + "L: Ala ma kota.\nL: Kot ma Alę!\n")
    report = verify(script, _heard("ala ma kota kot ma alę"))
    assert report.match_pct == 100.0
    assert report.diffs == ()


def test_example_script_against_its_own_text() -> None:
    script = parse_file(EXAMPLE)
    text = " ".join(u.text for u in script.utterances)
    assert verify(script, _heard(text)).match_pct == 100.0


def test_dropped_and_changed_words() -> None:
    script = parse(HEADER + "L: Ala ma kota.\n\nL: Klucz prywatny to dwie liczby.\n")
    #                      dropped "ma" on line 2       "publiczny" instead of "prywatny" on 4
    report = verify(script, _heard("Ala kota. Klucz publiczny to dwie liczby."))
    assert report.diffs == (
        WordDiff("missing", 2, ("ma",), (), 0.5),
        WordDiff("changed", 4, ("prywatny",), ("publiczny",), 3.0),
    )
    assert report.match_pct == pytest.approx(100 * 6 / 8)


def test_extra_word() -> None:
    script = parse(HEADER + "L: jeden dwa\nL: trzy\n")
    report = verify(script, _heard("jeden dwa no trzy"))
    assert report.diffs == (WordDiff("extra", 2, (), ("no",), 2.0),)
    assert report.match_pct == pytest.approx(75.0)


@pytest.mark.parametrize(
    ("script_text", "heard_text", "script_words", "heard_words"),
    [
        ("W skrócie: er-es-a i krzywe.", "W skrócie RSA i krzywe", ("er-es-a",), ("RSA",)),
        ("Wystarcza klucz 256-bitowy zamiast", "wystarcza klucz 256 bitowy zamiast",
         ("256-bitowy",), ("256", "bitowy")),
        ("na algorytmy postkwantowe już", "na algorytmy post kwantowe już",
         ("postkwantowe",), ("post", "kwantowe")),
        ("liczby Er-es-a 896", "liczby RSA-896", ("Er-es-a", "896"), ("RSA-896",)),
    ],
)  # fmt: skip
def test_spelling_differences(
    script_text: str,
    heard_text: str,
    script_words: tuple[str, ...],
    heard_words: tuple[str, ...],
) -> None:
    script = parse(HEADER + "\n" + f"L: {script_text}\n")
    report = verify(script, _heard(heard_text))
    assert report.diffs == (
        WordDiff("spelling", 3, script_words, heard_words, report.diffs[0].approx_time_s),
    )
    assert report.diffs[0].approx_time_s is not None
    assert report.match_pct == 100.0


def test_spelling_next_to_a_real_change() -> None:
    script = parse(HEADER + "L: er-es-a korzysta z liczb\n")
    report = verify(script, _heard("RSA korzystał z liczb"))
    assert [(d.op, d.script_words, d.heard_words) for d in report.diffs] == [
        ("spelling", ("er-es-a",), ("RSA",)),
        ("changed", ("korzysta",), ("korzystał",)),
    ]
    assert report.match_pct == pytest.approx(75.0)


def test_line_numbers_and_times_point_to_the_right_place() -> None:
    script = parse(HEADER + "L: raz dwa\n[PAUZA: 1]\nL: trzy cztery\nL: pięć\n")
    report = verify(script, _heard("raz dwa trzy pięć", step=2.0))
    assert report.diffs == (WordDiff("missing", 4, ("cztery",), (), 4.5),)


def test_words_without_timestamps_use_segment_times() -> None:
    script = parse(HEADER + "L: jeden dwa\nL: trzy cztery\n")
    transcript = Transcript(
        (Segment(0.0, 2.0, "jeden dwa"), Segment(2.0, 4.0, "trzy pięć")), "pl", "whisper", "s"
    )
    report = verify(script, transcript)
    assert report.diffs == (WordDiff("changed", 3, ("cztery",), ("pięć",), 2.0),)


def test_edge_cases() -> None:
    script = parse(HEADER + "L: – „cytat” …\n")
    assert verify(script, _heard("cytat")).match_pct == 100.0
    assert verify(script, _heard("")).diffs == (WordDiff("missing", 2, ("„cytat”",), (), None),)
    empty = Transcript((), "pl", "whisper", "s")
    assert verify(script, empty).match_pct == 0.0


def test_normalization_is_for_comparison_only() -> None:
    text = "Er-es-a, 256-bitowy… „postkwantowe”"
    script = parse(HEADER + f"L: {text}\n")
    verify(script, _heard("RSA 256 bitowy post kwantowe"))
    assert script.utterances[0].text == text
    assert base_form("„Er-es-a,”") == "er-es-a"
    assert spelling_form("Er-es-a") == "rsa"
    assert spelling_form("e-mail") == "email"
    assert spelling_form("3,5") == spelling_form("3.5") == "35"
