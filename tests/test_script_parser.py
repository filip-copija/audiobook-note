import random
from pathlib import Path

import pytest

from notecast.script_parser import (
    Chapter,
    Pause,
    ScriptError,
    Utterance,
    parse,
    parse_file,
    split_long,
)

EXAMPLE = (
    Path(__file__).resolve().parents[1] / "skill/audiobook-note/references/przyklad_scenariusza.txt"
)
HEADER = "# TYTUL: T\n# TRYB: lektor\n# GLOSY: L=zenski\n# WERSJA: 1\n"


def test_example_script() -> None:
    script = parse_file(EXAMPLE)
    assert script.title == "Przykład – RSA i krzywe eliptyczne"
    assert script.mode == "lektor"
    assert script.voices == {"L": "zenski"}
    assert script.version == 1
    assert [c.title for c in script.chapters] == ["RSA i krzywe eliptyczne"]
    assert [i.seconds for i in script.items if isinstance(i, Pause)] == [1.0]
    assert len(script.utterances) == 6

    source_lines = EXAMPLE.read_text(encoding="utf-8").splitlines()
    for utterance in script.utterances:
        line = source_lines[utterance.line_no - 1]
        assert line.startswith("L: ")
        assert utterance.text == line[len("L: ") :]


def test_example_counts_and_dict() -> None:
    script = parse_file(EXAMPLE)
    assert script.word_count == sum(len(u.text.split()) for u in script.utterances)
    assert script.eta_seconds(wpm=60) == pytest.approx(script.word_count + 1.0)
    data = script.to_dict()
    assert data["items"][0]["type"] == "utterance"
    assert {item["type"] for item in data["items"]} == {"utterance", "chapter", "pause"}


def test_text_is_verbatim() -> None:
    text = "  dwie spacje, „cudzysłów” i tab\tw środku… 3,5 % → zostają  "
    script = parse(HEADER + f"L: {text}\n")
    assert script.utterances[0].text == text


def test_podcast_speakers_and_comments() -> None:
    script = parse(
        "// komentarz\n# TYTUL: P\n# TRYB: podcast\n# GLOSY: A=meski, B=zenski\n\n"
        "A: Cześć.\n// tu komentarz\nB: Hej.\n[ROZDZIAL: Dwa]\n[PAUZA: 0.5]\n"
    )
    assert script.voices == {"A": "meski", "B": "zenski"}
    assert script.items == (
        Utterance("A", "Cześć.", 6),
        Utterance("B", "Hej.", 8),
        Chapter("Dwa", 9),
        Pause(0.5, 10),
    )


@pytest.mark.parametrize(
    ("text", "line_no"),
    [
        ("# TRYB: lektor\n\nL: tekst\n", 1),  # missing TYTUL
        ("# TYTUL: T\n# WERSJA: 2\n", 2),  # bad WERSJA
        ("# TYTUL: T\n# AUTOR: x\n", 2),  # unknown header key
        (HEADER + "\nL: a\n[MUZYKA: x]\n", 7),  # unknown tag
        (HEADER + "[PAUZA: abc]\n", 5),
        (HEADER + "[PAUZA: 0]\n", 5),
        (HEADER + "[PAUZA: 61]\n", 5),
        (HEADER + "L: a\nL:\n", 6),  # empty utterance
        (HEADER + "L:    \n", 5),  # whitespace-only utterance
        (HEADER + "L: a\n\nA: b\n", 7),  # undeclared speaker
        (HEADER + "L: a\nto jest zwykły tekst\n", 6),  # free text
        (HEADER + "[ROZDZIAL: ]\n", 5),
        ("# TYTUL: T\n# TRYB: radio\n", 2),
        ("# TYTUL: T\n# GLOSY: L=dziecko\n", 2),
        (HEADER + "L: a\n# TYTUL: znowu\n", 6),  # header after body
    ],
)
def test_errors_report_line_number(text: str, line_no: int) -> None:
    with pytest.raises(ScriptError) as excinfo:
        parse(text)
    assert excinfo.value.line_no == line_no
    assert str(excinfo.value).startswith(f"linia {line_no}: ")


def test_free_text_message() -> None:
    with pytest.raises(ScriptError, match="nierozpoznana linia"):
        parse(HEADER + "zwykły tekst\n")


def test_crlf_and_bom(tmp_path: Path) -> None:
    raw = EXAMPLE.read_text(encoding="utf-8")
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"\xef\xbb\xbf" + raw.replace("\n", "\r\n").encode("utf-8"))
    assert parse_file(path) == parse_file(EXAMPLE)
    assert parse("﻿" + raw.replace("\n", "\r\n")) == parse(raw)


def test_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "cp1250.txt"
    path.write_bytes((HEADER + "L: zażółć\n").encode("cp1250"))
    with pytest.raises(ScriptError) as excinfo:
        parse_file(path)
    assert excinfo.value.line_no == 5


WORDS = (
    "kryptografia klucza publicznego krzywe eliptyczne er-es-a 2048-bitowy „cytat” "
    "komputer kwantowy zażółć gęślą jaźń migracja algorytmy postkwantowe 3,5 dziś"
).split()


def _random_text(rng: random.Random, n_words: int) -> str:
    parts = []
    for _ in range(n_words):
        word = rng.choice(WORDS)
        if rng.random() < 0.08:
            word += rng.choice([".", "!", "?", "…", ".”"])
        parts.append(word + rng.choice([" ", " ", " ", "  ", "\t"]))
    return "".join(parts)


@pytest.mark.parametrize("seed", range(200))
def test_split_long_invariant(seed: int) -> None:
    rng = random.Random(seed)
    text = _random_text(rng, rng.randint(1, 400))
    limit = rng.choice([400, 120, 40])
    chunks = split_long(text, limit)
    assert " ".join(chunks).split() == text.split()
    assert all(chunk.strip() for chunk in chunks)
    for chunk in chunks:
        assert len(chunk) <= limit or len(chunk.split()) == 1


def test_split_long_prefers_sentence_ends() -> None:
    sentence = "To jest zdanie numer jeden, całkiem zwyczajne. "
    text = sentence * 20
    chunks = split_long(text, 100)
    assert len(chunks) > 1
    assert all(chunk.endswith(".") for chunk in chunks)
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_split_long_falls_back_to_whitespace() -> None:
    text = " ".join(["słowo"] * 100)
    chunks = split_long(text, 50)
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_split_long_keeps_short_text_and_long_words() -> None:
    assert split_long("  krótko.  ") == ["  krótko.  "]
    word = "x" * 30
    assert split_long(f"{word} {word}", 10) == [word, word]
    with pytest.raises(ValueError):
        split_long("a", 0)
