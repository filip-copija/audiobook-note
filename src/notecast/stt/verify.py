"""Compares a script with the transcript of its recording, word by word.

Both sides are normalized **for comparison only**; neither the script nor
anything sent to synthesis is changed. Two levels are used:

* base form: lower case, no punctuation; a difference here is reported;
* spelling form: the base form with hyphens and spaces inside a phrase
  ignored and spelled-out acronyms read as letters ("er-es-a" → "rsa").

A difference that disappears in the spelling form ("256-bitowy" heard as
"256 bitowy", "er-es-a" as "RSA") is a ``spelling`` diff: same sound,
different notation, no action needed and no effect on ``match_pct``.

Two number rules also give ``spelling``, because Whisper writes spoken Polish
numbers inconsistently and TTS engines read dates in full:

* a ``changed`` block whose script words all contain a digit and whose heard
  words contain a digit ("2026" heard as "2 1026", "3072-bitowego" as
  "1072 -trójbitowego");
* an ``extra`` "roku" right after a script word with a digit (edge-tts reads
  "8 grudnia 2026." as "... dwa tysiące dwudziestego szóstego roku"); Whisper
  also writes that added word as "rok" or "r.".

The cost: a number misheard as another number is not reported. A number that
was not heard at all, or heard without digits, is still reported.
"""

from __future__ import annotations

import dataclasses
import difflib
import re
from collections.abc import Sequence

from notecast.script_parser import Script
from notecast.stt.base import DiffOp, Transcript, VerifyReport, WordDiff

# Polish names of Latin letters, as the skill spells acronyms out ("er-es-a").
LETTER_NAMES: dict[str, str] = {
    "a": "a", "be": "b", "ce": "c", "de": "d", "e": "e", "ef": "f", "gie": "g", "ha": "h",
    "i": "i", "jot": "j", "ka": "k", "el": "l", "em": "m", "en": "n", "o": "o", "pe": "p",
    "ku": "q", "er": "r", "es": "s", "te": "t", "u": "u", "fau": "v", "wu": "w", "iks": "x",
    "igrek": "y", "zet": "z",
}  # fmt: skip
_OPS: dict[str, DiffOp] = {"delete": "missing", "insert": "extra", "replace": "changed"}
_HYPHENS_RE = re.compile(r"[‐‑‒–—]")
_NOT_WORD_RE = re.compile(r"[^\w-]+")
_NOT_ALNUM_RE = re.compile(r"[\W_]+")
_DIGIT_RE = re.compile(r"\d")
# The word a TTS engine adds when it reads a year aloud, as Whisper writes it (base forms).
DATE_WORDS = frozenset({"roku", "rok", "r"})


@dataclasses.dataclass(frozen=True)
class _Token:
    raw: str
    base: str
    spelling: str
    line_no: int | None = None
    time_s: float | None = None
    end_s: float | None = None


def base_form(word: str) -> str:
    """Returns the word in lower case without punctuation (inner hyphens kept)."""
    text = _HYPHENS_RE.sub("-", word.casefold())
    return _NOT_WORD_RE.sub("", text).strip("-_")


def spelling_form(word: str) -> str:
    """Returns the base form with acronyms read as letters and no separators."""
    base = base_form(word)
    parts = base.split("-")
    if len(parts) > 1 and all(part in LETTER_NAMES for part in parts):
        return "".join(LETTER_NAMES[part] for part in parts)
    return _NOT_ALNUM_RE.sub("", base)


def verify(script: Script, transcript: Transcript) -> VerifyReport:
    """Diffs the script's spoken words against what the transcript heard.

    Args:
        script: Parsed script; only utterances are spoken, so only they count.
        transcript: Transcript of the recording, ideally with word timestamps.

    Returns:
        The report. ``match_pct`` is the share of script words heard as
        written (``spelling`` diffs count as heard), with extra heard words
        added to the denominator; identical texts give 100.
    """
    expected = [
        token
        for utterance in script.utterances
        for word in utterance.text.split()
        if (token := _token(word, line_no=utterance.line_no)).base
    ]
    heard = [token for token in _heard_tokens(transcript) if token.base]
    diffs: list[WordDiff] = []
    matcher = difflib.SequenceMatcher(
        None, [t.base for t in expected], [t.base for t in heard], autojunk=False
    )
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            diffs += _classify(expected, heard, i1, i2, j1, j2)

    lost = sum(len(d.script_words) for d in diffs if d.op in ("missing", "changed"))
    extra = sum(len(d.heard_words) for d in diffs if d.op == "extra")
    denominator = len(expected) + extra
    match_pct = 100.0 if denominator == 0 else 100.0 * (len(expected) - lost) / denominator
    return VerifyReport(match_pct=round(match_pct, 2), diffs=tuple(diffs))


def _classify(
    expected: Sequence[_Token], heard: Sequence[_Token], i1: int, i2: int, j1: int, j2: int
) -> list[WordDiff]:
    """Splits one differing block into spelling and real differences."""
    script_part, heard_part = expected[i1:i2], heard[j1:j2]
    matcher = difflib.SequenceMatcher(
        None, [t.spelling for t in script_part], [t.spelling for t in heard_part], autojunk=False
    )
    diffs = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        s_words, h_words = script_part[a1:a2], heard_part[b1:b2]
        previous = expected[i1 + a1 - 1] if i1 + a1 > 0 else None
        if tag == "equal" or _joined(s_words) == _joined(h_words):
            op: DiffOp = "spelling"
        elif _same_number(_OPS[tag], s_words, h_words, previous):
            op = "spelling"
        else:
            op = _OPS[tag]
        diffs.append(
            WordDiff(
                op=op,
                line_no=_line_no(expected, i1 + a1, s_words),
                script_words=tuple(t.raw for t in s_words),
                heard_words=tuple(t.raw for t in h_words),
                approx_time_s=_time(heard, j1 + b1, h_words),
            )
        )
    return diffs


def _same_number(
    op: DiffOp, s_words: Sequence[_Token], h_words: Sequence[_Token], previous: _Token | None
) -> bool:
    """Applies the number rules from the module docstring."""
    if op == "changed":
        return all(_has_digit(t) for t in s_words) and any(_has_digit(t) for t in h_words)
    if op == "extra":
        return (
            previous is not None
            and _has_digit(previous)
            and all(t.base in DATE_WORDS for t in h_words)
        )
    return False


def _has_digit(token: _Token) -> bool:
    return _DIGIT_RE.search(token.raw) is not None


def _joined(tokens: Sequence[_Token]) -> str:
    return "".join(t.spelling for t in tokens)


def _line_no(expected: Sequence[_Token], start: int, words: Sequence[_Token]) -> int | None:
    # An extra word has no script word; it belongs to the line it was heard after.
    if words:
        return words[0].line_no
    if start > 0:
        return expected[start - 1].line_no
    return expected[0].line_no if expected else None


def _time(heard: Sequence[_Token], start: int, words: Sequence[_Token]) -> float | None:
    # A missing word was not heard; point at the gap where it should have been.
    if words:
        return words[0].time_s
    if start > 0:
        return heard[start - 1].end_s
    return heard[0].time_s if heard else None


def _token(
    word: str,
    *,
    line_no: int | None = None,
    time_s: float | None = None,
    end_s: float | None = None,
) -> _Token:
    return _Token(word, base_form(word), spelling_form(word), line_no, time_s, end_s)


def _heard_tokens(transcript: Transcript) -> list[_Token]:
    tokens = []
    for segment in transcript.segments:
        if segment.words:
            tokens += [_token(w.word, time_s=w.start_s, end_s=w.end_s) for w in segment.words]
        else:
            # Without word timestamps every word gets its segment's time.
            tokens += [
                _token(word, time_s=segment.start_s, end_s=segment.end_s)
                for word in segment.text.split()
            ]
    return tokens
