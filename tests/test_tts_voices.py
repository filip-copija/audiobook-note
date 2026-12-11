from pathlib import Path

import pytest

from notecast.config import TTSSettings
from notecast.script_parser import parse
from notecast.tts import voices
from notecast.tts.base import TTSEngine

TTS = TTSSettings()


@pytest.mark.parametrize(
    ("engine", "role", "expected"),
    [
        ("edge", "zenski", "pl-PL-ZofiaNeural"),
        ("edge", "meski", "pl-PL-MarekNeural"),
        ("piper", "zenski", "pl_PL-gosia-medium"),
        ("piper", "meski", "pl_PL-bass-high"),
    ],
)
def test_role_maps_to_settings_voice(engine: str, role: str, expected: str) -> None:
    assert voices.voice_for_role(role, engine, TTS) == expected  # type: ignore[arg-type]


def test_mapping_follows_custom_settings() -> None:
    tts = TTSSettings(voice_male_piper="pl_PL-darkman-medium")
    assert voices.voice_for_role("meski", "piper", tts) == "pl_PL-darkman-medium"


def test_unknown_engine() -> None:
    with pytest.raises(ValueError, match="'auto'"):
        voices.voice_for_role("zenski", "auto", TTS)


def test_voices_for_script_lektor_and_podcast() -> None:
    lektor = parse("# TYTUL: T\n# GLOSY: L=meski\nL: Tekst.\n")
    assert voices.voices_for_script(lektor, "edge", TTS) == {"L": "pl-PL-MarekNeural"}
    podcast = parse("# TYTUL: T\n# TRYB: podcast\nA: Raz.\nB: Dwa.\n")
    assert voices.voices_for_script(podcast, "piper", TTS) == {
        "A": "pl_PL-gosia-medium",
        "B": "pl_PL-bass-high",
    }
    assert voices.voices_for_script(podcast, "edge", TTS, override="x") == {"A": "x", "B": "x"}


def test_lector_voice_overrides_glosy_for_l_only() -> None:
    zenski = parse("# TYTUL: T\n# GLOSY: L=zenski\nL: Tekst.\n")
    assert voices.voices_for_script(zenski, "edge", TTS) == {"L": "pl-PL-MarekNeural"}
    # Piper has no lector voice by default, so GLOSY still decides.
    assert voices.voices_for_script(zenski, "piper", TTS) == {"L": "pl_PL-gosia-medium"}
    follow_glosy = TTSSettings(lector_voice_edge="")
    assert voices.voices_for_script(zenski, "edge", follow_glosy) == {"L": "pl-PL-ZofiaNeural"}
    assert voices.voices_for_script(zenski, "edge", TTS, override="x") == {"L": "x"}
    podcast = parse("# TYTUL: T\n# TRYB: podcast\nA: Raz.\nB: Dwa.\n")
    assert voices.voices_for_script(podcast, "edge", TTS) == {
        "A": "pl-PL-ZofiaNeural",
        "B": "pl-PL-MarekNeural",
    }


def test_catalogue_defaults_are_listed() -> None:
    ids = {(v.engine, v.id) for v in voices.catalogue()}
    for engine in ("edge", "piper"):
        for role in ("zenski", "meski"):
            assert (engine, voices.voice_for_role(role, engine, TTS)) in ids
    assert {v.engine for v in voices.catalogue("piper")} == {"piper"}


def test_sample_uses_sample_phrase(tmp_path: Path) -> None:
    sent: list[tuple[str, str, int]] = []

    class Recorder(TTSEngine):
        name = "rec"

        def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
            sent.append((text, voice, rate_pct))
            return out_dir / "x.wav"

        def available(self) -> bool:
            return True

    voices.synthesize_sample(Recorder(), "v", 5, tmp_path)
    assert sent == [(voices.SAMPLE_PHRASE, "v", 5)]
