"""Voice catalogue, ``GLOSY`` role mapping and the settings preview sample."""

from __future__ import annotations

import dataclasses
from pathlib import Path

from notecast.config import TTSSettings
from notecast.script_parser import Script, VoiceRole
from notecast.tts.base import TTSEngine

# Read by the settings preview and `notecast voices --sample`; it is not part
# of any script, so it may be any Polish sentence.
# Speaker id of the single reader in lektor mode.
LECTOR = "L"
SAMPLE_PHRASE = (
    "Dzień dobry. To jest próbka głosu lektora. Klucz 256-bitowy zastępuje dziś klucz 3072-bitowy."
)


@dataclasses.dataclass(frozen=True)
class VoiceInfo:
    """One known voice.

    Attributes:
        engine: Engine name.
        id: Engine voice id.
        role: ``zenski``/``meski`` if known, None if not verified.
        note: Short description for listings.
    """

    engine: str
    id: str
    role: VoiceRole | None
    note: str = ""


CATALOGUE: tuple[VoiceInfo, ...] = (
    VoiceInfo("edge", "pl-PL-ZofiaNeural", "zenski", "online, neural"),
    VoiceInfo("edge", "pl-PL-MarekNeural", "meski", "online, neural"),
    VoiceInfo("piper", "pl_PL-gosia-medium", "zenski", "offline; gender assumed"),
    VoiceInfo("piper", "pl_PL-bass-high", "meski", "offline"),
    VoiceInfo("piper", "pl_PL-darkman-medium", None, "offline; gender not verified"),
    VoiceInfo("piper", "pl_PL-mc_speech-medium", None, "offline; gender not verified"),
)


def catalogue(engine: str | None = None) -> list[VoiceInfo]:
    """Returns the known voices, optionally only those of one engine."""
    return [voice for voice in CATALOGUE if engine is None or voice.engine == engine]


def voice_for_role(role: VoiceRole, engine: str, tts: TTSSettings) -> str:
    """Maps a ``GLOSY`` role to the engine voice set in the settings.

    Args:
        role: ``zenski`` or ``meski``.
        engine: ``edge`` or ``piper`` (not ``auto``; pick the engine first).
        tts: TTS settings with the per-engine voice ids.

    Raises:
        ValueError: If the engine has no voice settings.
    """
    gender = "female" if role == "zenski" else "male"
    field = f"voice_{gender}_{engine}"
    if not hasattr(tts, field):
        raise ValueError(f"no voice settings for engine {engine!r}")
    voice: str = getattr(tts, field)
    return voice


def voices_for_script(
    script: Script, engine: str, tts: TTSSettings, override: str | None = None
) -> dict[str, str]:
    """Returns the voice for each declared speaker of a script.

    Args:
        script: Parsed script; ``script.voices`` maps speakers to roles.
        engine: Engine that will render.
        tts: TTS settings.
        override: A voice id that replaces every mapping (``--voice``).

    Returns:
        Speaker (``L``, ``A``, ``B``) to engine voice id; the lector uses
        ``tts.lector_voice_<engine>`` when that is set.
    """
    lector: str = getattr(tts, f"lector_voice_{engine}", "")
    return {
        speaker: override
        or (lector if speaker == LECTOR and lector else voice_for_role(role, engine, tts))
        for speaker, role in script.voices.items()
    }


def synthesize_sample(engine: TTSEngine, voice: str, rate_pct: int, out_dir: Path) -> Path:
    """Speaks ``SAMPLE_PHRASE`` with one voice for a preview.

    Returns:
        The engine's audio file in ``out_dir``.
    """
    return engine.synthesize(SAMPLE_PHRASE, voice, rate_pct, out_dir)
