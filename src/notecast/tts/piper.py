"""Piper engine: local, offline neural voices (piper-tts, optional ``[piper]`` extra).

``piper_tts`` is imported lazily, so the engine always registers and a missing
package or voice becomes an actionable ``EngineUnavailable`` instead of an
import error.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
import wave
from pathlib import Path
from typing import TYPE_CHECKING

from notecast.paths import AppPaths
from notecast.tts.base import TTSEngine, register_engine
from notecast.tts.errors import EngineUnavailable, SynthesisError

if TYPE_CHECKING:
    from piper_tts import PiperVoice

VOICES_SUBDIR = "piper"
INSTALL_HINT = 'install it with: pip install -e ".[piper]"'

logger = logging.getLogger(__name__)


def voices_dir(paths: AppPaths | None = None) -> Path:
    """Returns the folder that holds downloaded Piper voices."""
    return (paths or AppPaths.from_env()).models_dir / VOICES_SUBDIR


def voice_files(voice: str, directory: Path) -> tuple[Path, Path]:
    """Returns the ``.onnx`` model and ``.onnx.json`` config paths of a voice."""
    return directory / f"{voice}.onnx", directory / f"{voice}.onnx.json"


def voice_present(voice: str, paths: AppPaths | None = None) -> bool:
    """Returns whether both voice files are downloaded and non-empty."""
    return all(
        path.is_file() and path.stat().st_size > 0 for path in voice_files(voice, voices_dir(paths))
    )


def package_installed() -> bool:
    """Returns whether the ``piper_tts`` package can be imported."""
    return importlib.util.find_spec("piper_tts") is not None


def length_scale(rate_pct: int) -> float:
    """Converts a speed change in percent to Piper's phoneme length factor.

    ``+25`` → 0.8 (faster), ``-20`` → 1.25 (slower), ``0`` → 1.0.

    Raises:
        ValueError: If ``rate_pct`` is -100 or lower (no positive speed).
    """
    if rate_pct <= -100:
        raise ValueError("rate_pct must be greater than -100")
    return 1 / (1 + rate_pct / 100)


def download_voice(voice: str, paths: AppPaths | None = None) -> Path:
    """Downloads a voice from the Piper voices repository into ``voices_dir``.

    Returns:
        The model path.

    Raises:
        EngineUnavailable: If piper-tts is missing or the download fails.
    """
    if not package_installed():
        raise EngineUnavailable(f"piper-tts is not installed; {INSTALL_HINT}")
    from piper_tts.download_voices import download_voice as piper_download

    directory = voices_dir(paths)
    directory.mkdir(parents=True, exist_ok=True)
    logger.info("downloading Piper voice %s into %s", voice, directory)
    try:
        name = str(piper_download(voice, directory))
    except (OSError, ValueError) as exc:
        raise EngineUnavailable(
            f"cannot download Piper voice {voice!r} (network needed once): {exc}"
        ) from exc
    return voice_files(name, directory)[0]


class PiperEngine(TTSEngine):
    """Piper behind the ``TTSEngine`` Strategy; voices load once per engine."""

    name = "piper"

    def __init__(self, paths: AppPaths | None = None, auto_download: bool = True) -> None:
        """Creates the engine.

        Args:
            paths: App directories; None builds them from the environment.
            auto_download: Whether a missing voice is downloaded on first use.
        """
        self._paths = paths
        self._auto_download = auto_download
        self._loaded: dict[str, PiperVoice] = {}

    def _voice(self, voice: str) -> PiperVoice:
        if voice in self._loaded:
            return self._loaded[voice]
        if not package_installed():
            raise EngineUnavailable(f"piper-tts is not installed; {INSTALL_HINT}")
        if not voice_present(voice, self._paths):
            if not self._auto_download:
                raise EngineUnavailable(f"Piper voice {voice!r} is not downloaded")
            download_voice(voice, self._paths)
        from piper_tts import PiperVoice

        model, config = voice_files(voice, voices_dir(self._paths))
        loaded = PiperVoice.load(model, config_path=config, download_dir=model.parent)
        self._loaded[voice] = loaded
        return loaded

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        """Speaks ``text`` unchanged and writes a WAV in ``out_dir``.

        The rate scales the voice's own length factor, so 0 keeps its natural tempo.

        Raises:
            EngineUnavailable: If piper-tts or the voice is missing.
            SynthesisError: If synthesis fails or produces no audio.
        """
        piper_voice = self._voice(voice)  # Checks the package before the import below.
        from piper_tts import SynthesisConfig

        scale = piper_voice.config.length_scale * length_scale(rate_pct)
        fd, name = tempfile.mkstemp(dir=out_dir, prefix="piper-", suffix=".wav")
        os.close(fd)
        out = Path(name)
        try:
            with wave.open(str(out), "wb") as wav_file:
                piper_voice.synthesize_wav(text, wav_file, SynthesisConfig(length_scale=scale))
            with wave.open(str(out), "rb") as check:
                if check.getnframes() == 0:
                    raise SynthesisError(f"Piper produced no audio for {voice!r}")
        except SynthesisError:
            out.unlink(missing_ok=True)
            raise
        except Exception as exc:  # onnxruntime and espeak raise assorted types.
            out.unlink(missing_ok=True)
            raise SynthesisError(f"Piper failed: {exc}") from exc
        return out

    def available(self) -> bool:
        """Returns whether piper-tts is installed (voices download on first use)."""
        return package_installed()


register_engine(PiperEngine.name, PiperEngine)
