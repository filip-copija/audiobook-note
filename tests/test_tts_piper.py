import shutil
from pathlib import Path
from urllib.error import URLError

import pytest

from notecast import audio
from notecast.paths import AppPaths
from notecast.tts import base, piper
from notecast.tts.errors import EngineUnavailable

VOICE = "pl_PL-gosia-medium"


@pytest.mark.parametrize(
    ("pct", "expected"), [(0, 1.0), (25, 0.8), (-20, 1.25), (100, 0.5), (-50, 2.0)]
)
def test_length_scale(pct: int, expected: float) -> None:
    assert piper.length_scale(pct) == pytest.approx(expected)


def test_length_scale_rejects_non_positive_speed() -> None:
    with pytest.raises(ValueError):
        piper.length_scale(-100)


def test_voices_live_under_models_dir() -> None:
    assert piper.voices_dir() == AppPaths.from_env().models_dir / "piper"


def test_voice_present_needs_both_non_empty_files() -> None:
    directory = piper.voices_dir()
    directory.mkdir(parents=True)
    model, config = piper.voice_files(VOICE, directory)
    assert not piper.voice_present(VOICE)
    model.write_bytes(b"onnx")
    assert not piper.voice_present(VOICE)
    config.write_bytes(b"")
    assert not piper.voice_present(VOICE)
    config.write_bytes(b"{}")
    assert piper.voice_present(VOICE)


def test_missing_voice_without_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(piper, "package_installed", lambda: True)
    engine = piper.PiperEngine(auto_download=False)
    with pytest.raises(EngineUnavailable, match="not downloaded"):
        engine.synthesize("Tekst.", VOICE, 0, tmp_path)


@pytest.mark.skipif(not piper.package_installed(), reason="piper-tts not installed")
def test_failed_download_is_actionable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def offline(voice: str, directory: Path) -> str:
        raise URLError("offline")

    monkeypatch.setattr("piper_tts.download_voices.download_voice", offline)
    with pytest.raises(EngineUnavailable, match="network needed once"):
        piper.PiperEngine().synthesize("Tekst.", VOICE, 0, tmp_path)


def test_missing_package(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(piper, "package_installed", lambda: False)
    engine = piper.PiperEngine()
    assert engine.available() is False
    with pytest.raises(EngineUnavailable, match=r"pip install"):
        engine.synthesize("Tekst.", VOICE, 0, tmp_path)


def test_registered_as_piper() -> None:
    assert isinstance(base.engine_for("piper"), piper.PiperEngine)


@pytest.mark.slow
@pytest.mark.network
@pytest.mark.skipif(not piper.package_installed(), reason="piper-tts not installed")
def test_real_synthesis(pytestconfig: pytest.Config, tmp_path: Path) -> None:
    # Keep the downloaded voice in pytest's cache so reruns do not fetch ~60 MB again.
    store = pytestconfig.cache.mkdir("piper-voices") if pytestconfig.cache else tmp_path / "v"
    model, config = piper.voice_files(VOICE, store)
    if not (model.exists() and config.exists()):
        piper.download_voice(VOICE, AppPaths.from_env())
        for src in piper.voice_files(VOICE, piper.voices_dir()):
            shutil.copy(src, store / src.name)
    else:
        piper.voices_dir().mkdir(parents=True, exist_ok=True)
        for src in (model, config):
            shutil.copy(src, piper.voices_dir() / src.name)

    engine = piper.PiperEngine(auto_download=False)
    normal = engine.synthesize("Dzień dobry, to jest test.", VOICE, 0, tmp_path)
    fast = engine.synthesize("Dzień dobry, to jest test.", VOICE, 50, tmp_path)
    normal_len, fast_len = len(audio.decode_pcm(normal)), len(audio.decode_pcm(fast))
    assert normal_len > audio.SAMPLE_RATE * audio.SAMPLE_WIDTH // 2
    assert fast_len < normal_len * 0.8
