import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from notecast.cli import build_parser, main
from notecast.tts import pipeline, voices
from notecast.tts.base import TTSEngine
from notecast.tts.errors import SynthesisError

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

SCRIPT = """# TYTUL: Test CLI
# GLOSY: L=zenski

L: Pierwsza linia.
[ROZDZIAL: Drugi rozdział]
L: Druga linia.
"""


class ToneEngine(TTSEngine):
    """Writes 0.3 s of a square wave per call and records what it was asked."""

    name = "edge"
    sent: list[tuple[str, str, int]] = []
    fail = False

    def synthesize(self, text: str, voice: str, rate_pct: int, out_dir: Path) -> Path:
        if ToneEngine.fail:
            raise SynthesisError("offline")
        ToneEngine.sent.append((text, voice, rate_pct))
        out = out_dir / f"tone-{len(ToneEngine.sent)}.wav"
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(24000)
            wav.writeframes((b"\x00\x20" * 27 + b"\x00\xe0" * 27) * 133)
        return out

    def available(self) -> bool:
        return True


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> type[ToneEngine]:
    ToneEngine.sent = []
    ToneEngine.fail = False
    monkeypatch.setattr(pipeline, "pick_engine", lambda name: ToneEngine())
    return ToneEngine


@pytest.fixture
def script(tmp_path: Path) -> Path:
    path = tmp_path / "skrypt.txt"
    path.write_text(SCRIPT, encoding="utf-8")
    return path


def test_read_help_lists_options(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["read", "--help"])
    out = capsys.readouterr().out
    for option in ("FILE", "--engine", "--voice", "--rate", "--out", "--m4b"):
        assert option in out


def test_read_writes_mp3_and_summary(
    engine: type[ToneEngine], script: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["read", str(script), "--rate", "-10"]) == 0
    out = capsys.readouterr().out
    assert script.with_suffix(".mp3").exists()
    assert script.with_name("skrypt.peaks.json").exists()
    assert "engine:    edge" in out
    assert "voice:     pl-PL-MarekNeural" in out
    assert "lines:     0 cached, 2 synthesized" in out
    assert "chapters:  1" in out
    assert f"output:    {script.with_suffix('.mp3')}" in out
    assert [t for t, _, _ in engine.sent] == ["Pierwsza linia.", "Druga linia."]
    assert {r for _, _, r in engine.sent} == {-10}

    assert main(["read", str(script), "--rate", "-10"]) == 0
    assert "lines:     2 cached, 0 synthesized" in capsys.readouterr().out


def test_read_options(
    engine: type[ToneEngine], script: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "wyniki" / "a.mp3"
    assert (
        main(["read", str(script), "--voice", "pl-PL-MarekNeural", "--out", str(out), "--m4b"]) == 0
    )
    assert out.exists() and out.with_suffix(".m4b").exists()
    assert {v for _, v, _ in engine.sent} == {"pl-PL-MarekNeural"}
    assert "m4b:" in capsys.readouterr().out


def test_read_script_error(script: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script.write_text("# TYTUL: T\nX: zła linia\n", encoding="utf-8")
    assert main(["read", str(script)]) == 1
    assert "linia 2:" in capsys.readouterr().err
    assert not script.with_suffix(".mp3").exists()


def test_read_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["read", str(tmp_path / "brak.txt")]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_read_engine_failure(
    engine: type[ToneEngine], script: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    engine.fail = True
    assert main(["read", str(script)]) == 1
    err = capsys.readouterr().err
    assert "SynthesisError: offline" in err and "resume" in err
    assert not script.with_suffix(".mp3").exists()


def test_voices_lists_catalogue(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["voices", "--engine", "piper"]) == 0
    out = capsys.readouterr().out
    assert "pl_PL-gosia-medium" in out and "default zenski" in out and "not downloaded" in out
    assert "pl-PL-ZofiaNeural" not in out


def test_voices_sample(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ToneEngine.sent = []
    ToneEngine.fail = False
    monkeypatch.setattr(pipeline, "pick_engine", lambda name: ToneEngine())
    assert main(["voices", "--engine", "edge", "--sample", str(tmp_path / "s")]) == 0
    names = sorted(p.name for p in (tmp_path / "s").iterdir())
    assert names == ["edge-pl-PL-MarekNeural.wav", "edge-pl-PL-ZofiaNeural.wav"]
    assert {t for t, _, _ in ToneEngine.sent} == {voices.SAMPLE_PHRASE}
    assert "sample pl-PL-ZofiaNeural:" in capsys.readouterr().out


def test_cli_registers_both_engines() -> None:
    code = "from notecast.tts import pipeline, base; print(base.engine_names())"
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "['edge', 'piper']"
