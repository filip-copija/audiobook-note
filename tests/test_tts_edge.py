import shutil
from pathlib import Path

import pytest

from notecast import audio
from notecast.tts import base, edge
from notecast.tts.errors import SynthesisError


@pytest.mark.parametrize(("pct", "expected"), [(0, "+0%"), (10, "+10%"), (-25, "-25%")])
def test_format_rate(pct: int, expected: str) -> None:
    assert edge.format_rate(pct) == expected


class FakeCommunicate:
    calls: list[tuple[str, str, str]] = []
    failures = 0

    def __init__(self, text: str, voice: str, *, rate: str) -> None:
        self.args = (text, voice, rate)

    def save_sync(self, path: str) -> None:
        FakeCommunicate.calls.append(self.args)
        if FakeCommunicate.failures > 0:
            FakeCommunicate.failures -= 1
            raise edge.edge_tts.exceptions.NoAudioReceived("no audio")
        Path(path).write_bytes(b"mp3")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> type[FakeCommunicate]:
    FakeCommunicate.calls = []
    FakeCommunicate.failures = 0
    monkeypatch.setattr(edge.edge_tts, "Communicate", FakeCommunicate)
    return FakeCommunicate


def test_passes_text_voice_and_rate_unchanged(fake: type[FakeCommunicate], tmp_path: Path) -> None:
    text = "  Er-es-a, 256-bitowy klucz…  "
    out = edge.EdgeEngine(sleep=lambda _: None).synthesize(text, "pl-PL-ZofiaNeural", -10, tmp_path)
    assert fake.calls == [(text, "pl-PL-ZofiaNeural", "-10%")]
    assert out.parent == tmp_path and out.suffix == ".mp3" and out.read_bytes() == b"mp3"


def test_retries_with_exponential_backoff(fake: type[FakeCommunicate], tmp_path: Path) -> None:
    fake.failures = 2
    sleeps: list[float] = []
    engine = edge.EdgeEngine(backoff_s=0.5, sleep=sleeps.append)
    assert engine.synthesize("a", "v", 0, tmp_path).read_bytes() == b"mp3"
    assert len(fake.calls) == 3
    assert sleeps == [0.5, 1.0]


def test_gives_up_after_three_tries(fake: type[FakeCommunicate], tmp_path: Path) -> None:
    fake.failures = 5
    sleeps: list[float] = []
    with pytest.raises(SynthesisError, match="after 3 tries"):
        edge.EdgeEngine(sleep=sleeps.append).synthesize("a", "v", 0, tmp_path)
    assert len(fake.calls) == 3
    assert sleeps == [1.0, 2.0]
    assert list(tmp_path.iterdir()) == []


def test_empty_audio_counts_as_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class Silent(FakeCommunicate):
        def save_sync(self, path: str) -> None:
            Path(path).write_bytes(b"")

    monkeypatch.setattr(edge.edge_tts, "Communicate", Silent)
    with pytest.raises(SynthesisError):
        edge.EdgeEngine(sleep=lambda _: None).synthesize("a", "v", 0, tmp_path)


def test_registered_as_edge() -> None:
    assert isinstance(base.engine_for("edge"), edge.EdgeEngine)


def test_reachable_false_on_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError("offline")

    monkeypatch.setattr(edge.socket, "create_connection", refuse)
    assert edge.reachable() is False
    assert edge.EdgeEngine().available() is False


@pytest.mark.network
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_synthesis(tmp_path: Path) -> None:
    out = edge.EdgeEngine().synthesize("Dzień dobry.", "pl-PL-ZofiaNeural", 0, tmp_path)
    assert len(audio.decode_pcm(out)) > audio.SAMPLE_RATE * audio.SAMPLE_WIDTH // 4
