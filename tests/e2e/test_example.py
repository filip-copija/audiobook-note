"""The example script end to end with the real engines: edge-tts reads, Whisper verifies.

Needs the network (edge-tts, and the Whisper model on first use) and
faster-whisper; the CI subset skips it. App data lives in a temp
``NOTECAST_HOME``; only the Whisper model folder points into pytest's cache, so
the model downloads once per checkout instead of on every run.
"""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from notecast import config
from notecast.cli import main
from notecast.config import Settings, STTSettings
from notecast.library import Library
from notecast.paths import AppPaths
from notecast.stt import whisper
from notecast.tts import edge

pytestmark = [pytest.mark.slow, pytest.mark.network]

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "skill/audiobook-note/references/przyklad_scenariusza.txt"
)
# ``small`` keeps the run short on the CPU and the GPU alike; the device comes from settings.
MODEL = "small"
MIN_MATCH_PCT = 95.0


@pytest.fixture
def shared_models(pytestconfig: pytest.Config) -> Path:
    if importlib.util.find_spec("faster_whisper") is None:
        pytest.skip("faster-whisper not installed (.[whisper])")
    if not edge.reachable():
        pytest.skip("edge-tts service not reachable")
    cache = pytestconfig.cache
    assert cache is not None
    shared = cache.mkdir("whisper-models")
    target = whisper.models_dir(AppPaths.from_env())
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(shared, target_is_directory=True)
    return shared


def test_example_script_reads_into_the_library_and_verifies(
    shared_models: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config.save(Settings(stt=STTSettings(model_gpu=MODEL, model_cpu=MODEL)))

    assert main(["read", str(EXAMPLE), "--engine", "edge", "--verify"]) == 0
    out = capsys.readouterr().out
    print(out)  # the report, for the test log

    [entry] = Library.open().entries()
    assert entry.engine == "edge"
    assert entry.title == "Przykład – RSA i krzywe eliptyczne"
    assert (entry.dir / "script.txt").read_bytes() == EXAMPLE.read_bytes()
    chapters = json.loads(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(entry.audio_path)],
            check=True,
            capture_output=True,
        ).stdout
    )["chapters"]
    assert [chapter["tags"]["title"] for chapter in chapters] == ["RSA i krzywe eliptyczne"]
    assert entry.verify_match_pct is not None and entry.verify_match_pct >= MIN_MATCH_PCT
    assert (entry.dir / "verify.json").is_file()
