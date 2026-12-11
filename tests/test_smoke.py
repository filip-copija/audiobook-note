import shutil
import subprocess
import sys
from pathlib import Path

import platformdirs
import pytest

import notecast
from notecast import doctor
from notecast.cli import main
from notecast.log import LOG_FILE_NAME
from notecast.paths import APP_NAME, HOME_ENV_VAR, AppPaths


def test_version_module_entry_point() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "notecast", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == notecast.__version__ == "0.1.0"


def test_app_paths_use_notecast_home(isolated_home: Path) -> None:
    paths = AppPaths.from_env().ensure()
    assert paths.config_dir == isolated_home / "config"
    assert paths.log_dir == isolated_home / "logs"
    assert all(d.is_dir() and d.is_relative_to(isolated_home) for d in paths.all_dirs())


def test_app_paths_default_to_platform_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(HOME_ENV_VAR)
    paths = AppPaths.from_env()
    dirs = platformdirs.PlatformDirs(APP_NAME, appauthor=False)
    assert paths.config_dir == Path(dirs.user_config_dir)
    assert paths.cache_dir == Path(dirs.user_cache_dir)
    assert paths.log_dir == Path(dirs.user_log_dir)
    assert paths.library_dir.parent == Path(dirs.user_data_dir)


def test_doctor_fails_without_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], isolated_home: Path
) -> None:
    real_which = shutil.which
    monkeypatch.setattr(
        doctor.shutil, "which", lambda name: None if name == "ffmpeg" else real_which(name)
    )
    # The edge-tts check would open a real connection; it is optional either way.
    monkeypatch.setattr("notecast.tts.edge.reachable", lambda timeout_s=3.0: False)
    assert main(["doctor"]) == 1
    ffmpeg_row = next(line for line in capsys.readouterr().out.splitlines() if "ffmpeg" in line)
    assert ffmpeg_row.startswith("FAIL")
    assert (isolated_home / "logs" / LOG_FILE_NAME).is_file()


def test_optional_check_failure_does_not_fail_doctor() -> None:
    checks = [doctor.Check("a", True, ""), doctor.Check("b", False, "", required=False)]
    assert doctor.exit_code(checks) == 0
    assert doctor.format_table(checks).splitlines()[1].startswith("WARN")
