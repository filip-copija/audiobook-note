import dataclasses
from pathlib import Path

import pytest

from notecast import config, doctor, sync
from notecast.config import Settings, STTSettings, SyncSettings, TTSSettings
from notecast.library import Library
from notecast.paths import AppPaths
from notecast.stt import whisper
from notecast.tts import edge, piper


@pytest.fixture
def paths() -> AppPaths:
    return AppPaths.from_env().ensure()


def test_cuda_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 2)
    check = doctor.check_cuda()
    assert (check.ok, check.required) == (True, False)
    assert "2 device(s)" in check.detail
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    check = doctor.check_cuda()
    assert (check.ok, check.required) == (False, False)
    assert "CPU" in check.detail


@pytest.mark.parametrize(
    ("gpus", "cached", "ok", "detail"),
    [
        (1, True, True, "large-v3-turbo (cuda) cached"),
        (0, True, True, "small (cpu) cached"),
        (0, False, False, "small (cpu) not downloaded"),
    ],
)
def test_whisper_model_check(
    monkeypatch: pytest.MonkeyPatch,
    paths: AppPaths,
    gpus: int,
    cached: bool,
    ok: bool,
    detail: str,
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(whisper.WhisperEngine, "is_installed", staticmethod(lambda: True))
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: gpus)
    monkeypatch.setattr(whisper, "model_cached", lambda model, p: seen.append(model) or cached)
    check = doctor.check_whisper_model(Settings(), paths)
    assert (check.ok, check.required) == (ok, False)
    assert check.detail.startswith(detail)
    assert len(seen) == 1


def test_whisper_model_check_without_package_or_bad_device(
    monkeypatch: pytest.MonkeyPatch, paths: AppPaths
) -> None:
    monkeypatch.setattr(whisper.WhisperEngine, "is_installed", staticmethod(lambda: False))
    assert "not installed" in doctor.check_whisper_model(Settings(), paths).detail
    monkeypatch.setattr(whisper.WhisperEngine, "is_installed", staticmethod(lambda: True))
    bad = dataclasses.replace(Settings(), stt=STTSettings(device="tpu"))
    check = doctor.check_whisper_model(bad, paths)
    assert not check.ok and "unknown device" in check.detail


def test_library_check_ok(paths: AppPaths) -> None:
    check = doctor.check_library(Settings(), paths)
    assert check.ok and check.required
    assert check.detail.startswith("0 entries, integrity ok")


def test_library_check_damaged(monkeypatch: pytest.MonkeyPatch, paths: AppPaths) -> None:
    monkeypatch.setattr(Library, "quick_check", lambda self: "*** in database main ***")
    check = doctor.check_library(Settings(), paths)
    assert not check.ok and "database damaged" in check.detail


def test_library_check_unreadable(paths: AppPaths) -> None:
    db = paths.data_dir / "library.db"
    db.write_bytes(b"this is not a database" * 100)
    check = doctor.check_library(Settings(), paths)
    assert not check.ok and check.required
    assert "cannot open the library" in check.detail


def test_config_check(paths: AppPaths) -> None:
    check, settings = doctor.check_config(paths)
    assert check.ok and "defaults" in check.detail and settings == Settings()
    config.save(Settings())
    assert doctor.check_config(paths)[0].detail == str(config.config_path(paths))
    config.config_path(paths).write_text("[stt\n", encoding="utf-8")
    check, settings = doctor.check_config(paths)
    assert not check.ok and settings == Settings()


def test_run_checks_includes_new_rows(monkeypatch: pytest.MonkeyPatch, paths: AppPaths) -> None:
    monkeypatch.setattr(whisper, "cuda_device_count", lambda: 0)
    monkeypatch.setattr(sync, "rclone_path", lambda: None)
    monkeypatch.setattr(edge, "reachable", lambda timeout_s=3.0: False)
    checks = doctor.run_checks(paths)
    names = [check.name for check in checks]
    assert names[-7:] == [
        "config", "library", "edge-tts", "piper voices", "cuda", "whisper model", "rclone",
    ]  # fmt: skip
    assert all(not check.required for check in checks[-5:])


def test_edge_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(edge, "reachable", lambda timeout_s=3.0: True)
    check = doctor.check_edge()
    assert (check.ok, check.required) == (True, False)
    assert check.detail == f"{edge.SERVICE_HOST} reachable"
    monkeypatch.setattr(edge, "reachable", lambda timeout_s=3.0: False)
    check = doctor.check_edge()
    assert (check.ok, check.required) == (False, False)
    assert "not reachable" in check.detail and "Piper" in check.detail
    assert doctor.exit_code([check]) == 0


@pytest.mark.parametrize(
    ("installed", "present", "ok", "detail"),
    [
        (True, {"pl_PL-gosia-medium", "pl_PL-bass-high"}, True,
         "pl_PL-gosia-medium, pl_PL-bass-high downloaded"),
        (True, {"pl_PL-gosia-medium"}, False, "not downloaded: pl_PL-bass-high;"),
        (True, set(), False, "not downloaded: pl_PL-gosia-medium, pl_PL-bass-high;"),
        (False, set(), False, "piper-tts not installed"),
    ],
)  # fmt: skip
def test_piper_voices_check(
    monkeypatch: pytest.MonkeyPatch,
    paths: AppPaths,
    installed: bool,
    present: set[str],
    ok: bool,
    detail: str,
) -> None:
    seen: list[AppPaths | None] = []

    def voice_present(voice: str, paths: AppPaths | None = None) -> bool:
        seen.append(paths)
        return voice in present

    monkeypatch.setattr(piper, "package_installed", lambda: installed)
    monkeypatch.setattr(piper, "voice_present", voice_present)
    check = doctor.check_piper_voices(Settings(), paths)
    assert (check.ok, check.required) == (ok, False)
    assert detail in check.detail
    assert set(seen) <= {paths}


def test_piper_voices_check_includes_the_lector_voice(
    monkeypatch: pytest.MonkeyPatch, paths: AppPaths
) -> None:
    monkeypatch.setattr(piper, "package_installed", lambda: True)
    monkeypatch.setattr(piper, "voice_present", lambda voice, paths=None: False)
    settings = Settings(tts=TTSSettings(lector_voice_piper="pl_PL-darkman-medium",
                                        voice_male_piper="pl_PL-darkman-medium"))  # fmt: skip
    check = doctor.check_piper_voices(settings, paths)
    assert "not downloaded: pl_PL-darkman-medium, pl_PL-gosia-medium;" in check.detail


def test_rclone_check_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync, "version", lambda: "v1.60.1")
    check = doctor.check_rclone(Settings())
    assert (check.ok, check.required) == (True, False)
    assert check.detail == "v1.60.1; no remote set (sync.remote)"
    settings = Settings(sync=SyncSettings(remote="gdrive:", path="notecast", auto=True))
    assert doctor.check_rclone(settings).detail == (
        "v1.60.1; remote gdrive:notecast, automatic upload"
    )
    settings = Settings(sync=SyncSettings(remote="nc", path="a"))
    assert doctor.check_rclone(settings).detail.endswith("remote nc:a, manual upload")


def test_rclone_check_missing_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, paths: AppPaths, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sync, "rclone_path", lambda: None)
    check = doctor.check_rclone(Settings())
    assert (check.ok, check.required) == (False, False)
    assert "https://rclone.org" in check.detail
    monkeypatch.setattr(edge, "reachable", lambda timeout_s=3.0: False)
    rows = doctor.run_checks(paths)
    assert doctor.format_table(rows).splitlines()[-1].startswith("WARN  rclone")
    # A missing optional rclone never fails doctor on its own.
    assert doctor.exit_code([doctor.check_python(), check]) == 0


def test_rclone_check_broken_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> str:
        raise sync.SyncError("cannot run rclone: exec format error")

    monkeypatch.setattr(sync, "rclone_path", lambda: "/usr/bin/rclone")
    monkeypatch.setattr(sync, "version", broken)
    check = doctor.check_rclone(Settings())
    assert (check.ok, check.required, check.detail) == (
        False,
        False,
        "cannot run rclone: exec format error",
    )


def test_library_check_uses_custom_dir(tmp_path: Path, paths: AppPaths) -> None:
    settings = dataclasses.replace(
        Settings(), library=config.LibrarySettings(dir=str(tmp_path / "x"))
    )
    assert doctor.check_library(settings, paths).detail.endswith(f"({tmp_path / 'x'})")
