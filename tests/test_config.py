import dataclasses
import logging
from pathlib import Path

import pytest

from notecast import config
from notecast.config import ConfigError, Settings


def test_missing_file_gives_defaults() -> None:
    settings = config.load()
    assert settings == Settings()
    assert settings.tts.voice_female_edge == "pl-PL-ZofiaNeural"
    assert settings.tts.voice_male_piper == "pl_PL-bass-high"
    assert settings.stt.model_gpu == "large-v3-turbo"
    assert settings.sync.path == "notecast"
    assert settings.ui.language == "auto"


def test_round_trip(isolated_home: Path) -> None:
    changed = dataclasses.replace(
        Settings(),
        tts=dataclasses.replace(Settings().tts, rate_pct=15, m4b=True, paragraph_pause_s=0.8),
        sync=dataclasses.replace(Settings().sync, remote="gdrive", auto=True),
    )
    path = config.save(changed)
    assert path == isolated_home / "config" / "config.toml"
    assert config.load() == changed
    assert not list(path.parent.glob("*.tmp"))


def test_unknown_and_mistyped_keys_are_ignored(
    isolated_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text(
        '[tts]\nrate_pct = 10\nchapter_pause_s = 2\nm4b = "yes"\nfoo = 1\n[legacy]\nx = 1\n',
        encoding="utf-8",
    )
    with caplog.at_level(logging.WARNING, logger="notecast.config"):
        settings = config.load()
    assert settings.tts.rate_pct == 10
    assert settings.tts.chapter_pause_s == 2.0
    assert settings.tts.m4b is False
    assert "tts.foo" in caplog.text
    assert "[legacy]" in caplog.text
    assert "tts.m4b" in caplog.text


def test_invalid_toml_raises(isolated_home: Path) -> None:
    path = config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text("[tts\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        config.load()


def test_no_secret_fields() -> None:
    names = {key for section in Settings().to_dict().values() for key in section}
    assert not any(word in name for name in names for word in ("key", "token", "password"))


def test_library_dir_round_trip(isolated_home: Path) -> None:
    assert Settings().library.dir == ""
    custom = dataclasses.replace(Settings(), library=config.LibrarySettings(dir="/media/nagrania"))
    config.save(custom)
    assert config.load().library.dir == "/media/nagrania"


def test_old_azure_region_still_loads(
    isolated_home: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = config.config_path()
    path.parent.mkdir(parents=True)
    path.write_text('[stt]\nmodel_cpu = "base"\nazure_region = "westeurope"\n', encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="notecast.config"):
        settings = config.load()
    assert settings.stt.model_cpu == "base"
    assert not hasattr(settings.stt, "azure_region")
    assert "stt.azure_region" in caplog.text


def test_old_config_gets_the_new_ui_defaults(isolated_home: Path) -> None:
    path = isolated_home / "config" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('[ui]\nlanguage = "auto"\n\n[sync]\nremote = "chmura"\n', encoding="utf-8")
    settings = config.load()
    assert (settings.ui.close_to_tray, settings.ui.mini_on_top, settings.ui.autostart) == (
        True,
        True,
        False,
    )
    assert settings.sync.remote == "chmura"
    changed = dataclasses.replace(
        settings, ui=dataclasses.replace(settings.ui, close_to_tray=False, autostart=True)
    )
    config.save(changed)
    assert config.load() == changed
    assert "close_to_tray = false" in path.read_text(encoding="utf-8")
