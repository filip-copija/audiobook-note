"""User settings stored in ``config.toml``.

Secrets never live here; see ``notecast.secrets``.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

import tomli_w

from notecast.paths import AppPaths

CONFIG_FILE_NAME = "config.toml"

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """The config file exists but cannot be read as TOML."""


@dataclasses.dataclass(frozen=True)
class TTSSettings:
    """Speech synthesis settings.

    ``lector_voice_<engine>``, when set, reads every ``L:`` line whatever
    ``GLOSY`` says; empty means the script's ``GLOSY`` role picks the voice.
    """

    engine: str = "auto"
    lector_voice_edge: str = "pl-PL-MarekNeural"
    lector_voice_piper: str = ""
    voice_female_edge: str = "pl-PL-ZofiaNeural"
    voice_male_edge: str = "pl-PL-MarekNeural"
    voice_female_piper: str = "pl_PL-gosia-medium"
    voice_male_piper: str = "pl_PL-bass-high"
    rate_pct: int = 0
    paragraph_pause_s: float = 0.6
    chapter_pause_s: float = 1.5
    m4b: bool = False


@dataclasses.dataclass(frozen=True)
class STTSettings:
    """Transcription settings (local Whisper)."""

    engine: str = "whisper"
    model_gpu: str = "large-v3-turbo"
    model_cpu: str = "small"
    device: str = "auto"
    language: str = "pl"


@dataclasses.dataclass(frozen=True)
class LibrarySettings:
    """Library settings.

    Attributes:
        dir: Folder for the entry folders; empty means ``AppPaths.library_dir``.
            The SQLite index always stays in the data dir.
    """

    dir: str = ""


@dataclasses.dataclass(frozen=True)
class SyncSettings:
    """rclone sync settings."""

    remote: str = ""
    path: str = "notecast"
    auto: bool = False


@dataclasses.dataclass(frozen=True)
class UISettings:
    """User interface settings.

    Attributes:
        language: UI language (only Polish exists so far).
        close_to_tray: Closing the main window hides it to the tray (when a
            tray is available) instead of quitting.
        mini_on_top: Keep the mini radio above other windows (where the
            window system allows it).
        autostart: Start with the desktop session (an autostart entry exists).
    """

    language: str = "auto"
    close_to_tray: bool = True
    mini_on_top: bool = True
    autostart: bool = False


@dataclasses.dataclass(frozen=True)
class Settings:
    """All user settings, one section per TOML table."""

    tts: TTSSettings = dataclasses.field(default_factory=TTSSettings)
    stt: STTSettings = dataclasses.field(default_factory=STTSettings)
    library: LibrarySettings = dataclasses.field(default_factory=LibrarySettings)
    sync: SyncSettings = dataclasses.field(default_factory=SyncSettings)
    ui: UISettings = dataclasses.field(default_factory=UISettings)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Returns the settings as nested plain dicts (TOML and JSON friendly)."""
        return dataclasses.asdict(self)


def config_path(paths: AppPaths | None = None) -> Path:
    """Returns the location of ``config.toml``."""
    return (paths or AppPaths.from_env()).config_dir / CONFIG_FILE_NAME


def load(paths: AppPaths | None = None) -> Settings:
    """Loads settings, falling back to defaults for anything missing.

    Unknown sections or keys, and values of the wrong type, are ignored with a
    warning so an older or hand-edited file never stops the app.

    Args:
        paths: App directories; None builds them from the environment.

    Returns:
        The settings; all defaults if the file does not exist.

    Raises:
        ConfigError: If the file exists but is not valid TOML.
    """
    path = config_path(paths)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        return Settings()
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc

    defaults = Settings()
    sections: dict[str, Any] = {}
    for name, values in data.items():
        if not hasattr(defaults, name) or not isinstance(values, dict):
            logger.warning("config: ignoring unknown section [%s]", name)
            continue
        sections[name] = _merge_section(name, getattr(defaults, name), values)
    return dataclasses.replace(defaults, **sections)


def _merge_section(name: str, default: Any, values: dict[str, Any]) -> Any:
    known = {field.name for field in dataclasses.fields(default)}
    updates: dict[str, Any] = {}
    for key, value in values.items():
        if key not in known:
            logger.warning("config: ignoring unknown key %s.%s", name, key)
            continue
        expected = type(getattr(default, key))
        # TOML writes 1.0 as a float but a hand-edited "1" as an int; both are fine.
        if expected is float and type(value) is int:
            value = float(value)
        if type(value) is not expected:
            logger.warning(
                "config: %s.%s should be %s, got %r; using the default",
                name,
                key,
                expected.__name__,
                value,
            )
            continue
        updates[key] = value
    return dataclasses.replace(default, **updates)


def save(settings: Settings, paths: AppPaths | None = None) -> Path:
    """Writes settings to ``config.toml`` atomically.

    Args:
        settings: Settings to store.
        paths: App directories; None builds them from the environment.

    Returns:
        The path written.
    """
    path = config_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and rename, so a crash never leaves half a config.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".config-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as file:
            tomli_w.dump(settings.to_dict(), file)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return path
