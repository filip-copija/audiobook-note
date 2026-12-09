"""Per-user application directories."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path

import platformdirs

APP_NAME = "notecast"
HOME_ENV_VAR = "NOTECAST_HOME"


@dataclasses.dataclass(frozen=True)
class AppPaths:
    """Directories the app reads from and writes to.

    Attributes:
        config_dir: Holds ``config.toml``.
        data_dir: Holds app state such as the lock file.
        library_dir: Holds the SQLite library and its entry folders.
        cache_dir: Holds re-creatable files such as synthesized lines.
        models_dir: Holds downloaded voice and speech models.
        log_dir: Holds the rotating log file.
    """

    config_dir: Path
    data_dir: Path
    library_dir: Path
    cache_dir: Path
    models_dir: Path
    log_dir: Path

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> AppPaths:
        """Builds the paths from platform defaults or ``NOTECAST_HOME``.

        Args:
            environ: Environment to read; defaults to ``os.environ``.

        Returns:
            The platform's standard per-user folders, or subfolders of
            ``NOTECAST_HOME`` when it is set (tests and portable installs).
        """
        env = os.environ if environ is None else environ
        if home := env.get(HOME_ENV_VAR):
            base = Path(home).expanduser()
            return cls(
                config_dir=base / "config",
                data_dir=base / "data",
                library_dir=base / "library",
                cache_dir=base / "cache",
                models_dir=base / "models",
                log_dir=base / "logs",
            )
        # appauthor=False keeps Windows paths free of a vendor folder.
        dirs = platformdirs.PlatformDirs(APP_NAME, appauthor=False)
        data_dir = Path(dirs.user_data_dir)
        return cls(
            config_dir=Path(dirs.user_config_dir),
            data_dir=data_dir,
            library_dir=data_dir / "library",
            cache_dir=Path(dirs.user_cache_dir),
            models_dir=data_dir / "models",
            log_dir=Path(dirs.user_log_dir),
        )

    def all_dirs(self) -> tuple[Path, ...]:
        """Returns every directory, in field order."""
        return tuple(getattr(self, field.name) for field in dataclasses.fields(self))

    def ensure(self) -> AppPaths:
        """Creates every directory that does not exist yet.

        Returns:
            This instance, so calls can be chained.
        """
        for directory in self.all_dirs():
            directory.mkdir(parents=True, exist_ok=True)
        return self
