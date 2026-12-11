"""Start Notecast with the desktop session (XDG autostart entry).

Turning autostart on writes ``$XDG_CONFIG_HOME/autostart/notecast.desktop``
whose ``Exec`` runs the same ``notecast`` launcher that is running now, with
``gui``; turning it off removes that file. Nothing else is written, and only
when the user asks for it.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path

DESKTOP_FILE_NAME = "notecast.desktop"
AUTOSTART_DIR = "autostart"
_EXEC_SPECIAL = ('"', "`", "$", "\\")

logger = logging.getLogger(__name__)


class AutostartUnsupported(RuntimeError):
    """This platform has no XDG autostart folder."""


def supported() -> bool:
    """Returns whether XDG autostart applies here (Linux and other free desktops)."""
    return sys.platform.startswith(("linux", "freebsd", "openbsd"))


def desktop_path(environ: Mapping[str, str] | None = None) -> Path:
    """Returns where the autostart entry lives: ``$XDG_CONFIG_HOME/autostart/notecast.desktop``."""
    env = os.environ if environ is None else environ
    base = env.get("XDG_CONFIG_HOME", "").strip()
    # The XDG spec says a relative value is invalid and must be ignored.
    root = Path(base) if base and Path(base).is_absolute() else Path.home() / ".config"
    return root / AUTOSTART_DIR / DESKTOP_FILE_NAME


def launcher_argv() -> list[str]:
    """Returns the command that starts this installation's window.

    The ``notecast`` script that is running now, when it is one; otherwise
    the current interpreter with ``-m notecast`` (a development checkout).
    """
    script = Path(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if script is not None and script.name == "notecast" and script.exists():
        return [str(script.resolve()), "gui"]
    return [sys.executable, "-m", "notecast", "gui"]


def desktop_entry(argv: list[str]) -> str:
    """Returns the ``.desktop`` file text for an autostart entry running ``argv``."""
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Name=Notecast",
        "Comment=Czyta notatki na głos i przechowuje nagrania",
        f"Exec={' '.join(_quote(arg) for arg in argv)}",
        "Terminal=false",
        "X-GNOME-Autostart-enabled=true",
    ]
    return "\n".join(lines) + "\n"


def is_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Returns whether the autostart entry exists."""
    return desktop_path(environ).is_file()


def set_enabled(
    enabled: bool, environ: Mapping[str, str] | None = None, argv: list[str] | None = None
) -> Path:
    """Writes or removes the autostart entry.

    Args:
        enabled: Write the entry (True) or remove it (False).
        environ: Environment for ``XDG_CONFIG_HOME``; None uses ``os.environ``.
        argv: Command to start; None uses ``launcher_argv()``.

    Returns:
        The entry's path (it no longer exists after turning autostart off).

    Raises:
        AutostartUnsupported: On a platform without XDG autostart.
        OSError: If the file cannot be written or removed.
    """
    if not supported():
        raise AutostartUnsupported(sys.platform)
    path = desktop_path(environ)
    if not enabled:
        path.unlink(missing_ok=True)
        logger.info("autostart off: removed %s", path)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(desktop_entry(argv or launcher_argv()), encoding="utf-8")
    os.replace(tmp, path)
    logger.info("autostart on: wrote %s", path)
    return path


def _quote(arg: str) -> str:
    """Quotes one ``Exec`` argument as the Desktop Entry spec asks.

    ``%`` starts a field code, so it is doubled. A quoted argument escapes the
    reserved characters (``_EXEC_SPECIAL``) with a backslash, and then the
    string-level rule doubles every backslash again.
    """
    arg = arg.replace("%", "%%")
    if arg and not any(c.isspace() or c in _EXEC_SPECIAL or c in "'<>~|&;*?#()" for c in arg):
        return arg
    escaped = "".join(f"\\{c}" if c in _EXEC_SPECIAL else c for c in arg)
    return f'"{escaped}"'.replace("\\", "\\\\")
