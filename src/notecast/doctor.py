"""Health checks behind ``notecast doctor``."""

from __future__ import annotations

import dataclasses
import logging
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import TextIO

from notecast.paths import AppPaths

MIN_PYTHON = (3, 11)
_VERSION_TIMEOUT_S = 10

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Check:
    """Result of one health check.

    Attributes:
        name: Short label shown in the table.
        ok: Whether the check passed.
        detail: Version, location or a hint on how to fix it.
        required: Whether a failure makes ``doctor`` exit non-zero.
    """

    name: str
    ok: bool
    detail: str
    required: bool = True


def check_python(min_version: tuple[int, int] = MIN_PYTHON) -> Check:
    """Checks that the interpreter is new enough."""
    ok = sys.version_info[:2] >= min_version
    detail = platform.python_version()
    if not ok:
        detail += f" (needs >= {'.'.join(map(str, min_version))})"
    return Check("python", ok, detail)


def check_binary(name: str) -> Check:
    """Checks that an ffmpeg-style tool is on PATH and reports its version.

    Args:
        name: Executable that understands ``-version`` (``ffmpeg``, ``ffprobe``).

    Returns:
        The check result; the detail holds the version and path, or a hint.
    """
    path = shutil.which(name)
    if path is None:
        return Check(name, False, "not found on PATH; install ffmpeg (it ships ffprobe too)")
    try:
        result = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            timeout=_VERSION_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check(name, False, f"cannot run {path}: {exc}")
    if result.returncode != 0:
        return Check(name, False, f"{path} -version exited with {result.returncode}")
    first_line = result.stdout.partition("\n")[0].split()
    # The banner reads "<name> version <x> Copyright ...".
    version = first_line[2] if len(first_line) > 2 else "unknown version"
    return Check(name, True, f"{version} ({path})")


def check_dirs_writable(paths: AppPaths) -> Check:
    """Checks that every app directory exists or can be created, and is writable."""
    try:
        paths.ensure()
        for directory in paths.all_dirs():
            with tempfile.TemporaryFile(dir=directory):
                pass
    except OSError as exc:
        return Check("app dirs", False, f"not writable: {exc}")
    return Check("app dirs", True, f"{len(paths.all_dirs())} dirs writable")


def run_checks(paths: AppPaths) -> list[Check]:
    """Runs every health check in display order."""
    return [
        check_python(),
        check_binary("ffmpeg"),
        check_binary("ffprobe"),
        check_dirs_writable(paths),
    ]


def format_table(checks: list[Check]) -> str:
    """Formats checks as an aligned table of status, name and detail."""

    def status(check: Check) -> str:
        if check.ok:
            return "OK"
        return "FAIL" if check.required else "WARN"

    name_width = max((len(check.name) for check in checks), default=0)
    return "\n".join(
        f"{status(check):<4}  {check.name:<{name_width}}  {check.detail}" for check in checks
    )


def exit_code(checks: list[Check]) -> int:
    """Returns 1 if a required check failed, else 0."""
    return int(any(check.required and not check.ok for check in checks))


def run_doctor(paths: AppPaths | None = None, out: TextIO | None = None) -> int:
    """Runs all checks, prints the table and returns the exit code.

    Args:
        paths: App directories; None builds them from the environment.
        out: Stream for the table; defaults to stdout.

    Returns:
        The process exit code (see ``exit_code``).
    """
    checks = run_checks(paths or AppPaths.from_env())
    print(format_table(checks), file=out or sys.stdout)
    for check in checks:
        logger.info("doctor %s ok=%s: %s", check.name, check.ok, check.detail)
    return exit_code(checks)
