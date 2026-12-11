"""Health checks behind ``notecast doctor``."""

from __future__ import annotations

import dataclasses
import logging
import platform
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import TextIO

from notecast import config, sync
from notecast.config import ConfigError, Settings
from notecast.library import Library
from notecast.paths import AppPaths
from notecast.stt import whisper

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


def check_config(paths: AppPaths) -> tuple[Check, Settings]:
    """Checks that ``config.toml`` parses; returns the settings (defaults if it does not)."""
    try:
        settings = config.load(paths)
    except ConfigError as exc:
        return Check("config", False, f"{exc}; fix or delete the file"), Settings()
    path = config.config_path(paths)
    detail = str(path) if path.exists() else "no config.toml yet; using defaults"
    return Check("config", True, detail), settings


def check_edge() -> Check:
    """Checks that the online edge-tts service answers (optional: Piper reads offline)."""
    from notecast.tts import edge  # Lazy: edge-tts and aiohttp are slow to import.

    if edge.reachable():
        return Check("edge-tts", True, f"{edge.SERVICE_HOST} reachable", False)
    detail = f"{edge.SERVICE_HOST} not reachable (offline?); engine auto reads with Piper"
    return Check("edge-tts", False, detail, False)


def check_piper_voices(settings: Settings, paths: AppPaths) -> Check:
    """Checks that piper-tts is installed and the configured Piper voices are downloaded."""
    from notecast.tts import piper

    if not piper.package_installed():
        return Check("piper voices", False, f"piper-tts not installed; {piper.INSTALL_HINT}", False)
    tts = settings.tts
    voices = list(
        dict.fromkeys(
            voice
            for voice in (tts.lector_voice_piper, tts.voice_female_piper, tts.voice_male_piper)
            if voice
        )
    )
    missing = [voice for voice in voices if not piper.voice_present(voice, paths)]
    if missing:
        detail = f"not downloaded: {', '.join(missing)}; the first offline read downloads them"
        return Check("piper voices", False, detail, False)
    return Check("piper voices", True, f"{', '.join(voices)} downloaded", False)


def check_cuda() -> Check:
    """Reports whether CTranslate2 sees an NVIDIA GPU (optional: CPU works too)."""
    count = whisper.cuda_device_count()
    if count == 0:
        return Check("cuda", False, "no CUDA device; Whisper runs on the CPU (int8)", False)
    return Check("cuda", True, f"{count} device(s); Whisper uses float16 on the GPU", False)


def check_whisper_model(settings: Settings, paths: AppPaths) -> Check:
    """Checks that the Whisper model for the configured device is downloaded."""
    if not whisper.WhisperEngine.is_installed():
        return Check("whisper model", False, "faster-whisper not installed: .[whisper]", False)
    try:
        device = whisper.resolve_device(settings.stt.device)
    except ValueError as exc:
        return Check("whisper model", False, str(exc), False)
    model = settings.stt.model_gpu if device == "cuda" else settings.stt.model_cpu
    if whisper.model_cached(model, paths):
        return Check("whisper model", True, f"{model} ({device}) cached", False)
    detail = f"{model} ({device}) not downloaded; the first transcription downloads it"
    return Check("whisper model", False, detail, False)


def check_library(settings: Settings, paths: AppPaths) -> Check:
    """Opens the library (creating it if needed) and runs ``PRAGMA quick_check``."""
    try:
        with Library.open(settings, paths) as library:
            result = library.quick_check()
            count = len(library.entries())
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        return Check("library", False, f"cannot open the library: {exc}")
    if result != "ok":
        return Check("library", False, f"database damaged: {result}")
    return Check("library", True, f"{count} entries, integrity ok ({library.root})")


def check_rclone(settings: Settings) -> Check:
    """Reports the rclone version and the upload settings (optional: only cloud upload needs it).

    The remotes themselves are not listed: that reads the user's rclone config,
    which ``notecast sync remotes`` does on request.
    """
    remote = settings.sync.remote.strip()
    if remote:
        mode = "automatic" if settings.sync.auto else "manual"
        target = f"remote {remote.removesuffix(':')}:{settings.sync.path}, {mode} upload"
    else:
        target = "no remote set (sync.remote)"
    if sync.rclone_path() is None:
        return Check(
            "rclone",
            False,
            "not found; install it to upload to the cloud: https://rclone.org",
            False,
        )
    try:
        version = sync.version()
    except sync.SyncError as exc:
        return Check("rclone", False, str(exc), False)
    return Check("rclone", True, f"{version}; {target}", False)


def run_checks(paths: AppPaths) -> list[Check]:
    """Runs every health check in display order."""
    config_check, settings = check_config(paths)
    return [
        check_python(),
        check_binary("ffmpeg"),
        check_binary("ffprobe"),
        check_dirs_writable(paths),
        config_check,
        check_library(settings, paths),
        check_edge(),
        check_piper_voices(settings, paths),
        check_cuda(),
        check_whisper_model(settings, paths),
        check_rclone(settings),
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
