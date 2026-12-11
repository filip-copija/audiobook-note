"""Autostart entry: where it goes, what it runs, and that turning it off removes it."""

import sys
from pathlib import Path

import pytest

from notecast import autostart


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    # Also in the real environment, so nothing can reach the user's autostart folder.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    return {"XDG_CONFIG_HOME": str(tmp_path / "cfg")}


def test_path_follows_xdg_config_home(env: dict[str, str], tmp_path: Path) -> None:
    assert autostart.desktop_path(env) == tmp_path / "cfg" / "autostart" / "notecast.desktop"
    # A relative value is invalid per the XDG spec and falls back to ~/.config.
    fallback = autostart.desktop_path({"XDG_CONFIG_HOME": "wzgledny"})
    assert fallback == Path.home() / ".config" / "autostart" / "notecast.desktop"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="XDG autostart")
def test_turn_on_and_off(env: dict[str, str]) -> None:
    argv = ["/opt/narzędzia/bin/notecast", "gui"]
    path = autostart.set_enabled(True, env, argv)
    assert autostart.is_enabled(env)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "[Desktop Entry]"
    assert "Type=Application" in lines and "Name=Notecast" in lines
    assert "Exec=/opt/narzędzia/bin/notecast gui" in lines
    assert "X-GNOME-Autostart-enabled=true" in lines
    assert not list(path.parent.glob(".*.tmp"))
    autostart.set_enabled(False, env)
    assert not path.exists() and not autostart.is_enabled(env)
    autostart.set_enabled(False, env)  # already off: nothing to do


def test_exec_quoting() -> None:
    entry = autostart.desktop_entry(["/home/a b/.venv/bin/python", "-m", "notecast", "gui"])
    assert 'Exec="/home/a b/.venv/bin/python" -m notecast gui' in entry
    entry = autostart.desktop_entry(['/x/100%"$`\\', "gui"])
    # % doubled; " $ ` \\ escaped inside quotes; then every backslash doubled again.
    assert 'Exec="/x/100%%\\\\"\\\\$\\\\`\\\\\\\\" gui' in entry


def test_launcher_is_the_running_notecast_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = tmp_path / "bin" / "notecast"
    script.parent.mkdir()
    script.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(script)])
    assert autostart.launcher_argv() == [str(script.resolve()), "gui"]
    monkeypatch.setattr(sys, "argv", ["/usr/lib/python3/pytest"])
    assert autostart.launcher_argv() == [sys.executable, "-m", "notecast", "gui"]


def test_unsupported_platform(env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(autostart.sys, "platform", "win32")
    assert autostart.supported() is False
    with pytest.raises(autostart.AutostartUnsupported):
        autostart.set_enabled(True, env)
