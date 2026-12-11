import subprocess
import sys
from pathlib import Path

import pytest

from notecast import cli
from notecast.ui import app


def test_gui_help_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "notecast", "gui", "--help"], capture_output=True, text=True
    )
    assert result.returncode == 0
    assert "FILE" in result.stdout and "script to read aloud at start" in result.stdout


def test_bare_notecast_without_gui_extra_prints_help_and_hint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "gui_available", lambda: False)
    assert cli.main([]) == 2
    err = capsys.readouterr().err
    assert "usage: notecast" in err and cli.GUI_HINT in err


def test_bare_notecast_opens_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path | None] = []
    monkeypatch.setattr(cli, "gui_available", lambda: True)
    monkeypatch.setattr(app, "run_app", lambda file=None: calls.append(file) or 0)
    assert cli.main([]) == 0
    assert calls == [None]


def test_gui_with_a_file(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path | None] = []
    monkeypatch.setattr(cli, "gui_available", lambda: True)
    monkeypatch.setattr(app, "run_app", lambda file=None: calls.append(file) or 0)
    assert cli.main(["gui", "skrypt.txt"]) == 0
    assert calls == [Path("skrypt.txt")]


def test_gui_without_extra_is_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "gui_available", lambda: False)
    assert cli.main(["gui"]) == 2
    assert cli.GUI_HINT in capsys.readouterr().err


def test_other_commands_still_need_a_command_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "gui_available", lambda: True)
    with pytest.raises(SystemExit):
        cli.main(["--no-such-flag"])
    assert "usage: notecast" in capsys.readouterr().err
