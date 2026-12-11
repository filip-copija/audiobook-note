from pathlib import Path

import pytest

from notecast import library
from notecast.cli import main
from notecast.library import Library


@pytest.fixture(autouse=True)
def no_system_trash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library, "_system_trash", lambda path: False)


@pytest.fixture
def entries(tmp_path: Path) -> list[library.Entry]:
    lib = Library.open()
    made = []
    for title, duration in (("Łódź nocą", 3725.0), ("algorytmy", 61.0)):
        audio = tmp_path / f"{duration}.mp3"
        audio.write_bytes(b"audio")
        made.append(lib.add_entry("tts", title, audio, duration_s=duration, engine="edge"))
    lib.close()
    return made


def test_list_search_and_sort(
    entries: list[library.Entry], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["library", "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [entries[1].id, entries[0].id]
    assert lines[1].endswith("1:02:05  off      Łódź nocą")
    assert lines[0].split()[1:3] == ["tts", "1:01"]

    assert main(["library", "list", "ŁÓDŹ"]) == 0
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [entries[0].id]
    assert main(["library", "list", "--sort", "title", "--asc"]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith("algorytmy")
    assert main(["library", "list", "--kind", "transcript"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "no entries" in captured.err


def test_show_rename_export_rm(
    entries: list[library.Entry], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entry = entries[0]
    assert main(["library", "show", entry.id]) == 0
    lines = capsys.readouterr().out.splitlines()
    shown = dict((line.split(None, 1) + [""])[:2] for line in lines)
    assert shown["title"] == "Łódź nocą" and shown["dir"] == str(entry.dir)

    assert main(["library", "rename", entry.id, "Nowy tytuł"]) == 0
    assert Library.open().get(entry.id).title == "Nowy tytuł"

    dest = tmp_path / "eksport"
    assert main(["library", "export", entry.id, str(dest)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == str(dest / "Nowy tytuł.mp3")

    assert main(["library", "rm", entry.id]) == 0
    assert [e.id for e in Library.open().entries()] == [entries[1].id]
    assert not entry.dir.exists()


def test_unknown_id(entries: list[library.Entry], capsys: pytest.CaptureFixture[str]) -> None:
    for action in (["show", "nope"], ["rename", "nope", "x"], ["rm", "nope"]):
        assert main(["library", *action]) == 1
        assert "no library entry with id 'nope'" in capsys.readouterr().err


def test_rename_to_blank(entries: list[library.Entry], capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["library", "rename", entries[0].id, " "]) == 1
    assert "title must not be empty" in capsys.readouterr().err


def test_action_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["library"])
