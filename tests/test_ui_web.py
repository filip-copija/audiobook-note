import html.parser
import json
import re
from pathlib import Path

import pytest

from notecast import script_parser
from notecast.script_parser import ScriptError, parse, parse_file

WEB = Path(__file__).resolve().parents[1] / "src" / "notecast" / "ui" / "web"
TEXT_FILES = sorted(p for p in WEB.rglob("*") if p.suffix in {".html", ".css", ".js", ".svg"})

# One script per parser issue code; the test below checks the table covers every code.
HEAD = "# TYTUL: T\n"
SAMPLES = {
    "title_missing": "# TRYB: lektor\nL: a\n",
    "header_late": HEAD + "L: a\n# TRYB: lektor\n",
    "header_format": HEAD + "# bez dwukropka\nL: a\n",
    "header_key": HEAD + "# AUTOR: x\nL: a\n",
    "header_duplicate": HEAD + "# TYTUL: U\nL: a\n",
    "mode": HEAD + "# TRYB: radio\nL: a\n",
    "version": HEAD + "# WERSJA: 2\nL: a\n",
    "voices_format": HEAD + "# GLOSY: L=dziecko\nL: a\n",
    "voices_duplicate": HEAD + "# GLOSY: L=zenski, L=meski\nL: a\n",
    "voices_empty": HEAD + "# GLOSY:\nL: a\n",
    "speaker_unknown": HEAD + "B: a\n",
    "utterance_empty": HEAD + "L:\n",
    "chapter_empty": HEAD + "[ROZDZIAL: ]\nL: a\n",
    "tag_diacritics": HEAD + "[ROZDZIAŁ: X]\nL: a\n",
    "tag_unknown": HEAD + "[MUZYKA: x]\nL: a\n",
    "pause_comma": HEAD + "[PAUZA: 1,5]\nL: a\n",
    "pause_nan": HEAD + "[PAUZA: dwa]\nL: a\n",
    "pause_range": HEAD + "[PAUZA: 99]\nL: a\n",
    "line_unknown": HEAD + "tekst bez mówcy\n",
}


def _i18n() -> dict[str, str]:
    text = (WEB / "js" / "i18n.js").read_text(encoding="utf-8")
    data = json.loads(text.rsplit("NOTECAST_I18N =", 1)[1].strip().rstrip(";"))
    strings: dict[str, str] = data["pl"]
    return strings


def _emitted_params(tmp_path: Path) -> dict[str, set[str]]:
    emitted: dict[str, set[str]] = {}
    scripts = [(code, lambda text=text: parse(text)) for code, text in SAMPLES.items()]
    bad = tmp_path / "bad.txt"
    bad.write_bytes(HEAD.encode() + b"L: \xff\xfe\n")
    scripts.append(("encoding", lambda: parse_file(bad)))
    for code, run in scripts:
        with pytest.raises(ScriptError) as caught:
            run()
        for issue in caught.value.issues:
            emitted.setdefault(issue.code, set()).update(issue.params)
        assert code in {issue.code for issue in caught.value.issues}, code
    return emitted


def test_i18n_is_json_after_the_assignment() -> None:
    strings = _i18n()
    assert strings["app.name"] == "Notecast" and "soon" not in strings
    assert not [key for key in strings if key.startswith("mock")]


def test_every_parser_code_has_message_and_fix(tmp_path: Path) -> None:
    strings = _i18n()
    codes = set(script_parser.MESSAGES)
    assert codes == set(_emitted_params(tmp_path)), "SAMPLES must trigger every parser code"
    missing = [
        f"err.{c}{s}" for c in sorted(codes) for s in ("", ".fix") if f"err.{c}{s}" not in strings
    ]
    assert missing == []


def test_placeholders_exist_in_the_parser_params(tmp_path: Path) -> None:
    emitted = _emitted_params(tmp_path)
    strings = _i18n()
    wrong = []
    for code, params in emitted.items():
        for key in (f"err.{code}", f"err.{code}.fix"):
            for name in re.findall(r"\{(\w+)\}", strings[key]):
                if name not in params:
                    wrong.append(f"{key}: {{{name}}}")
    assert wrong == []


def test_no_mock_left() -> None:
    names = [p.name for p in WEB.rglob("*")]
    assert not [n for n in names if "mock" in n.lower() or "sample" in n.lower()]
    for path in TEXT_FILES:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"mock", text, re.IGNORECASE), path.name
        assert "SAMPLE" not in text, path.name
        assert "?export" not in text, path.name


def test_no_private_references() -> None:
    for path in TEXT_FILES:
        text = path.read_text(encoding="utf-8")
        assert "design" + "/" not in text, path.name  # split so the repo grep for it stays empty
        assert not re.search(r"\bStage\s*\d", text), path.name


class _Refs(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[str] = []
        self.ids: list[str] = []
        self.text: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag in ("script", "style", "svg"):
            self._skip += 1
        for attr in ("src", "href"):
            value = values.get(attr)
            if value and not value.startswith("#"):
                self.refs.append(value)
        if values.get("id"):
            self.ids.append(values["id"] or "")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "svg"):
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip and data.strip():
            self.text.append(data.strip())


def _page() -> _Refs:
    parser = _Refs()
    parser.feed((WEB / "index.html").read_text(encoding="utf-8"))
    return parser


def test_every_local_asset_exists() -> None:
    refs = _page().refs
    assert "css/tokens.css" in refs and "js/app.js" in refs
    for ref in refs:
        assert not re.match(r"[a-z]+://", ref), f"remote resource {ref}"
        assert (WEB / ref).is_file(), ref
    for css in (WEB / "css").glob("*.css"):
        for ref in re.findall(r"url\((?!#)['\"]?([^)'\"]+)", css.read_text(encoding="utf-8")):
            assert (css.parent / ref).is_file(), f"{css.name}: {ref}"


def test_ids_used_by_the_script_exist() -> None:
    ids = set(_page().ids)
    script = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\('([\w-]+)'\)", script))
    assert used - ids == set()


def test_page_text_comes_from_i18n() -> None:
    # Visible text in the HTML is only names and units, never an English UI string.
    allowed = {"Notecast", "GPU", "CPU", "Edge", "Piper", "TXT", "SRT", "MD", "100 %", "1×"}
    assert set(_page().text) <= allowed


def test_strings_are_polish() -> None:
    english = re.compile(r"\b(the|and|file|error|cancel|loading|settings|play|close|open)\b", re.I)
    assert [v for v in _i18n().values() if english.search(v)] == []


def test_wood_moves_the_window_but_controls_do_not() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    dragged = re.findall(r'class="([^"]*pywebview-drag-region[^"]*)"', page)
    assert {c.split()[0] for c in dragged} >= {"cabinet", "rail", "wordmark", "band", "knob-cell"}
    controls = {"btn", "key", "knob", "glass", "winbtn", "rec__btn"}
    assert not [c for c in dragged if controls & set(c.split())]


def test_waveform_is_a_canvas_and_audio_allows_the_analyser() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<canvas id="wave-canvas"' in page
    assert re.search(r'<audio id="audio" crossorigin="anonymous"', page)
    assert "prefers-reduced-motion" in (WEB / "js" / "app.js").read_text(encoding="utf-8")


def _script() -> str:
    return (WEB / "js" / "app.js").read_text(encoding="utf-8")


def _block(script: str, name: str) -> str:
    start = script.index(f"const {name} = {{")
    return script[start : script.index("\n  };", start)]


def test_every_action_and_field_has_a_handler() -> None:
    page = (WEB / "index.html").read_text(encoding="utf-8")
    script = _script()
    actions = _block(script, "ACTIONS")
    for action in set(re.findall(r'data-action="([\w-]+)"', page)):
        assert re.search(rf"(^|\s)'?{re.escape(action)}'?:", actions, re.M), action
    ids = set(_page().ids)
    for name in ("FIELDS", "SEGMENTS"):
        keys = re.findall(r"^\s+'([\w-]+)':", _block(script, name), re.M)
        assert keys and set(keys) <= ids, name


def test_every_string_the_script_names_exists() -> None:
    strings = _i18n()
    script = _script()
    for key in re.findall(r"\bt\('([\w.-]+)'", script):
        assert key in strings, key
    for base in re.findall(r"\bplural\('([\w.-]+)'", script):
        assert {f"{base}.{form}" for form in ("one", "few", "many")} <= set(strings), base


def test_every_diagnostics_check_has_a_polish_label() -> None:
    source = (WEB.parents[1] / "doctor.py").read_text(encoding="utf-8")
    names = set(re.findall(r'Check\(\s*"([\w -]+)"', source)) | {"ffmpeg", "ffprobe"}
    strings = _i18n()
    for name in names:
        key = f"doc.{name.replace(' ', '_')}"
        assert {key, f"{key}.ok", f"{key}.bad"} <= set(strings), name


def test_later_views_are_live() -> None:
    script = _script()
    page = (WEB / "index.html").read_text(encoding="utf-8")
    assert "freezeLaterViews" not in script and 'data-i18n="soon"' not in page
    # The mini radio button and the row menu are shown; Ctrl+M opens the mini radio.
    assert re.search(r'class="winbtn" data-action="mini"(?![^>]*hidden)', page)
    assert '<div class="menu-wrap">' in page
    assert "e.key.toLowerCase() === 'm'" in script


def test_mini_radio_page() -> None:
    parser = _Refs()
    page = (WEB / "mini.html").read_text(encoding="utf-8")
    parser.feed(page)
    assert {"css/mini.css", "js/mini.js", "js/i18n.js"} <= set(parser.refs)
    for ref in parser.refs:
        assert (WEB / ref).is_file(), ref
    script = (WEB / "js" / "mini.js").read_text(encoding="utf-8")
    used = set(re.findall(r"\$\('([\w-]+)'\)", script))
    assert used and used <= set(parser.ids)
    assert set(parser.text) <= {"Notecast mini"}  # the <title> only; the rest comes from i18n
    strings = _i18n()
    keys = re.findall(r"\bt\('([\w.-]+)'", script) + re.findall(r'data-i18n-\w+="([\w.]+)"', page)
    assert keys and set(keys) <= set(strings)
    # Drag only by the wood and plain text, never by a control; the wave is a canvas.
    dragged = re.findall(r'class="([^"]*pywebview-drag-region[^"]*)"', page)
    assert dragged and not [c for c in dragged if {"knob", "winbtn", "btn"} & set(c.split())]
    assert '<canvas id="mini-wave-canvas"' in page and "<svg id=" not in page
    assert "now_playing" in script and "player_command" in script and "<audio" not in page
