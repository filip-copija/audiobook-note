from pathlib import Path

import pytest

from notecast.paths import AppPaths
from notecast.tts.cache import LineCache, cache_key

BASE = ("edge", "pl-PL-ZofiaNeural", 0, "Ala ma kota.")


@pytest.mark.parametrize(
    "changed",
    [
        ("piper", *BASE[1:]),
        (BASE[0], "pl-PL-MarekNeural", *BASE[2:]),
        (*BASE[:2], 10, BASE[3]),
        (*BASE[:3], "Ala ma kota!"),
        (*BASE[:3], "Ala ma  kota."),
    ],
    ids=["engine", "voice", "rate", "text", "whitespace"],
)
def test_key_changes_with_each_part(changed: tuple[str, str, int, str]) -> None:
    assert cache_key(*changed) != cache_key(*BASE)


def test_key_is_stable() -> None:
    assert cache_key(*BASE) == cache_key(*BASE)
    assert len(cache_key(*BASE)) == 64


def _source(tmp_path: Path, data: bytes, name: str = "line.mp3") -> Path:
    path = tmp_path / "out" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return path


def test_miss_then_hit(tmp_path: Path) -> None:
    cache = LineCache(tmp_path / "cache")
    key = cache_key(*BASE)
    assert cache.get(key, Path.read_bytes) is None

    source = _source(tmp_path, b"audio")
    stored = cache.put(key, source)
    assert not source.exists()
    assert stored.suffix == ".mp3"
    assert cache.get(key, Path.read_bytes) == b"audio"
    assert not list(stored.parent.glob(".tmp-*"))


def test_put_replaces_entry_with_other_suffix(tmp_path: Path) -> None:
    cache = LineCache(tmp_path / "cache")
    key = cache_key(*BASE)
    cache.put(key, _source(tmp_path, b"old", "a.mp3"))
    cache.put(key, _source(tmp_path, b"new", "a.wav"))
    assert [p.suffix for p in cache.root.rglob(f"{key}.*")] == [".wav"]
    assert cache.get(key, Path.read_bytes) == b"new"


def test_zero_size_entry_is_a_miss_and_removed(tmp_path: Path) -> None:
    cache = LineCache(tmp_path / "cache")
    key = cache_key(*BASE)
    cache.put(key, _source(tmp_path, b""))
    assert cache.get(key, Path.read_bytes) is None
    assert cache.path(key) is None


def test_undecodable_entry_is_a_miss_and_removed(tmp_path: Path) -> None:
    cache = LineCache(tmp_path / "cache")
    key = cache_key(*BASE)
    cache.put(key, _source(tmp_path, b"garbage"))

    def strict_decode(path: Path) -> bytes:
        raise RuntimeError("not audio")

    assert cache.get(key, strict_decode) is None
    assert cache.path(key) is None


def test_failed_copy_leaves_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = LineCache(tmp_path / "cache")
    key = cache_key(*BASE)
    source = _source(tmp_path, b"audio")

    def boom(*_args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("notecast.tts.cache.shutil.copyfile", boom)
    with pytest.raises(OSError):
        cache.put(key, source)
    assert cache.path(key) is None
    assert not list(cache.root.rglob(".tmp-*"))
    assert source.exists()


def test_default_cache_is_under_app_cache_dir() -> None:
    assert LineCache.default().root == AppPaths.from_env().cache_dir / "tts"


def test_size_and_clear(tmp_path: Path) -> None:
    cache = LineCache(tmp_path / "cache")
    assert (cache.size_bytes(), cache.clear()) == (0, 0)  # missing folder
    cache.put(cache_key(*BASE), _source(tmp_path, b"12345"))
    cache.put(cache_key("piper", *BASE[1:]), _source(tmp_path, b"abc", "line.wav"))
    assert cache.size_bytes() == 8
    assert cache.clear() == 8
    assert cache.size_bytes() == 0 and not cache.root.exists()
    assert cache.path(cache_key(*BASE)) is None
    cache.put(cache_key(*BASE), _source(tmp_path, b"xy"))  # usable again after a clear
    assert cache.size_bytes() == 2
