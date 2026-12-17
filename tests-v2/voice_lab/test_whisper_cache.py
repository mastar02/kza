"""WLA1. Tiny fake representations, private manifests, no model loading."""

from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
import whisper_cache as wc
from experiment import Invalid
from hybrid_run import sha, encode


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    directory = root / "wla-enc1"
    directory.mkdir(mode=0o700)
    for k, v in dict(LEARN=2, TEST=1, SHAPE=(2, 3), SIZE=12).items():
        monkeypatch.setattr(wc, k, v)

    def signal(i):
        return np.frombuffer(np.full(1600, i / 10, dtype="<f4").tobytes(), dtype="<f4")

    examples = tuple(signal(i) for i in range(2))
    first = (examples, (), (), {})
    last = SimpleNamespace(keys=(sha(signal(2)),))
    cfg = wc._contract(first, last, dict(pcm=0))
    stamps = []
    for i in range(3):
        raw = np.full(wc.SHAPE, i, dtype="<f2").tobytes()
        wc.publish(directory / wc._key(i), raw)
        stamps.append(sha(raw))
    load = dict(before=[4200, 54, 6], ready=[1800, 55, 20], load_ms=0.8)
    record = dict(
        **cfg,
        source={},
        packages={},
        load=load,
        pins=stamps,
        latency_ns=[1, 2, 3],
        samples=[[0, [1700, 60, 55]], [3, [1700, 65, 20]]],
    )
    wc.publish(directory / wc.HEADER, encode(record))
    return directory, cfg, record


def inspect(cache):
    path, expected, rec = cache
    return wc._inspect(path, sha(encode(rec)), expected, {}, {}, full=True)


def test_cpu_verification_accepts_only_complete_finite_rows(cache):
    path, _, rec = cache
    assert inspect(cache) == rec
    result = wc.fetch(path, rec["pins"], 2)
    assert (
        result.dtype == np.dtype("<f2")
        and result.shape == (2, 3)
        and (result == 2).all()
    )
    assert not result.flags.writeable


@pytest.mark.parametrize("index", [-1, 3, True, 1.0, "-1"])
def test_outside(cache, index):
    with pytest.raises(Invalid):
        wc.fetch(cache[0], cache[2]["pins"], index)


@pytest.mark.parametrize(
    "issue",
    [
        "count",
        "boolean",
        "device",
        "drop",
        "pin",
        "language",
        "zero",
        "resource",
        "load",
        "meter",
    ],
)
def test_irregular_ledger(cache, issue):
    _, cfg, rec = cache
    body = deepcopy(rec)
    if issue == "count":
        body["pins"].pop()
    if issue == "boolean":
        body["latency_ns"][0] = True
    if issue == "device":
        body["samples"][0][1][1] = 81
    if issue == "drop":
        body["samples"].pop()
    if issue == "pin":
        body["pins"][2] = "a" * 63
    if issue == "language":
        body["extra"] = "injected"
    if issue == "zero":
        body["latency_ns"][0] = 0
    if issue == "resource":
        body["load"]["before"][0] = 1400
    if issue == "load":
        body["load"]["load_ms"] = float("inf")
    if issue == "meter":
        body["samples"][0][0] = False
    with pytest.raises(Invalid):
        wc._check(body, cfg, {}, {})


@pytest.mark.parametrize(
    "issue",
    [
        "changed",
        "removed",
        "extra",
        "hardlink",
        "softlink",
        "readable",
        "metadata",
        "nonfinite",
        "short",
    ],
)
def test_ledger_does_not_accept_wrong_private_files(cache, issue):
    folder, _, rec = cache
    f = folder / wc._key(0)
    if issue == "changed":
        f.write_bytes((folder / wc._key(1)).read_bytes())
    if issue == "removed":
        f.unlink()
    if issue == "extra":
        (folder / "other").touch()
    if issue == "hardlink":
        (folder.parent / "link").hardlink_to(f)
    if issue == "softlink":
        other = folder.parent / "else"
        f.rename(other)
        f.symlink_to(other)
    if issue == "readable":
        f.chmod(0o644)
    if issue == "metadata":
        (folder / wc.HEADER).write_bytes(b"{}")
    if issue in ("nonfinite", "short"):
        raw = (
            np.full(wc.SHAPE, np.nan, dtype="<f2").tobytes()
            if issue == "nonfinite"
            else b"x"
        )
        rec["pins"][0] = sha(raw)
        f.write_bytes(raw)
        (folder / wc.HEADER).write_bytes(encode(rec))
    with pytest.raises(Invalid):
        inspect(cache)


def test_reader_rechecks_even_after_success(cache):
    path, _, _ = cache
    stamps = inspect(cache)["pins"]
    (path / wc._key(2)).write_bytes((path / wc._key(1)).read_bytes())
    with pytest.raises(Invalid):
        wc.fetch(path, stamps, 2)
