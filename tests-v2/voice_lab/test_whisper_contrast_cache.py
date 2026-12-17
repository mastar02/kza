"""WLA2. Tiny artificial PCM and feature rows only, no speech or weights."""

from copy import deepcopy
from types import SimpleNamespace as Obj
import os

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_contrast_cache as cache


def signal(n, pad=2):
    samples = cache.data.FRAME - pad
    return cache.data._padded(np.full(samples, n, dtype="<i2").tobytes())[0]


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.setattr(cache, "N", 2)
    monkeypatch.setattr(cache.data, "SIZES", {"ma1": 1})
    train = (
        (signal(1), signal(2)),
        ("Luz uno", "Luz dos"),
        (True, False),
        {"padding_samples": (2, 2)},
    )
    test = Obj(
        keys=(sha(signal(3)),),
        rows=[{"suite": "ma1", "voice_index": 0, "text": "¿Qué hora es?"}],
    )
    return [
        train,
        test,
        (signal(4), signal(5)),
        (2, 2),
        ("Otra lámpara", "Encender el foco"),
    ]


def test_crosses(grid):
    keys, overlap = cache._overlap(*grid)
    assert keys == tuple(map(sha, grid[2]))
    assert overlap["original_and_padded"] == 4
    assert overlap["banks"]["ma1"]["normalized_text"]["waves"] == 0


@pytest.mark.parametrize(
    "fault",
    ["duplicate", "training", "raw", "padded", "pad", "late", "old", "eval", "count"],
)
def test_leaks(grid, fault):
    first, test, (x, y), pads, _ = grid
    if fault == "duplicate":
        grid[2] = (x, x)
    if fault == "training":
        grid[2] = (first[0][0], y)
    if fault == "raw":
        test.keys = (sha(y[:-2]),)
    if fault == "padded":
        test.keys = (sha(x),)
    if fault == "pad":
        grid[3] = (True, 2)
    if fault == "late":
        grid[3] = (2, 3)
    if fault == "old":
        grid[4] = ("¡LUZ UNO!", "nada")
    if fault == "eval":
        grid[4] = ("Qué hora es", "nada")
    if fault == "count":
        test.rows = []
    with pytest.raises(Invalid):
        cache._overlap(*grid)


@pytest.mark.parametrize("other", [(0,), (0, 2), (1, 0)])
def test_both_replicas_required(monkeypatch, other, tmp_path):
    monkeypatch.setattr(cache, "N", 2)
    records = iter([(0, 1), other])
    monkeypatch.setattr(cache.bank, "verified", lambda *args: next(records))
    with pytest.raises(Invalid):
        cache._pair(tmp_path)


@pytest.fixture
def rows(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    for key, value in dict(LEARN=2, TEST=1, SIZE=12, SHAPE=(2, 3)).items():
        monkeypatch.setattr(cache.base, key, value)
    monkeypatch.setattr(cache, "N", 2)

    def bank(name, values):
        path = root / name
        path.mkdir(mode=0o700)
        pins = []
        for i, value in enumerate(values):
            data = np.full((2, 3), value, dtype="<f2").tobytes()
            cache.publish(path / cache.base._key(i), data)
            pins.append(sha(data))
        return path, pins

    _, first = bank(cache.FIRST, [1, 2, 99])
    folder, pins = bank("wla2-enc1", [3, 4])
    source = {"git": "7" * 40}
    expected = {"rows": 2, "production_authorized_by_report": False}
    body = dict(
        **expected,
        source=source,
        packages={},
        pins=pins,
        latency_ns=[12, 14],
        samples=[[0, [1800, 60, 30]], [2, [1800, 60, 31]]],
        load=dict(before=[4600, 50, 0], ready=[1700, 55, 10], load_ms=32.0),
    )
    cache.publish(folder / cache.base.HEADER, encode(body))
    monkeypatch.setattr(cache, "_source", lambda: dict(git="2" * 40))
    monkeypatch.setattr(cache.fa, "_packages", lambda: {})
    monkeypatch.setattr(
        cache,
        "_inventory",
        lambda *a, **kw: (
            expected,
            (),
            ("a", "b", "c", "d"),
            (True,) * 4,
            tuple(first[:2]),
        ),
    )
    return folder, body, expected


def read(rows, **kwargs):
    folder, body, _ = rows
    return cache.training(folder.parent, folder, sha(encode(body)), "7" * 40, **kwargs)


def test_read_order_does_not_include_evaluation(rows):
    words, mask, fetch = read(rows, full=True)
    assert len(words) == len(mask) == 4
    assert [fetch(i)[0, 0] for i in (2, 3, 0, 1)] == [3, 4, 1, 2]
    assert not fetch(0).flags.writeable


@pytest.mark.parametrize("i", [True, 3.0, "0", 4, -1, None])
def test_index(rows, i):
    _, _, fetch = read(rows)
    with pytest.raises(Invalid):
        fetch(i)


@pytest.mark.parametrize("old", [False, True])
def test_late_change(rows, old):
    path = rows[0]
    _, _, fetch = read(rows)
    target = path.parent / cache.FIRST if old else path
    (target / cache.base._key(1)).write_bytes(bytes(12))
    with pytest.raises(Invalid):
        fetch(1 if old else 3)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "position",
        "clock",
        "seal",
        "pin",
        "temp",
        "free",
        "extra",
        "path",
        "load",
        "producer",
        "flag",
    ],
)
def test_dishonest(rows, fault):
    folder, entry, expected = rows
    body = deepcopy(entry)
    if fault == "none":
        body["latency_ns"] = []
    if fault == "position":
        body["samples"][0][0] = False
    if fault == "clock":
        body["latency_ns"][1] = True
    if fault == "seal":
        body["pins"][-1] = "0" * 64
    if fault == "pin":
        body["pins"][-1] = None
    if fault == "temp":
        body["samples"][-1][1][1] = 79
    if fault == "free":
        body["load"]["before"][0] = 4095
    if fault == "extra":
        body["other"] = 1
    if fault == "path":
        (folder / "extra").touch()
    if fault == "load":
        body["load"]["load_ms"] = False
    if fault == "producer":
        body["source"]["git"] = "6" * 40
    if fault == "flag":
        body["production_authorized_by_report"] = 0
    (folder / cache.base.HEADER).write_bytes(encode(body))
    with pytest.raises(Invalid):
        read((folder, body, expected), full=True)


@pytest.mark.parametrize(
    "fault", ["symlink", "mode", "link", "small", "changed", "noncanonical"]
)
def test_witness(rows, fault, monkeypatch):
    folder, body, _ = rows
    key = folder / cache.base._key(0)
    if fault == "mode":
        key.chmod(0o644)
    if fault == "link":
        os.link(key, folder.parent / "second")
    if fault == "small":
        key.write_bytes(b"1")
    if fault == "symlink":
        key.rename(folder.parent / "moved")
        key.symlink_to(folder.parent / "moved")
    if fault == "changed":
        fetch = cache.base.fetch

        def changing(path, pins, index):
            if index:
                key.write_bytes(bytes(12))
            return fetch(path, pins, index)

        monkeypatch.setattr(cache.base, "fetch", changing)
    if fault == "noncanonical":
        raw = b" " + encode(body)
        (folder / cache.base.HEADER).write_bytes(raw)
        with pytest.raises(Invalid):
            cache.training(folder.parent, folder, sha(raw), "7" * 40)
        return
    with pytest.raises((Invalid, OSError)):
        read(rows, full=fault == "changed")


def test_missing_package_does_not_include_arguments(capsys, monkeypatch):
    def fail(*args):
        raise ModuleNotFoundError("untrusted message")

    monkeypatch.setattr(cache, "run", fail)
    assert cache.main(["root", "private"]) == 2
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "wla2_cache_failed\n")
