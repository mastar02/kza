"""WLA4. Synthetic silence and producer identity. No device is opened."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_residual_cache as m

GIT = "e" * 40


def test_source():
    m.plan()
    for _ in range(2):
        x = m.silence()
        assert (
            not x.flags.writeable and x.dtype == np.dtype("<f4") and x.shape == (16000,)
        )
        assert x.tobytes() == bytes(64000)


@pytest.fixture
def silent(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    matrix = bytes(m.cache.SIZE)
    pins = [sha(matrix)] * 2
    s = dict(source=dict(git=GIT), samples=16000)
    monkeypatch.setattr(
        m, "_metadata", lambda: dict(source=dict(git="a" * 40), samples=16000)
    )
    obj = dict(
        **s,
        pins=pins,
        latency_ns=[5, 8],
        load=dict(before=[4800, 28, 3], ready=[2048, 42, 31], load_ms=5),
        after=[2048, 32, 40],
    )

    def publish():
        index = encode(obj)
        m.stage.store_new(root, root / m.FOLDER, {m.DOC: index, m.KEY: matrix})
        return sha(index)

    return root, obj, publish


def test_roundtrip_and_late_change(silent):
    root, d, publish = silent
    seal = publish()
    assert m.inspect(root, seal, GIT) == d["pins"][:1]
    with pytest.raises(Invalid, match="wla4_identity"):
        m.inspect(root, seal, "a" * 40)
    path = root / m.FOLDER / m.KEY
    with path.open("r+b") as f:
        f.write(b"a")
    with pytest.raises(Invalid, match="ac7_seal"):
        m.inspect(root, seal, GIT)


@pytest.mark.parametrize(
    "fault",
    [
        "type",
        "pin",
        "busy",
        "free",
        "clock",
        "extra",
        "new",
        "broken",
        "mode",
        "noncanonical",
    ],
)
def test_invalid(silent, fault):
    root, d, publish = silent
    if fault == "type":
        d["samples"] = True
    if fault == "pin":
        d["pins"][-1] = "0" * 64
    if fault == "busy":
        d["load"]["before"][-1] = 40
    if fault == "free":
        d["after"][0] = 100
    if fault == "clock":
        d["latency_ns"][0] = True
    if fault == "extra":
        d["spare"] = 1
    seal = publish()
    folder = root / m.FOLDER
    if fault == "new":
        (folder / "x").touch()
    if fault == "broken":
        seal = "3" * 64
    if fault == "mode":
        (folder / m.KEY).chmod(0o644)
    if fault == "noncanonical":
        raw = encode(d) + b" "
        (folder / m.DOC).write_bytes(raw)
        seal = sha(raw)
    with pytest.raises(Invalid):
        m.inspect(root, seal, GIT)


def test_historical_cache_rechecks_every_dependency(tmp_path, monkeypatch):
    meta = dict(
        source=dict(
            git="a" * 40,
            dependencies={"unit": "b" * 64, "whisper_cache.py": m.CURRENT_CACHE},
        ),
        overlap={"n": 0},
    )
    monkeypatch.setattr(m.exp, "source", lambda: dict(git="a" * 40))
    monkeypatch.setattr(m.old, "_restore", lambda root: ([1], ["z"], meta))

    def inspect(folder, seal, scope, *, full):
        assert (folder, seal, full) == (tmp_path / m.old.ASSETS, m.ENCODER, True)
        assert scope["source"] == dict(
            git=m.SOURCE,
            dependencies={"unit": "b" * 64, "whisper_cache.py": m.OLD_CACHE},
        )
        assert scope["overlap"] == {"n": 0}
        return ["y"]

    monkeypatch.setattr(m.old, "_inspect", inspect)
    assert m.original(tmp_path) == (["z"], ["y"], {"n": 0})
    assert meta["source"]["git"] == "a" * 40
    assert meta["source"]["dependencies"]["whisper_cache.py"] == m.CURRENT_CACHE
    with pytest.raises(Invalid, match="wla4_cache_source"):
        m.historical(dict(dependencies={"whisper_cache.py": m.OLD_CACHE}))
    meta["source"]["git"] = "c" * 40
    with pytest.raises(Invalid, match="wla4_git"):
        m.original(tmp_path)
