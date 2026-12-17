from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
import wake_elastic_transfer as t


def _event(key, frames=20):
    return dict(id=key, frames=frames, sha256="test")


def _wav(frames=20):
    return (
        bytes(44)
        + np.tile(np.array([-32768, 0, 32767, 1], dtype="<i2"), 320 * frames).tobytes()
    )


def test_pcm_uses_native_denominator_key_and_event_digest(monkeypatch):
    def read(root, filename, pin):
        assert (
            root == Path("local") / t.ai.BANK and filename == "42.wav" and pin == "test"
        )
        return _wav()

    monkeypatch.setattr(t.ai.cache, "read", read)
    a = t._pcm(Path("local"), "42", _event("42"))
    assert a.dtype == np.float32 and a.shape == (25600,)
    assert a[:4].tolist() == [-1.0, 0.0, 32767 / 32768, 1 / 32768]
    for bad in (_event("43"), _event("42", 19), _event("42", 11)):
        with pytest.raises(Invalid):
            t._pcm(Path("local"), "42", bad)


def test_durations_are_nearest_rank():
    assert t._timings(list(range(100, 0, -1))) == dict(
        n=100, total=5050, p50=50, p95=95, p99=99, p100=100
    )
    for bad in ([], [True], [0], [1.1], [-1]):
        with pytest.raises(Invalid):
            t._timings(bad)


@pytest.mark.parametrize("error", ["isolated", "dtype", "width", "nan"])
def test_reject_inconsistent_scans(error):
    def scan(v):
        x = np.zeros(len(v) - 11)
        if error == "dtype":
            return x.astype(np.float32)
        if error == "width":
            return x[:-1]
        if error == "nan":
            x[0] = np.nan
        if error == "isolated" and len(v) == 12:
            x[-1] = 0.125
        return x

    with pytest.raises(Invalid, match="we2_window"):
        t._scan(SimpleNamespace(scan=scan), np.zeros((18, 96), np.float32), {})


def _model():
    from wake_elastic_metric import Model

    return {
        k: Model(np.zeros(96), np.ones(96), np.zeros((12, 12, 96)), 0.0, k)
        for k in t.training.ARMS
    }


def _stream(first):
    def f(pcm):
        a = np.zeros((len(pcm) // 1280, 96), np.float32)
        a[0, 0] = first
        return a

    return f


@pytest.mark.parametrize("change", [False, True])
def test_pair_binds_vectors_even_when_margins_and_clipped_predictions_same(
    monkeypatch, change
):
    calls = []

    def read(path, name, pin):
        calls.append(name)
        return _wav()

    def summary(*args):
        return {"synthetic_only": True}

    monkeypatch.setattr(t.ai.cache, "read", read)
    monkeypatch.setattr(t.scoring, "summarize", summary)
    streams = iter([_stream(0), _stream(int(change))])
    monkeypatch.setattr(t.frontend, "Stream", lambda _: next(streams))
    events = {k: _event(k) for k in ("a", "b", "c")}
    args = (Path("local"), {}, events, _model(), {})
    if change:
        with pytest.raises(Invalid, match="we2_order"):
            t._report(*args)
    else:
        report, cost = t._report(*args)
        assert report["summary"]["synthetic_only"]
        assert report["checks"]["elastic"]["n"] == 1
        assert cost["reverse"]["elastic"]["one"]["n"] == 3
        assert cost["forward"]["diagonal"]["wave"]["n"] == 3
    assert calls == ["a.wav", "b.wav", "c.wav", "c.wav", "b.wav", "a.wav"]


def test_postcheck_precedes_publication(monkeypatch):
    values = iter(
        [({}, {}, {}, {}, {"hash": "a"}, "m"), ({}, {}, {}, {}, {"hash": "b"}, "m")]
    )
    monkeypatch.setattr(t, "_inputs", lambda _: next(values))
    monkeypatch.setattr(t, "_report", lambda *_: ({}, {}))
    monkeypatch.setattr(t.stage, "store_new", lambda *_: pytest.fail("published"))
    with pytest.raises(Invalid, match="we2_replaced"):
        t.run(Path("local"))


def test_immutable_fit_checked_before_transfer(monkeypatch):
    def load(*args):
        assert args == (Path("local"), t.INVENTORY, t.LOCK, t.TRAINER)
        raise Invalid("bad_fit")

    monkeypatch.setattr(t.training, "load", load)
    monkeypatch.setattr(t.ai, "load", lambda *_: pytest.fail("read"))
    with pytest.raises(Invalid, match="bad_fit"):
        t.run(Path("local"))
