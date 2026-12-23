"""KS824. Exercise the synthetic-only data boundary without loading a network."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import ssl_acquire as study
from hybrid_run import encode, sha


class Head:
    def score(self, vector):
        assert vector.shape == (6, 768)
        return 0.1


class Net:
    def extract(self, pcm):
        assert pcm.shape == (20480,) and not pcm.flags.writeable
        return np.zeros((6, 768), dtype=np.float32)


@pytest.mark.parametrize("first", [0, 2, 7, 8, None])
def test_preserve_no_start_and_incomplete(first, monkeypatch):
    monkeypatch.setattr(study.ssl_window.front, "_first", lambda *args: first)
    data = bytes(20 * 2560)
    seen = set()
    r, cost = study._one(data, (sha(data), 13), seen, None, Net(), Head())
    assert r["p12"] == 13 and r["vad"] == first and seen == {r["pcm"]}
    valid = first is not None and first <= 7
    assert r["tick"] == (first + 13 if valid else None)
    assert r["score"] == (0.1 if valid else None)
    assert r["features"] == (sha(bytes(6 * 768 * 4)) if valid else None)
    assert set(r) == {"p12", "vad", "pcm", "tick", "features", "score"}
    assert cost[0] > 0 and cost[1] >= 0
    with pytest.raises(Invalid, match="ks824_transfer"):
        study._one(data, (sha(data), 13), seen, None, None, None)


@pytest.mark.parametrize("fault", ["drift", "negative", "too_late", "type", "unframed"])
def test_no_loan_from_next_wave(fault):
    data = bytes(20 * 2560)
    ref = sha(data)
    if fault == "drift":
        data = data[:-1] + bytes([1])
    if fault == "unframed":
        data += bytes(2)
        ref = sha(data)
    tick = {"negative": -1, "too_late": 21, "type": 14.0}.get(fault, None)
    with pytest.raises(Invalid, match="ks824_transfer"):
        study._one(data, (ref, tick), set(), None, None, None)


def test_nonfinite_not_a_no_vote(monkeypatch):
    monkeypatch.setattr(study.ssl_window.front, "_first", lambda *args: 0)
    data = bytes(20 * 2560)
    head = SimpleNamespace(score=lambda v: float("nan"))
    with pytest.raises(Invalid, match="ks824_score"):
        study._one(data, (sha(data), None), set(), None, Net(), head)


def test_receipt_is_exclusive_and_byte_bound(tmp_path):
    p = tmp_path / "out.fit"
    a = dict(synthetic_only=True, cut=2.1)
    assert study._write(p, a) == sha(encode(a))
    with pytest.raises(FileExistsError):
        study._write(p, {})
    assert p.read_bytes() == encode(a)


@pytest.mark.parametrize(
    "arm,inverse,filename",
    [
        ("dynamic", False, "x.fit"),
        ("mh", 1, "x.fit"),
        ("dh", True, "x.bin"),
        ("wb", False, "../out.fit"),
        ("mh", True, "occupied.fit"),
    ],
)
def test_no_dynamic_source_or_output(tmp_path, arm, inverse, filename):
    (tmp_path / "occupied.fit").touch()
    with pytest.raises(Invalid, match="ks824_inputs"):
        study.acquire(tmp_path, arm, inverse, tmp_path / filename)


def test_must_not_share_training_audio_even_after_padding(tmp_path, monkeypatch):
    grid = {
        n: {i: (sha(encode([n, i])), None) for i in range(k)}
        for n, k in study.banks._SIZES.items()
    }
    monkeypatch.setattr(study.banks, "_sealed", lambda *args: grid)
    assert study._targets(tmp_path, set()) == grid
    with pytest.raises(Invalid, match="ks824_leakage"):
        study._targets(tmp_path, {grid["ba1"][20][0]})
    grid["wn4"][3] = grid["ba1"][100]
    with pytest.raises(Invalid, match="ks824_leakage"):
        study._targets(tmp_path, set())


def test_training_has_no_silent_fallback():
    with pytest.raises(Invalid, match="ks824_train"):
        study._training([], None, None, None)
    net = SimpleNamespace(spec=SimpleNamespace(width=1))
    with pytest.raises(Invalid, match="ks824_no_training_window"):
        study._training([(None, bytes(2), ())] * 2916, None, net, None)
