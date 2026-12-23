"""KS840. Exercise the timed boundary and reference seals without model downloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import ssl_temporal_run as run


def case(monkeypatch, first=2):
    raw = bytes(2560 * 15)
    monkeypatch.setattr(run.acq.ssl_window.front, "_first", lambda *_: first)
    values = np.arange(63 * 768, dtype=np.float32).reshape(1, 63, 768)
    calls = []

    def forward(pcm, *, full):
        calls.append("encoder")
        assert not full and pcm.shape == (20480,) and not pcm.flags.writeable
        return values

    def score(window):
        calls.append("head")
        np.testing.assert_array_equal(window, values[0])
        return -0.016

    def stop(*_):
        calls.append("clock")
        return 10, 21

    def pool(*args):
        calls.append("audit")
        return old(*args)

    old = run.acq.net._pool
    pooled = run.acq._hash(old(values, 768))
    monkeypatch.setattr(run.acq.net, "_pool", pool)
    monkeypatch.setattr(run.acq, "_durations", stop)
    reference = dict(
        pcm=sha(raw), p12=13, vad=first, tick=15, score=11.25, features=pooled
    )
    seen = set()
    args = (
        raw,
        (sha(raw), 13),
        seen,
        object(),
        SimpleNamespace(_forward=forward),
        SimpleNamespace(score=score),
        reference,
    )
    return args, values, calls


def test_score_is_blind_to_ridge_and_timing_includes_head(monkeypatch):
    args, x, calls = case(monkeypatch)
    row, cost = run._one(*args)
    assert calls == ["encoder", "head", "clock", "audit"]
    assert cost == (10, 21)
    assert row == dict(args[-1], score=-0.016, features=run.acq._hash(x))
    assert row["features"] != args[-1]["features"]
    with pytest.raises(Invalid, match="wave"):
        run._one(*args)
    assert calls == ["encoder", "head", "clock", "audit"]


@pytest.mark.parametrize("first", [None, 3])
def test_incomplete_or_silent_never_calls_encoder_or_probe(monkeypatch, first):
    args, _, calls = case(monkeypatch, first)
    args[-1].update(tick=None, score=None, features=None)
    row, _ = run._one(*args)
    assert row == args[-1]
    assert calls == ["clock"]


@pytest.mark.parametrize(
    "key,bad",
    [
        ("pcm", "0" * 64),
        ("p12", 12),
        ("vad", 2.0),
        ("tick", None),
        ("features", "1" * 64),
        ("unexpected", True),
    ],
)
def test_divergence_from_original_pooled_observation_is_fatal(monkeypatch, key, bad):
    args, _, _ = case(monkeypatch)
    args[-1][key] = bad
    with pytest.raises(Invalid, match="window"):
        run._one(*args)
    assert not args[2]


def test_training_receipt_precedes_transfer(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    receipt = root / "temporal.fit"
    exposures = {"a" * 64}
    model_pin = "b" * 64
    old = dict(tones=["c", "d"], exposures="e", feature_order="f")
    encoder = SimpleNamespace(
        check=lambda: None, tones=old["tones"], load_ns=1, prepare_ns=2
    )
    monkeypatch.setattr(run.acq.net, "Encoder", lambda *_: encoder)
    monkeypatch.setattr(run.acq.ssl_window.front, "engine", lambda *_: object())
    monkeypatch.setattr(run.transfer, "_corpus", lambda *_: (exposures,))
    monkeypatch.setattr(run, "_reference", lambda *_: old)
    monkeypatch.setattr(run.banks, "_learn", lambda *_: ([], exposures))
    monkeypatch.setattr(
        run,
        "_training",
        lambda *_: (
            SimpleNamespace(digest=lambda: model_pin),
            dict(fitted=dict(model_sha256=model_pin)),
            [],
        ),
    )

    def targets(*_):
        assert receipt.is_file()
        return {}

    def transfer(*_):
        assert receipt.is_file()
        return {}, {}, {}

    monkeypatch.setattr(run.acq, "_targets", targets)
    monkeypatch.setattr(run, "_transfer", transfer)
    r = run.acquire(root, True, receipt)
    assert r["fit"] == sha(receipt.read_bytes()) and r["reverse"] is True
    assert not r["production_authorized_by_report"]
    assert r["schema"] == run.SCHEMA != run.acq.SCHEMA
    with pytest.raises(Invalid, match="inputs"):
        run.acquire(root, True, receipt)
