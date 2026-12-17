"""Tests of repeated WE2 fitting using small synthetic arrays only."""

import numpy as np
import pytest
from experiment import Invalid
import wake_elastic_training as subject
import wake_elastic_bank as bank


def model(method="elastic"):
    rng = np.random.default_rng(539)
    return subject.Model(
        rng.normal(size=96),
        np.ones(96),
        rng.uniform(-1.0, 1.0, (12, 12, 96)),
        0.04,
        method,
    )


@pytest.mark.parametrize("key", subject.ARMS)
def test_reference_on_interior_boundary_and_tail(key):
    m = model(key)
    expected = subject._unpack(key, subject._params(m))
    tape = np.random.default_rng(57).normal(size=(57, 96)).astype("f4")
    assert np.array_equal(m.scan(tape), expected.scan(tape))
    assert subject.audit(m, [(tape, k) for k in (12, 23, 56, 57)]) == dict(
        n=4, max_difference=0.0
    )


def test_elastic_ends_and_penalties():
    a = np.zeros((12, 96))
    b = a.copy()
    a[7] = b[8] = 1
    assert subject._distance(a, b, False) == 2 / 12
    assert subject._distance(a, b, True) == 0.1 / 12
    # A signal cannot evade an outlier at the first or last endpoint.
    for n in (0, 11):
        c = np.zeros_like(a)
        c[n] = 1
        assert subject._distance(np.zeros_like(a), c, True) == 1 / 12


def test_invalid_method_or_changed_samples_never_accepted():
    v = subject._params(model())
    for field, value in [
        ("method", "diagonal"),
        ("cut", -0.1),
        ("center", [0] * 96),
        ("extra", True),
        ("templates", []),
    ]:
        with pytest.raises(Invalid):
            subject._unpack("elastic", dict(v, **{field: value}))
    with pytest.raises(Invalid):
        subject.audit(model(), [])


def test_detect_wrong_decision_or_future_sample_dependency(monkeypatch):
    m = model()
    tape = np.zeros((14, 96), np.float32)
    original = subject.Model.scan
    for length in (14, 12):

        def altered(self, x, gate=length):
            return original(self, x) + int(len(x) == gate)

        monkeypatch.setattr(subject.Model, "scan", altered)
        with pytest.raises(Invalid, match="we2_oracle|we2_causal"):
            subject.audit(m, [(tape, 12)])


def test_track_integrity(monkeypatch):
    t = bank.contrasts.Track(0, 0, "initial", "direct", 30 * 1280, 1.0)
    monkeypatch.setattr(bank, "N", 1)
    monkeypatch.setattr(bank.prior, "check_tracks", lambda t: None)
    x = np.zeros((1, 76, 96), np.float32)
    bank._grid(x, [t])
    for bad in [x[0], x.astype("f8"), x + np.float32(np.nan)]:
        with pytest.raises(Invalid):
            bank._grid(bad, [t])
    for key, value in [("onset", 31 * 1280), ("rate", True), ("voice", False)]:
        with pytest.raises(Invalid):
            bank._grid(x, [bank.contrasts.Track(**(vars(t) | {key: value}))])
