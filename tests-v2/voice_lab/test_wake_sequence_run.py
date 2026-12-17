"""The WN2 transfer gate cannot promote on partial or order-dependent evidence."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_sequence_run as run


def _record(i):
    p = dict(n=2, p50=10.1, p95=15.5, p99=15.5)
    return dict(
        replica=i,
        performance=dict(changed=0, prefix_ms=p, stream_prefix_ms=p, max_error=0.0),
        transfer=dict(discard=False, blockers=[], decisions_sha256="0" * 64),
    )


def test_prefix_only_and_disagreement(monkeypatch):
    data = np.random.default_rng(920).integers(-32000, 30000, 1280 * 30, dtype=np.int16)
    calls = []

    def predict(_t, _n, _p, x, *, stride=None):
        calls.append((x.copy(), stride))
        return (0.99, 0.0, 0.0) if stride is None else (0.13, 0.0, 0.8)

    monkeypatch.setattr(run.model, "classify", predict)
    meter = run.Meter(None, None, None)
    assert meter(data.astype(np.float32) / 32768) == (0.99, 0.0, 0.0)
    assert len(calls) == 2 and np.array_equal(calls[0][0], calls[1][0])
    assert calls[0][0].shape == (120, 24) and [s for x, s in calls] == [None, 4]
    result = meter.summary(1)
    assert result["changed"] == 1 and result["max_error"] == pytest.approx(0.86)
    with pytest.raises(Invalid):
        meter.summary(2)


def test_compare_vetos_and_disclosure():
    a, b = _record(1), _record(2)
    with pytest.raises(Invalid):
        run.compare([b, a])
    assert run.compare([a, b]) == dict(
        discard=False, blockers=[], production_authorized=False
    )
    a["performance"]["changed"] = 3
    b["transfer"].update(discard=True, blockers=["controls"], decisions_sha256="1" * 64)
    s = run.compare([a, b])
    assert s["discard"] and s["blockers"] == [
        "controls",
        "decision_drift",
        "report_drift",
        "stream_drift",
    ]
    a["transfer"]["discard"] = True
    with pytest.raises(Invalid):
        run.compare([a, b])


@pytest.mark.parametrize(
    "change", ["same", "timing", "wrong_n", "invalid", "decision", "stream", "extra"]
)
def test_recheck_timing_is_not_part_of_semantic_identity(tmp_path, monkeypatch, change):
    root = tmp_path.resolve()
    pins = []
    for i, path in enumerate(run.OUTPUTS, start=1):
        proof = encode(_record(i))
        run.store.publish(root / path, proof)
        pins.append(sha(proof))

    def acquire(_root, _torch, i):
        row = deepcopy(_record(i))
        if change == "timing":
            row["performance"]["prefix_ms"]["p50"] = 1.0
        if change == "wrong_n":
            row["performance"]["prefix_ms"]["n"] = 9
        if change == "decision":
            row["transfer"]["decisions_sha256"] = "1" * 64
        if change == "stream":
            row["performance"]["changed"] = 1
        if change == "extra":
            row["extra"] = 1
        return row

    monkeypatch.setattr(run, "result", acquire)
    if change == "invalid":
        pins[0] = "0" * 64
    if change in ("same", "timing"):
        assert not run.verify(root, None, pins)["discard"]
    else:
        with pytest.raises(Invalid):
            run.verify(root, None, pins)
