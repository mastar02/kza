"""WN3 transfer contracts. Synthetic prefixes, CPU doubles, no fitted model."""

import json
import math
import os

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_wake_sequence_ceiling as prior
import wake_dense_run as run


def _record(idx):
    return dict(
        replica=idx,
        performance=dict(
            changed=0,
            max_error=0.0,
            process_peak_rss_kib=1234,
            prefix_ms=dict(n=2, p50=1.0, p95=2.0, p99=2.0),
            stream_prefix_ms=dict(n=2, p50=3.0, p95=4.0, p99=4.0),
        ),
        transfer=dict(
            all=dict(classified=2),
            discard=False,
            blockers=[],
            decisions_sha256="a" * 64,
            state_pairs_sha256="b" * 64,
        ),
    )


@pytest.mark.parametrize(
    "whole,stream,blockers",
    [
        ((0.0, 0.95), (1e-5, 0.95), []),
        ((0.0, 0.95), (math.nextafter(1e-5, 1), 0.95), ["stream_error"]),
        ((0.0, 0.95), (0.0, 0.9499999), ["stream_drift"]),
        ((0.97, 0.0), (0.0, 0.99), ["stream_drift", "stream_error"]),
        # The change in the residual is not one of the two state errors.
        ((0.0, 0.0), (1e-5, 1e-5), []),
    ],
)
def test_prefix_stream_gate_uses_both_raw_probabilities(
    monkeypatch, whole, stream, blockers
):
    calls = []

    def predict(t, net, params, x, *, stride=None):
        assert (t, net, params) == (3, 4, 5)
        calls.append((x.copy(), stride))
        return stream if stride else whole

    monkeypatch.setattr(run.model, "classify", predict)
    prefix = np.random.default_rng(711).integers(-32000, 32000, 65 * 1280)
    meter = run.Meter(3, 5, 4)
    masses = meter(prefix.astype("<f4") / np.float32(32768))
    assert masses == (*whole, 1 - sum(whole))
    assert meter.outputs.hexdigest() == sha(encode([whole, stream]))
    assert [s for _, s in calls] == [None, 4]
    assert calls[0][0].shape == (260, 24)
    np.testing.assert_array_equal(calls[0][0], calls[1][0])
    with pytest.raises(Invalid, match="wn2_count"):
        meter.summary(2)
    reports = [_record(1), _record(2)]
    reports[1]["performance"].update(changed=meter.changed, max_error=meter.max_error)
    assert run.compare(reports) == dict(
        discard=bool(blockers), blockers=blockers, production_authorized=False
    )


def test_float32_excess_is_not_a_different_winner_or_a_hidden_error(monkeypatch):
    for pair in ((1.0, 2**-23), (2**-23, 1.0), (0.5, 0.5 + 2**-24)):
        masses = run._masses(pair)
        assert sum(masses) == 1 and masses[2] == 0.0
        assert max(masses) == max(pair)
        assert run.base.winner(masses) == run.base.winner(pair)
    raw = ((2**-24, 1.0), (0.0, 1.0))
    replies = iter(raw)
    monkeypatch.setattr(run.model, "classify", lambda *a, **kw: next(replies))
    meter = run.Meter(None, None, None)
    assert meter(np.zeros(1280, dtype="<f4")) == (0.0, 1.0, 0.0)
    assert meter.max_error == 2**-24 and meter.outputs.hexdigest() == sha(encode(raw))


@pytest.mark.parametrize(
    "value",
    [
        (0.0, float("nan")),
        (1.0, 2**-22),
        (0.0, -1e-12),
        (1.1, 0.0),
        (False, 0.1),
        (1.0,),
        (0.1, 0.0, 0.9),
        [0.9, 0.1],
    ],
)
def test_bad_stream_never_counts_as_agreement(monkeypatch, value):
    results = iter([(0.1, 0.2), value])
    monkeypatch.setattr(run.model, "classify", lambda *a, **kw: next(results))
    meter = run.Meter(None, None, None)
    with pytest.raises(Invalid, match="wn3_states"):
        meter(np.zeros(1280, dtype="<f4"))
    assert not meter.timings


def test_bad_frontend_blocks_second_evaluation(monkeypatch):
    calls = []

    def predict(*args):
        calls.append(1)
        return (0.2, 0.6)

    monkeypatch.setattr(run.model, "classify", predict)
    monkeypatch.setattr(run.base, "features", lambda pcm: np.ones((4, 24)))
    with pytest.raises(Invalid, match="wn3_features"):
        run.Meter(None, None, None)(np.zeros(1280, dtype="<f4"))
    assert calls == [1]


def test_pair_order_control_veto_and_raw_stream_repeat():
    a, b = _record(1), _record(2)
    for records in ([a], [b, a], [a, a], [a | {"replica": True}, b]):
        with pytest.raises(Invalid, match="wn3_order"):
            run.compare(records)
    b["transfer"]["state_pairs_sha256"] = "7" * 64
    assert run.compare([a, b])["blockers"] == ["report_drift"]
    b["transfer"].update(decisions_sha256="1" * 64, discard=True, blockers=["controls"])
    assert run.compare([a, b])["blockers"] == [
        "controls",
        "decision_drift",
        "report_drift",
    ]
    a["transfer"]["discard"] = True
    with pytest.raises(Invalid, match="wn2_discard"):
        run.compare([a, b])


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Real report, fit replica checks and scorer. No Torch or input acquisition."""
    root = tmp_path.resolve()
    root.chmod(0o700)
    producer = "b" * 40
    timing = sha(b"timing")
    for name in run.fit.times.OUTPUTS:
        run.store.publish(root / name, b"timing")
    proof = run.fit.report(
        producer, run.fit.source(), timing, b"weights", [[0.9, 0.8]] * 24, {}
    )
    for name in run.fit.REPLICAS:
        run.store.store_new(
            root, root / name, {run.fit.REPORT: proof, run.fit.BLOB: b"weights"}
        )
    args = [str(root), "--timing", timing, "--fit", sha(proof), "--producer", producer]
    monkeypatch.setattr(run.exp, "source", lambda: dict(git="c" * 40))
    monkeypatch.setattr(run.fit.fit, "runtime", lambda: None)
    monkeypatch.setattr(run.base, "restore", lambda t, raw: (None, None))
    monkeypatch.setattr(run.fit, "data", lambda r, pin: ([], []))
    # Keep WN1 denominators, but only two prefixes reach the classifier.
    rows = prior._matrix()
    cases = []
    buffers = {}
    for i, row in enumerate(rows):
        if i in (0, 48):
            pcm = np.zeros(row["frames"] * 1280, dtype="<i2")
            if i == 0:
                pcm[0] = 2048
            pcm[(row["pulse"] + 1) * 1280 :] = -3000
            raw = run.score.ai.bank.io.to_wave(pcm.tobytes())
            buffers[str(i) + ".wav"] = raw
            cases.append(dict(id=str(i), sha256=sha(raw), samples=len(pcm)))
        else:
            row.update(pulse=None, result="no_vad")
            cases.append({})
    monkeypatch.setattr(run.score, "_verified", lambda r: (rows, cases, "0" * 64))
    monkeypatch.setattr(
        run.score.ai.cache, "read", lambda root, name, pin: buffers[name]
    )
    strides = []

    def predict(t, net, params, x, *, stride=None):
        assert x.shape == (184, 24)
        strides.append(stride)
        return (0.0, 0.98) if x.any() else (0.0, 0.0)

    monkeypatch.setattr(run.model, "classify", predict)
    previous = os.umask(0o077)
    try:
        yield root, args, strides
    finally:
        os.umask(previous)


def test_two_private_process_reports_rebuild_and_never_overwrite(lab, capsys):
    root, args, strides = lab
    pins = []
    for i, name in enumerate(run.OUTPUTS, start=1):
        assert run.main([*args, "--replica", str(i)]) == 0
        out, err = capsys.readouterr()
        raw = run.store.locked(root / name)
        assert out == sha(raw) + "\n" and err == ""
        pins.append(sha(raw))
        item = json.loads(raw)
        assert item["replica"] == i and item["mass_order"] == ["on", "off", "residual"]
        assert item["timing_sha256"] == args[2] and item["fit_sha256"] == args[4]
        assert not item["independent_validation"] and not item["production_authorized"]
        transfer = item["transfer"]
        assert transfer["all"]["waves"] == 1152 and transfer["all"]["classified"] == 2
        assert transfer["missing_literal"]["opportunity"]["correct_clear"] == 1
        assert (
            not transfer["discard"]
            and b"blind-" not in raw
            and str(root).encode() not in raw
        )
    assert run.main([*args, "--replica", "1"]) == 2
    assert run.main([*args, "--verify", *reversed(pins)]) == 2
    assert len(strides) == 8
    assert capsys.readouterr() == ("", "wn3_failure\n" * 2)
    assert run.main([*args, "--verify", *pins]) == 0
    assert strides == [None, 4] * 8
    assert json.loads(capsys.readouterr().out) == dict(
        discard=False, blockers=[], production_authorized=False
    )


@pytest.mark.parametrize(
    "change",
    [
        "pin",
        "producer",
        "timing",
        "second_fit",
        "late_table",
        "late_fit",
        "dirty",
        "private",
    ],
)
def test_no_report_with_unverified_or_changed_evidence(
    lab, monkeypatch, change, capsys
):
    root, args, calls = lab
    weights = root / run.fit.REPLICAS[1] / run.fit.BLOB
    if change == "pin":
        args[4] = "0" * 64
    elif change == "producer":
        args[6] = "0" * 40
    elif change == "timing":
        args[2] = "0" * 64
    elif change == "second_fit":
        weights.write_bytes(b"changed")
    elif change.startswith("late"):
        original = run.score.run

        def changed(*a):
            result = original(*a)
            path = weights if change == "late_fit" else root / run.fit.times.OUTPUTS[0]
            path.write_bytes(b"private detail")
            return result

        monkeypatch.setattr(run.score, "run", changed)
    elif change == "dirty":
        ids = iter(["before", "after"])
        monkeypatch.setattr(run.exp, "source", lambda: next(ids))
    else:
        root.chmod(0o755)
    assert run.main([*args, "--replica", "1"]) == 2
    assert not (root / run.OUTPUTS[0]).exists()
    assert bool(calls) == (change.startswith("late") or change == "dirty")
    assert capsys.readouterr() == ("", "wn3_failure\n")


@pytest.mark.parametrize(
    "change",
    [
        "timing",
        "bad_n",
        "nan",
        "reverse",
        "bool",
        "negative",
        "unbounded",
        "extra",
        "rss",
        "huge",
        "stream",
        "decision",
        "late",
        "order",
        "seal",
    ],
)
def test_only_validated_clocks_and_memory_can_differ(tmp_path, monkeypatch, change):
    root = tmp_path.resolve()
    root.chmod(0o700)
    items = [_record(1), _record(2)]
    old = items[0]["performance"]
    slot = old["stream_prefix_ms"]
    if change == "bad_n":
        slot["n"] = 1
    elif change == "reverse":
        slot["p50"] = 9.0
    elif change == "bool":
        slot["p95"] = True
    elif change == "negative":
        slot["p50"] = -1
    elif change == "unbounded":
        slot["p99"] = 10**400
    elif change == "extra":
        slot["p90"] = 3.5
    elif change == "rss":
        old[run.RSS] = False
    elif change == "huge":
        old[run.RSS] = 2**63
    elif change == "stream":
        old["max_error"] = 1e-7
    elif change == "decision":
        items[0]["transfer"]["decisions_sha256"] = "c" * 64
    elif change == "order":
        items.reverse()
    pins = []
    for i, (name, r) in enumerate(zip(run.OUTPUTS, items, strict=True)):
        proof = encode(r)
        if change == "nan" and i == 0:
            proof = proof.replace(b'"p95":2.0', b'"p95":NaN')
        run.store.publish(root / name, proof)
        pins.append(sha(proof))
    if change == "seal":
        pins[1] = "0" * 64
    calls = []

    def acquire(r, t, idx, *args):
        calls.append(idx)
        measured = _record(idx)
        measured["performance"]["prefix_ms"]["p50"] = 0.01
        measured["performance"][run.RSS] = 5678
        if change == "late" and idx == 2:
            (root / run.OUTPUTS[0]).write_bytes(b"changed")
        return measured

    monkeypatch.setattr(run, "result", acquire)
    if change == "timing":
        assert not run.verify(root, None, pins, None, None, None)["discard"]
        assert calls == [1, 2]
    else:
        with pytest.raises(Invalid):
            run.verify(root, None, pins, None, None, None)
        if change in ("seal", "order", "nan"):
            assert not calls


def test_stream_failures_are_published_for_diagnosis_and_vetoed_on_repeat(
    lab, monkeypatch, capsys
):
    root, args, _ = lab
    predict = run.model.classify

    def unstable(t, net, params, x, *, stride=None):
        pair = predict(t, net, params, x, stride=stride)
        return (0.0, 0.94) if stride and pair[1] else pair

    monkeypatch.setattr(run.model, "classify", unstable)
    pins = []
    for idx, name in enumerate(run.OUTPUTS, start=1):
        assert run.main([*args, "--replica", str(idx)]) == 0
        pin = capsys.readouterr().out.strip()
        pins.append(pin)
        item = json.loads(run.store.locked(root / name, pin))
        assert not item["transfer"]["discard"]
        assert item["performance"]["changed"] == 1
        assert item["performance"]["max_error"] == pytest.approx(0.04)
    assert run.main([*args, "--verify", *pins]) == 0
    assert json.loads(capsys.readouterr().out) == dict(
        discard=True,
        blockers=["stream_drift", "stream_error"],
        production_authorized=False,
    )
    # A later, stable classifier cannot authenticate those two earlier passes.
    monkeypatch.setattr(run.model, "classify", predict)
    assert run.main([*args, "--verify", *pins]) == 2
    assert capsys.readouterr() == ("", "wn3_failure\n")
    for name, pin in zip(run.OUTPUTS, pins, strict=True):
        run.store.locked(root / name, pin)


def test_invalid_runtime_or_cli_does_not_echo_diagnostics(lab, monkeypatch, capsys):
    root, args, _ = lab

    def unavailable():
        raise Invalid("wn3_private_detail")

    monkeypatch.setattr(run.fit.fit, "runtime", unavailable)
    assert run.main([*args, "--replica", "1"]) == 2
    assert capsys.readouterr() == ("", "wn3_failure\n")
    with pytest.raises(SystemExit) as exc:
        run.main([*args, "--replica", "1", "--verify", "private_detail", "other"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "private_detail" not in err and str(root) not in err
    assert not any((root / name).exists() for name in run.OUTPUTS)
