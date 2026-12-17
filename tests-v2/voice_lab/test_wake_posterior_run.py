"""WN6 transfer. Synthetic doubles and an independent, pinned previous run."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_wake_complete_run import _engine, _report
from test_wake_complete_score import synthetic_grid
import wake_posterior_run as run


PINS = ("4" * 64, "6" * 64)
WEIGHT = "c" * 64


def _baseline(i):
    return dict(
        schema="nexa-synthetic-wn5-transfer-v1",
        production_authorized=False,
        independent_validation=False,
        synthetic_only=True,
        **_report(i),
        observations={},
        wave_results_sha256=sha(encode({})),
        source={"test": [1]},
        weights=run.WEIGHTS,
        git=run.BASELINE,
        producer=run.old.PRODUCER,
        held=run.old.HELD,
        bank=run.fit.cache.BANK,
        wn4=run.old.initial.FIT,
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("git", "a" * 40),
        ("wn4", "a" * 64),
        ("producer", "b" * 40),
        ("replica", True),
        ("production_authorized", True),
        ("source", {}),
        ("weights", "d" * 64),
        ("bank", "e" * 64),
        ("held", "1" * 64),
        ("wave_results_sha256", "c" * 64),
        ("observations", {"other": []}),
        ("independent_validation", True),
        ("synthetic_only", False),
        ("extra", 1),
        ("schema", "next"),
        ("ready", 42),
        (None, None),
    ],
)
def test_reference_requires_two_stable_producers(tmp_path, monkeypatch, key, value):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = []
    for i, name in enumerate(run.old.OUTPUTS, 1):
        r = _baseline(i)
        if key and i == 1:
            r[key] = value
        raw = encode(r)
        run.store.publish(root / name, raw)
        pins.append(sha(raw))
    monkeypatch.setattr(run, "REFERENCES", pins)

    def second():
        return run._baseline(root, 2, {"test": (1,)})

    if key:
        with pytest.raises(Invalid):
            second()
    else:
        assert second() == _baseline(2)
        (root / run.old.OUTPUTS[0]).write_bytes(b"changed")
        with pytest.raises(Invalid):
            second()


def _fixture(monkeypatch):
    ledger = synthetic_grid()
    torch, rows = _engine(ledger, monkeypatch)
    for i, (_, _, raw) in enumerate(rows):
        key = "ba15" if i < 1152 else "wn4v"
        ledger[key][i if i < 1152 else i - 1152]["pcm_sha256"] = sha(raw)
    prior = run.old.score.summarize(ledger)
    prior.update(observations=ledger, wn1_trace="stable", ready=1536)
    calls = []

    def posterior(session, clip):
        assert session == "es"
        calls.append(int(clip[0]))
        return ("encoded", clip)

    def classify(t, net, params, z):
        assert t is torch and net == "posterior" and params == () and z[0] == "encoded"
        return run.old.fit.model.classify(t, "full", "scale", z[1])

    def verified(t, root, pins, weight, producer, *, replica):
        assert t is torch and pins == PINS and weight == WEIGHT
        assert producer == run.PRODUCER
        return ("posterior", ()), {"base"}, set()

    monkeypatch.setattr(run, "_baseline", lambda *a: prior)
    monkeypatch.setattr(run.fit, "verified", verified)
    monkeypatch.setattr(run.fit.cache, "engine", lambda *_: ("es", {}))
    monkeypatch.setattr(run.fit.cache, "posterior", posterior)
    monkeypatch.setattr(run.fit.model, "classify", classify)
    monkeypatch.setattr(run.fit, "files", lambda *a: {})
    monkeypatch.setattr(run.fit, "_unchanged", lambda *a: None)
    monkeypatch.setattr(run.store, "locked", lambda *a: None)
    monkeypatch.setattr(run.exp, "source", lambda: {"git": "3" * 40})
    return torch, prior, calls


def test_two_passes_are_independent_and_canonical(tmp_path, monkeypatch):
    torch, prior, calls = _fixture(monkeypatch)
    runs = [run.result(tmp_path, torch, i, PINS, WEIGHT) for i in (1, 2)]
    assert calls == [*range(1536), *reversed(range(1536))]
    assert not run.old.compare(runs)["changed"]
    for r in runs:
        assert len(encode(r)) <= run.store.LIMIT
        assert r["pairs"]["after"] == r["pairs"]["before"]
        assert r["observations"] == prior["observations"]
        assert all("ba15_no_improvement" in a["blockers"] for a in r["arms"].values())


@pytest.mark.parametrize(
    "key", ["trace", "ready", "first", "checkout", "source", "seen", "gate", "weights"]
)
def test_no_crossed_verification(tmp_path, monkeypatch, key):
    torch, prior, calls = _fixture(monkeypatch)
    if key == "trace":
        prior["wn1_trace"] = "wrong"
    if key == "ready":
        prior["ready"] -= 1
    if key == "first":
        monkeypatch.setattr(
            run.old.initial.score.front, "window", lambda *a: (29, None)
        )
    if key == "checkout":
        seq = iter(["a", "b"])
        monkeypatch.setattr(run.exp, "source", lambda: {"git": next(seq) * 40})
    if key == "source":
        source, seq = run.source, iter([1, 2])
        monkeypatch.setattr(run, "source", lambda: dict(source(), revision=next(seq)))
    if key == "seen":
        monkeypatch.setattr(
            run.old.initial.fit, "verified", lambda *a, **kw: ({}, {"different"})
        )
    if key == "gate":
        monkeypatch.setattr(run.old.initial.fit.model, "classify", lambda *a: 0.98)
    if key == "weights":
        monkeypatch.setattr(run.fit, "files", lambda root, i, pin: i)
    with pytest.raises(Invalid):
        run.result(tmp_path, torch, 1, PINS, WEIGHT)


def test_skip_posteriors_on_rejected_guard_and_check_overlap(monkeypatch):
    sample = b"pcm"
    rows = [("ba15", {}, sample)]
    gates = run.old.initial.score.front
    monkeypatch.setattr(gates, "window", lambda *a: (10, None))

    def read(a, b):
        return run._measure(None, None, None, None, None, rows, a, b, False)

    monkeypatch.setattr(
        run.old.score.window, "window", lambda *a: ({"first": 10}, None)
    )
    groups, n, costs = read(set(), set())
    assert n == costs["complete"]["n"] == costs["features"]["n"] == 0
    assert costs["address"]["n"] == 1 and groups["ba15"][0]["probs"] is None
    with pytest.raises(Invalid, match="wn6r_overlap"):
        read({sha(sample)}, set())
    clip = np.zeros(1280, dtype="<f4")
    monkeypatch.setattr(
        run.old.score.window, "window", lambda *a: ({"first": 10}, clip)
    )
    with pytest.raises(Invalid, match="wn6r_slice"):
        read(set(), {sha(clip.tobytes())})


def test_rebuild_each_report_before_compare(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    reports, pins = [_report(i) for i in (1, 2)], []
    for r, name in zip(reports, run.OUTPUTS, strict=True):
        raw = encode(r)
        run.store.publish(root / name, raw)
        pins.append(sha(raw))

    def replay(root, torch, i, cache, weights):
        return deepcopy(reports[i - 1])

    monkeypatch.setattr(run, "result", replay)
    assert not run.verify(root, None, pins, PINS, WEIGHT)["changed"]
    with pytest.raises(Invalid):
        run.verify(root, None, pins[::-1], PINS, WEIGHT)
    reports[1]["pairs"] = {}
    with pytest.raises(Invalid, match="wn6r_rebuild"):
        run.verify(root, None, pins, PINS, WEIGHT)


def test_cli_keeps_existing_results_and_redacts_errors(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    path = root / run.OUTPUTS[1]
    path.write_bytes(b"sealed")
    monkeypatch.setattr(run.old.fit.base, "runtime", lambda: None)
    args = [str(root), "--cache", *PINS, "--weights", WEIGHT, "--replica"]
    assert run.main([*args, "2"]) == 2
    assert capsys.readouterr() == ("", "wn6r_occupied\n")
    assert path.read_bytes() == b"sealed"

    def fail(*a):
        raise ValueError(str(tmp_path))

    monkeypatch.setattr(run, "result", fail)
    assert run.main([*args, "1"]) == 2
    assert capsys.readouterr() == ("", "wn6r_failed\n")
    assert not (root / run.OUTPUTS[0]).exists()

    def caught(*a):
        raise Invalid("wn6r_hidden_data")

    monkeypatch.setattr(run, "result", caught)
    assert run.main([*args, "1"]) == 2
    assert capsys.readouterr() == ("", "wn6r_failed\n")

    def racing(*a):
        (root / run.OUTPUTS[0]).write_bytes(b"someone-else")
        return {"completed": True}

    monkeypatch.setattr(run, "result", racing)
    assert run.main([*args, "1"]) == 2
    assert capsys.readouterr() == ("", "wn6r_failed\n")
    assert (root / run.OUTPUTS[0]).read_bytes() == b"someone-else"


@pytest.mark.parametrize(
    "key,bad", [("p50", 1.0), ("p95", None), ("n", False), ("n", 1535)]
)
def test_reject_bad_elapsed_records_even_with_matching_predictions(
    tmp_path, monkeypatch, key, bad
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = []
    for i, name in enumerate(run.OUTPUTS, 1):
        r = _report(i)
        if i == 2:
            r["performance"]["features"][key] = bad
        raw = encode(r)
        run.store.publish(root / name, raw)
        pins.append(sha(raw))
    monkeypatch.setattr(run, "result", lambda root, torch, i, c, w: _report(i))
    with pytest.raises(Invalid):
        run.verify(root, None, pins, PINS, WEIGHT)
