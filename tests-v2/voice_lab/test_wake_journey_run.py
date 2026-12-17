"""Rebuild WN7 accounting from synthetic doubles. No filesystem audio or model."""

from copy import deepcopy
import io
import wave

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_wake_journey_score import _closed, _absent, LITERAL, OFF, ON, REJECT
import wake_journey_run as run

CACHE = ("a" * 64, "b" * 64)
WEIGHTS = "3" * 64


def _cases():
    return run.fj._matrix([r for s in run.fj.SPLITS for r in _manifest(s)])[0]


def _ledger(cases):
    return [
        dict(
            id=k,
            pcm_sha256=sha(k.encode()),
            trace=_closed(c["samples"]),
            wn5=REJECT,
            wn6=REJECT,
        )
        for k, c in cases.items()
    ]


def test_before_alone_changes_both_seals_but_never_fabricates_a_candidate_risk():
    cases = _cases()
    obs = _ledger(cases)
    a = run.score.summarize(cases, obs)
    row = next(x for x in obs if cases[x["id"]]["cohort"] == "control")
    row["wn5"] = ON
    b = run.score.summarize(cases, obs)
    answers = [None] * len(obs)
    answers[obs.index(row)] = "on"
    assert b["decisions_sha256"] == sha(
        encode(dict(wn5=answers, wn6=[None] * len(obs)))
    )
    assert b["decisions_sha256"] != a["decisions_sha256"]
    assert b["wave_results_sha256"] != a["wave_results_sha256"]
    assert (
        "exposed" not in b["blockers"]
        and b["controls"]["risks"]["exposed"]["resolved"] == 1
    )
    row["wn6"] = ON
    c = run.score.summarize(cases, obs)
    assert (
        "exposed" in c["blockers"]
        and c["controls"]["risks"]["exposed"]["retained"] == 1
    )


def test_raw_wave_must_be_the_authenticated_canonical_container(tmp_path):
    body = io.BytesIO()
    with wave.open(body, "wb") as w:
        w.setparams((1, 2, 16000, 1280, "NONE", ""))
        w.writeframes(bytes(1280 * 2))
    path = tmp_path.resolve() / "tune"
    path.mkdir()
    key = "tune-0-000-0"
    f = path / (key + ".wav")
    data = body.getvalue()
    f.write_bytes(data)
    c = dict(split="tune", id=key, sha256=sha(data), samples=1280)

    def read():
        return run._pcm(path.parent, c, run.fj.files._Files())

    assert read() == bytes(2560)
    for bad in (data[:-1], data + b"x", data[:36] + b"other123" + data[44:]):
        f.write_bytes(bad)
        c["sha256"] = sha(bad)
        with pytest.raises(Invalid, match="wn7_pcm"):
            read()
    f.write_bytes(data)
    with pytest.raises(Invalid):
        read()


def _windows(monkeypatch, cases, reader):
    front = run.wn6.old.initial.score.front
    engine = object()
    monkeypatch.setattr(front, "engine", lambda *_: engine)
    monkeypatch.setattr(run, "_pcm", lambda root, c, files: c["id"].encode())

    def window(e, raw):
        assert e is engine
        k = raw.decode()
        return reader(k, _closed(cases[k]["samples"]))

    monkeypatch.setattr(run.wn6.old.score.window, "window", window)


@pytest.mark.parametrize(
    "issue", ["raw", "clip", "duplicate", "changed", "missing", "mismatch"]
)
def test_an_identical_silence_or_a_late_change_must_not_go_unnoticed(
    monkeypatch, issue
):
    cases = {k: dict(id=k, samples=1280 * 130) for k in ("one", "two")}

    def reader(k, trace):
        if issue == "mismatch":
            trace["samples"] += 1280
        return trace, None if issue == "missing" else np.zeros(1280, dtype=np.float32)

    _windows(monkeypatch, cases, reader)
    if issue == "duplicate":
        cases["two"]["id"] = "one"
    raw = {sha(b"one")} if issue == "raw" else set()
    clips = {sha(bytes(1280 * 4))} if issue == "clip" else set()
    with pytest.raises(Invalid):
        for _, clip in run._signals(None, cases, False, raw, clips, dict(window=[])):
            if issue == "changed":
                clip.setflags(write=True)
                clip[0] = 1.0


def _synthetic(monkeypatch):
    cases = _cases()
    by_index = list(cases)
    keys = {k: i for i, k in enumerate(by_index)}

    def reader(key, trace):
        if keys[key] == 4:
            r = dict(trace=trace)
            _absent(r, "no_vad")
            return r["trace"], None
        return trace, np.array([keys[key]], dtype=np.float32)

    _windows(monkeypatch, cases, reader)
    monkeypatch.setattr(run, "_bank", lambda root: cases)
    monkeypatch.setattr(run.exp, "source", lambda: dict(git="2" * 40))
    first = run.wn6.old.fit
    second = run.wn6.fit

    def restore(name):
        def restored(t, root, *args, replica):
            assert replica in (1, 2)
            if name == "wn5":
                assert args == (
                    run.wn6.WEIGHTS,
                    run.wn6.old.PRODUCER,
                    second.cache.BANK,
                )
            else:
                assert args == (CACHE, WEIGHTS, run.wn6.PRODUCER)
            return (name, ()), {"else"}, {"else"}

        return restored

    seen = []

    def vote(torch, name, params, feature):
        pos = int(feature[0])
        seen.append((name, pos))
        assert torch == "cpu" and params == ()
        if name == "wn6" and by_index[pos] == LITERAL:
            return OFF
        return REJECT

    for name, mod in (("wn5", first), ("wn6", second)):
        monkeypatch.setattr(mod, "verified", restore(name))
        monkeypatch.setattr(mod.model, "classify", vote)
        monkeypatch.setattr(mod, "files", lambda *a: {})
    monkeypatch.setattr(first.data, "features", lambda clip: clip)
    monkeypatch.setattr(second.cache, "engine", lambda *_: ("ctc", {}))
    monkeypatch.setattr(second.cache, "posterior", lambda session, x: x)
    monkeypatch.setattr(second, "_unchanged", lambda *a: None)
    return cases, seen


def test_different_model_order_constant_predictions_and_no_call_on_abstention(
    monkeypatch,
):
    cases, seen = _synthetic(monkeypatch)
    inventory = run.preflight(None)
    assert not seen and inventory["closed"] == 1203
    runs = [run.result(None, "cpu", i, CACHE, WEIGHTS) for i in (1, 2)]
    direct = [(name, i) for i in range(len(cases)) if i != 4 for name in ("wn5", "wn6")]
    assert seen == direct + direct[::-1]
    assert run.compare(runs)["changed"] is False
    for r in runs:
        assert r["inventory"] == inventory["inventory"]
        assert r["literal"]["gained"] == 1 and r["ready"] == 1203
        assert r["performance"]["window"]["n"] == 1204
        assert r["performance"]["complete"]["n"] == 1203
        assert LITERAL not in encode(r).decode() and len(encode(r)) <= run.store.LIMIT
    runs[1]["inventory"] = "a" * 64
    assert "order_changed" in run.compare(runs)["blockers"]


@pytest.mark.parametrize("family", ["wn5", "wn6"])
def test_one_changed_verdict_only_in_reverse_fails_replay(
    tmp_path, monkeypatch, family
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    cases, seen = _synthetic(monkeypatch)
    pins = []
    for i, name in enumerate(run.OUTPUTS, 1):
        raw = encode(run.result(root, "cpu", i, CACHE, WEIGHTS))
        run.store.publish(root / name, raw)
        pins.append(sha(raw))

    assert not run.verify(root, "cpu", pins, CACHE, WEIGHTS)["changed"]
    # A model that yields one different decision in just the opposite order.
    # The receipts are unchanged and valid. Only recomputation can catch it.
    seen.clear()
    literal = list(cases).index(LITERAL)
    n = 2 * (len(cases) - 1)
    mod = run.wn6.fit.model if family == "wn6" else run.wn6.old.fit.model
    original = mod.classify
    changes = []

    def drift(*args):
        p = original(*args)
        if len(seen) > n and seen[-1] == (family, literal):
            changes.append(p)
            return ON
        return p

    monkeypatch.setattr(mod, "classify", drift)
    with pytest.raises(Invalid, match="wn7_rebuild"):
        run.verify(root, "cpu", pins, CACHE, WEIGHTS)
    assert changes == [OFF if family == "wn6" else REJECT]
    assert len(seen) == 2 * n


@pytest.mark.parametrize(
    "field,wrong",
    [("n", True), ("n", 1203), ("p50", -1), ("p99", float("inf")), ("p95", 0)],
)
def test_malformed_performance_is_rejected(field, wrong):
    cost = _report(1)["performance"]
    cost["window"][field] = wrong
    with pytest.raises(Invalid):
        run._cost(cost, run.TOTAL)


@pytest.mark.parametrize("wrong", [0, 3, True, None])
def test_no_unpinned_replicas(wrong):
    with pytest.raises(Invalid, match="wn7_replica"):
        run.result(None, None, wrong, CACHE, WEIGHTS)


def test_different_training_sets_forbid_transfer(monkeypatch):
    _synthetic(monkeypatch)
    monkeypatch.setattr(
        run.wn6.fit, "verified", lambda *a, **kw: ((), {"else"}, {"changed"})
    )
    with pytest.raises(Invalid, match="wn7_training"):
        run.result(None, None, 1, CACHE, WEIGHTS)


def _report(i):
    meta = {k: dict(n=run.TOTAL, p50=1, p95=2, p99=3) for k in run.STAGES}
    return dict(
        replica=i, ready=run.TOTAL, blockers=[], performance=dict(meta, rss_kib=i)
    )


def test_cli_rebuilds_both_samples_including_the_second_receipt(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    reports = [_report(i) for i in (1, 2)]
    monkeypatch.setattr(run.wn6.old.fit.base, "runtime", lambda: "cpu")
    monkeypatch.setattr(
        run, "result", lambda root, t, i, c, p: deepcopy(reports[i - 1])
    )
    monkeypatch.setattr(run, "preflight", lambda root: dict(closed=0))
    args = [str(root), "--weights", WEIGHTS, "--cache", *CACHE]
    assert run.main([str(root), "--preflight"]) == 0
    assert capsys.readouterr() == ('{"closed":0}\n', "")
    for bad in (
        [*args, "--preflight"],
        [str(root), "--replica", "1"],
        [str(root), "--weights", WEIGHTS, "--replica", "2"],
    ):
        assert run.main(bad) == 2
        assert capsys.readouterr() == ("", "wn7_args\n")
    pins = []
    for i, r in enumerate(reports, 1):
        assert run.main([*args, "--replica", str(i)]) == 0
        pins.append(sha(encode(r)))
        assert capsys.readouterr() == (pins[-1] + "\n", "")
    assert run.main([*args, "--replica", "1"]) == 2
    assert capsys.readouterr() == ("", "wn7_occupied\n")
    assert run.main([*args, "--verify", *pins]) == 0
    assert "false" in capsys.readouterr().out
    assert run.main([*args, "--verify", *pins[::-1]]) == 2
    capsys.readouterr()
    reports[1]["decisions_sha256"] = "a" * 64
    assert run.main([*args, "--verify", *pins]) == 2
    assert capsys.readouterr() == ("", "wn7_rebuild\n")
