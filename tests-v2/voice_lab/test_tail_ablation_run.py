"""WT6. No engine or recorded inputs needed for contract tests."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import tail_ablation_run as run
from experiment import Invalid
from hybrid_run import encode, sha


def pair(word):
    return dict(
        reads=[
            dict(
                text=word,
                latency_ms=2,
                model_id=run.binder.MODEL,
                no_speech_prob=0.02,
                avg_logprob=-0.1,
                compression_ratio=1.2,
            )
            for _ in range(2)
        ],
        cpu_ms=8.7,
        latency_ms=10.4,
        reread_ms=9,
        reread_padding_ms=320,
    )


def items():
    a = np.array([1, 2], dtype="<f4")
    return [
        SimpleNamespace(meta={"identical": False}, a=a, b=a * 0, original=pair("x")),
        SimpleNamespace(meta={"identical": False}, a=None, b=None, original=None),
        SimpleNamespace(meta={"identical": False}, a=a + 1, b=None, original=pair("x")),
    ]


def produce(root, jobs):
    return dict(
        samples=[[i, [5000, 50, 0], 1240] for i in [0, len(jobs)]],
        load={"load_ms": 100, "before": [10000, 50, 0], "ready": [5000, 55, 1]},
        results=[
            [i, arm, sha(pcm), pair("x" if arm == "a" else "y")] for i, arm, pcm in jobs
        ],
    )


def acquisition(direction):
    t = items()
    raw = produce(None, run._order(t, direction))
    return dict(**raw, identity={}, direction=direction)


def test_jobs_include_abstentions_in_fixed_slots_but_never_infer_a_missing_read():
    jobs = run._order(items(), "forward")
    assert [(i, k) for i, k, _ in jobs] == [(0, "a"), (0, "b"), (2, "a")]
    assert [(i, k) for i, k, _ in run._order(items(), "reverse")] == [
        (2, "a"),
        (0, "b"),
        (0, "a"),
    ]
    x, y = (
        run._verify(encode(acquisition(d)), items(), {}, d)[0] for d in run.DIRECTIONS
    )
    assert x == y and x[2]["b"] is x[1]["a"] is x[1]["b"] is None
    assert not any(run._compare(x, y, items()).values())


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x.update(extra=None),
        lambda x: x.update(direction="reverse"),
        lambda x: x.update(identity={"more": False}),
        lambda x: x["results"].pop(),
        lambda x: x["results"].reverse(),
        lambda x: x["results"][0].__setitem__(0, False),
        lambda x: x["results"][1].__setitem__(1, "a"),
        lambda x: x["results"][1].__setitem__(2, "0" * 64),
        lambda x: x["results"][0][3].update(reread_padding_ms=0),
        lambda x: x["results"][0][3].update(cpu_ms=True),
        lambda x: x["results"][0][3]["reads"][0].update(no_speech_prob=2),
        lambda x: x["results"][0][3]["reads"][1].update(model_id="unbound"),
        lambda x: x["results"][0][3]["reads"].pop(),
        lambda x: x["samples"].pop(),
        lambda x: x["samples"][1].__setitem__(0, True),
        lambda x: x["load"].update(ready=[1024, 50, 0]),
        lambda x: x["load"].update(before=[4050, 50, 0]),
        lambda x: x["load"].update(load_ms=-1),
    ],
)
def test_verify_refuses_wrong_pass_and_resource_history(change):
    data = acquisition("forward")
    change(data)
    with pytest.raises(Invalid):
        run._verify(encode(data), items(), {}, "forward")


def test_drift_is_detected_per_arm_and_against_the_historical_acquisition():
    x = run._verify(encode(acquisition("forward")), items(), {}, "forward")[0]
    y = deepcopy(x)
    for a in ("a", "b"):
        y[0][a]["reads"][0]["latency_ms"] += 1
        y[0][a]["latency_ms"] += 1
    assert not any(run._compare(x, y, items()).values())
    y[0]["a"]["reads"][1]["avg_logprob"] -= 0.000001
    x[0]["b"]["reads"][0]["text"] = "changed"
    x[2]["a"]["reads"][0]["compression_ratio"] += 0.1
    y[2] = deepcopy(x[2])
    t = items()
    t[0].meta["identical"] = True
    assert run._compare(x, y, t) == dict(
        acquisition_a=1, replica_a=1, replica_b=1, identical_input=1
    )


def test_golden_and_corrupted_reports(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setattr(run, "_open", lambda root: (items(), ({"test": 1}, None)))
    monkeypatch.setattr(run, "_produce", produce)
    monkeypatch.setattr(
        run.metrics,
        "summarize",
        lambda rows: dict(discarded=True, blocked_by=["no_gain"]),
    )
    base = tmp_path, "t"
    identity = run.execute(*base, "preflight")
    pins = {d: run.execute(*base, d, identity) for d in run.DIRECTIONS}
    for d in pins:
        assert run.execute(*base, d, identity, verify=pins[d]) == pins[d]
    seal = run.execute(*base, "score", identity, **pins)
    assert run.execute(*base, "score", identity, **pins, verify=seal) == seal
    raw = run.parse(run._read(tmp_path / "wt6-t-score", seal))
    assert raw["discarded"] and raw["blocked_by"] == ["no_gain"] and not raw["invalid"]
    assert not raw["decision_measured"] and "results" not in raw
    with pytest.raises(Invalid):
        run.execute(*base, "score", identity, **pins)
    # Even a valid old score may not be used to hide a changed input.
    (tmp_path / "wt6-t-reverse" / run.INDEX).write_bytes(b"bad")
    with pytest.raises(Invalid):
        run.execute(*base, "score", identity, **pins, verify=seal)


def test_changed_reference_never_creates_a_favorable_score(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setattr(run, "_open", lambda root: (items(), ({}, None)))

    def drift(root, jobs):
        d = produce(root, jobs)
        for _, arm, _, z in d["results"]:
            if arm == "a":
                z["reads"][0]["text"] = "other"
        return d

    monkeypatch.setattr(run, "_produce", drift)
    monkeypatch.setattr(
        run.metrics, "summarize", lambda rows: pytest.fail("invalid replica scored")
    )
    key = sha(encode({}))
    pins = {d: run.execute(tmp_path, "x", d, key) for d in run.DIRECTIONS}
    pin = run.execute(tmp_path, "x", "score", key, **pins)
    report = run.parse(run._read(tmp_path / "wt6-x-score", pin))
    assert report["invalid"] and report["discarded"] and report["summary"] is None
    assert report["blocked_by"] == ["acquisition_a"]


def test_impossible_names_and_missing_inputs_do_not_emit_any_text(tmp_path, capsys):
    for args in (
        [],
        ["../inputs", "score"],
        ["x", "forward"],
        ["x", "preflight", "--verify", "s"],
    ):
        assert run.main([str(tmp_path), *args]) == 1
        assert capsys.readouterr() == ("", "")
