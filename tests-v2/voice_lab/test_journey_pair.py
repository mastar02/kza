"""No recordings or local services are required by the evaluator tests."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import journey_pair as p


def _pair():
    return [
        dict(
            binary=k,
            sha256=v,
            options=dict(
                arm="reference",
                order="forward",
                scene="solo",
                initial="primary",
                model="silent",
                fault="none",
            ),
            acquisitions=[dict(pin=sha(encode(k)))],
        )
        for k, v in p.NATIVES.items()
    ]


def test_order_sensitive_repetitions_are_not_wins():
    a, b = _pair()[:2]
    d = dict(changed=3, blockers=[])
    assert not p._match(a, b, d)["discard"]
    b["options"]["order"] = "reverse"
    with pytest.raises(Invalid):
        p._match(a, b, d)
    b.update(binary=a["binary"], sha256=a["sha256"])
    assert p._match(a, b, d) == dict(
        repetition=True,
        order_changed=True,
        discard=True,
        blockers=["repeat_divergence"],
    )
    assert not p._match(a, b, dict(changed=0, blockers=[]))["discard"]
    d["blockers"] = ["accidental"]
    assert p._match(a, b, d)["blockers"] == ["accidental", "repeat_divergence"]
    assert d["blockers"] == ["accidental"]


@pytest.mark.parametrize("field", ("arm", "scene", "initial", "fault", "model", "pin"))
def test_same_scenario_distinct_observations_required(field):
    a, b = _pair()[:2]
    if field == "pin":
        b["acquisitions"] = deepcopy(a["acquisitions"])
    else:
        b["options"][field] = "other"
    with pytest.raises(Invalid):
        p._match(a, b, {"changed": 0, "blockers": []})


@pytest.mark.parametrize(
    "spec",
    (
        [],
        None,
        ["bad"],
        ["../bank=" + "f" * 64],
        ["ref=" + "1" * 63],
        ["ok=" + "a" * 64] * 14,
    ),
)
def test_only_closed_set_of_direct_children(tmp_path, spec):
    with pytest.raises(Invalid):
        p._series(tmp_path, {}, spec)


@pytest.mark.parametrize(("k", "v"), list(p.NATIVES.items()))
def test_external_pins_are_independent(monkeypatch, k, v):
    a = dict(identity=dict(worker="fixed"))
    source = dict(git=p.journey_identity.PRODUCER)
    idx = dict(
        source=source,
        binary=dict(git=k, sha256=v),
        options=dict(arm="reference", batch=0),
    )
    monkeypatch.setattr(p, "READS", sha(encode(a["identity"])))
    monkeypatch.setattr(p.journey_identity, "SOURCE", sha(encode(source)))
    assert p._origin(idx, a)[1] == 0
    for other, pin in p.NATIVES.items():
        if k == other:
            continue
        with pytest.raises(Invalid):
            p._origin(dict(idx, binary=dict(git=k, sha256=pin)), a)
    for attr, key in (
        ("binary", "git"),
        ("binary", "sha256"),
        ("source", "git"),
        ("options", "arm"),
        ("options", "batch"),
    ):
        changed = deepcopy(idx)
        changed[attr][key] = "wiring"
        with pytest.raises(Invalid):
            p._origin(changed, a)
    with pytest.raises(Invalid):
        p._origin(idx, dict(identity={}))


def test_population_and_order_cannot_be_inferred_from_successes(tmp_path, monkeypatch):
    cases = {k: dict(id=k, cohort="variant") for k in ("a", "b")}

    def read(root, folder, pin, cases):
        i = int(folder.name[-1])
        return cases, [i], dict(counts={}, load_ns=1), dict(native={}, seq=i)

    monkeypatch.setattr(p.journey_run, "verified", read)
    monkeypatch.setattr(
        p,
        "_origin",
        lambda idx, asr: (
            dict(options=dict(arm="variant", order="forward")),
            idx["seq"],
        ),
    )

    def analyze(root, cases, batch, asr):
        return [dict(case=cases["ab"[batch[0]]], clock={}, signal={})]

    monkeypatch.setattr(p.journey_score, "analyze", analyze)
    monkeypatch.setattr(p.journey_score, "summarize", lambda c, m: ({}, {}))
    monkeypatch.setattr(p.journey_times, "summarize", lambda r, c, s: dict(n=len(r)))
    specs = [f"s{i}=" + str(i) * 64 for i in (0, 1)]
    monkeypatch.setattr(p.journey_reasons, "series", lambda c, r, m: {})
    report, _, _ = p._series(tmp_path, cases, specs)
    assert report["performance"]["n"] == 2
    with monkeypatch.context() as bad:
        bad.setattr(p.journey_reasons, "series", lambda *a: {"a": {"bits": {}}})
        with pytest.raises(Invalid, match="fj_pair_alignment"):
            p._series(tmp_path, cases, specs)
    for others in (specs[:1], specs[::-1], specs[:1] * 2, specs + specs[:1]):
        with pytest.raises(Invalid):
            p._series(tmp_path, cases, others)
    with pytest.raises(Invalid):
        p._series(tmp_path, dict(reversed(list(cases.items()))), specs)
    monkeypatch.setattr(p.journey_score, "analyze", lambda *args: [])
    with pytest.raises(Invalid):
        p._series(tmp_path, cases, specs)


def test_hidden_route_change_is_also_a_repeat_divergence(monkeypatch):
    a, b = _pair()[:2]
    d = dict(n=2, changed=0, blockers=[])
    totals = dict(n=2, changed=2, bits_changed=0, hidden_changes=2)

    def pair(c, x, y, *, repetition):
        assert (x, y) == ("L", "R")
        return dict(total=totals, repeat_divergence=repetition)

    monkeypatch.setattr(p.journey_reasons, "compare", pair)

    def check():
        return p._routes({}, a, b, d, "L", "R")

    decision, routes = check()
    assert not decision["discard"] and routes["total"]["hidden_changes"] == 2
    b.update(binary=a["binary"], sha256=a["sha256"])
    decision, _ = check()
    assert decision["discard"] and decision["blockers"] == ["repeat_divergence"]
    d.update(blockers=["risky"])
    assert check()[0]["blockers"] == ["repeat_divergence", "risky"]
    totals.update(bits_changed=1, hidden_changes=1)
    with pytest.raises(Invalid, match="fj_pair_changes"):
        check()


def test_publish_is_immutable_and_rebuilds(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(p, "build", lambda *args: b"score")
    pin = p.publish(root, "ref", [], [])
    assert p.publish(root, "ref", [], [], pin) == pin == sha(b"score")
    with pytest.raises(Invalid):
        p.publish(root, "ref", [], [])
    with pytest.raises(Invalid):
        p.publish(root, "../unsafe", [], [])
    monkeypatch.setattr(p, "build", lambda *args: b"another")
    with pytest.raises(Invalid):
        p.publish(root, "ref", [], [], pin)
    (root / "fj1-score-ref" / "extra").touch()
    with pytest.raises(Invalid):
        p.publish(root, "ref", [], [], pin)


def test_cli_does_not_disclose_invalid_values(capsys):
    assert p.main(["root", "bad", "--before", "secret", "--after", "secret"]) == 2
    out, err = capsys.readouterr()
    assert not out and err == "fj_pair_failure\n"
