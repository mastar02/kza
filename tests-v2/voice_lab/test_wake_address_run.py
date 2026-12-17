"""WN4. Earliest pulse and a complete replica audit on miniature fixtures."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_address_run as run
from wake_address_run import score as s


def mini():
    rows = []
    for i, c in enumerate(s.old.wn1.CATEGORIES):
        base = dict(category=c, voice=0, profile="near")
        old = dict(
            **base,
            item=0,
            first_vad=4,
            history="undetected",
            when="none",
            result="opportunity",
        )
        new = dict(**base, item="off", onset=10000, end=56000, longer=i == 3)
        rows.extend((("ba15", old, bytes([2 * i])), ("wn4v", new, bytes([2 * i + 1]))))
    return rows


def measure(monkeypatch):
    def window(engine, pcm):
        value = pcm[0]
        if value == 5:
            return None, None
        return 4, value

    monkeypatch.setattr(s.front, "window", window)
    monkeypatch.setattr(
        s.front, "features", lambda x, check=False: memoryview(bytes([x]))
    )

    def judge(arm, features):
        k = features[0]
        return (
            0.99 if k in (0, 1, 2, 3, 4) or (arm == "augmented" and k == 7) else 0.98999
        )

    return judge


def test_population_arms_and_order(monkeypatch):
    judge = measure(monkeypatch)
    a, cost = s.measure_calls(None, mini(), set(), judge, False)
    b, _ = s.measure_calls(None, mini(), set(), judge, True)
    assert encode(a) == encode(b)
    assert cost["vad"]["n"] == 12 and all(
        cost[k]["n"] == 11 for k in ("features", *s.ARMS)
    )
    orig, aug = (a["arms"][k] for k in s.ARMS)
    assert not orig["discard"] and aug["blockers"] == ["wn4v_unaddressed"]
    assert orig["ba15"]["directed_veto"]["detected"] == 2
    assert orig["ba15"]["missing_literal"]["clear"] == 1
    assert orig["ba15"]["total"]["before_voice"] is None
    assert orig["wn4v"]["total"]["opportunities"] is None
    assert orig["wn4v"]["addressed"]["no_vad"] == 1
    assert orig["wn4v"]["total"]["n"] == 6
    assert aug["wn4v"]["by_category"]["quoted"]["detected"] == 1
    assert aug["wn4v"]["above_eight_seconds"]["n"] == 1
    assert aug["wn4v"]["above_eight_seconds"]["false_positives"] == 1
    assert aug["wn4v"]["within_eight_seconds"]["n"] == 5
    assert aug["wn4v"]["by_voice"]["0"]["false_negatives"] == 1
    assert aug["wn4v"]["by_item"]["off"]["repeat_pulses"] == 0
    assert a["augmented_vs_original"]["wn4v"]["by_profile"]["near"]["new_false"] == 1
    rows = mini()
    rows[0][1]["history"] = "published"
    rows[1][1]["onset"] = 20 * 1280
    out, _ = s.measure_calls(None, rows, set(), judge, False)
    for decision in out["arms"].values():
        assert "wn4v_before_voice" in decision["blockers"]
        assert "no_clear_missing_literal" in decision["blockers"]


@pytest.mark.parametrize(
    ("when", "emitted", "possible", "clear"),
    [
        ("before", False, False, False),
        ("pulse", False, False, False),
        ("wait", True, False, False),
        ("fire", True, False, False),
        ("after", True, True, False),
        ("none", True, True, True),
    ],
)
def test_pulse_is_not_an_admission(when, emitted, possible, clear):
    row = dict(
        when=when,
        history="undetected",
        result="opportunity" if possible else "ordinary",
    )
    d = s._decision(row, 15, 1.0)
    assert d["detected"]
    assert (d["emit"], d["opportunity"], d["clear"]) == (emitted, possible, clear)
    assert not s._decision(row, 15, None)["detected"]


def test_fail_instead_of_dropping_rows(monkeypatch):
    judge = measure(monkeypatch)
    rows = mini()
    for invalid in (float("nan"), 1.0001, -1.0, True):
        with pytest.raises(Invalid, match="wn4_value"):
            s.measure_calls(None, rows, set(), lambda arm, x: invalid, False)
    with pytest.raises(Invalid, match="wn4_overlap"):
        s.measure_calls(None, rows, {sha(rows[-1][2])}, judge, False)
    with pytest.raises(Invalid, match="wn4_overlap"):
        s.measure_calls(None, rows + rows[:1], set(), judge, False)
    with pytest.raises(Invalid, match="wn4_roles"):
        s.measure_calls(None, rows[:-1], set(), judge, False)
    rows[0][1]["first_vad"] = 1
    with pytest.raises(Invalid, match="wn4_native"):
        s.measure_calls(None, rows, set(), judge, False)


def test_transfer_reads_same_parameter_order_as_fit(tmp_path, monkeypatch):
    # Exercise the production adapter between _inspect, verified and measure_calls.
    torch = object()
    params, net, x = object(), object(), object()
    observed = []

    def classify(t, model, norm, features):
        assert (t, model, norm, features) == (torch, net, params, x)
        observed.append(True)
        return 0.99

    monkeypatch.setattr(run.fit.model, "restore", lambda *_: (params, net))
    monkeypatch.setattr(run.fit.model, "classify", classify)
    monkeypatch.setattr(run.fit.data, "internal", lambda split, fn: fn(x))
    pair, _ = run.fit._inspect(torch, None, b"flat", [])
    monkeypatch.setattr(
        run.fit, "verified", lambda *a, **k: ({k: pair for k in s.ARMS}, set())
    )
    monkeypatch.setattr(s, "inputs", lambda *_: ([], None))
    monkeypatch.setattr(s.front, "engine", lambda *_: None)

    class Complete(Exception):
        pass

    def calls(engine, rows, exposures, judge, reverse):
        for arm in s.ARMS:
            assert judge(arm, x) == 0.99
        raise Complete

    monkeypatch.setattr(s, "measure_calls", calls)
    with pytest.raises(Complete):
        run.result(tmp_path, torch, 1, "a" * 64)
    assert len(observed) == 1 + len(s.ARMS)


def report(i):
    cost = {
        k: dict(n=1536 if k == "vad" else 1534, p50=0.5, p95=0.9, p99=1.0)
        for k in ("vad", "features", *s.ARMS)
    }
    cost["rss_kib"] = 400
    return dict(
        replica=i,
        ready=1534,
        arms={k: dict(blockers=[]) for k in s.ARMS},
        wave_results_sha256="c" * 64,
        performance=cost,
        production_authorized=False,
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [("n", 1536.0), ("p95", 0.4), ("p50", -1), ("p50", False), ("p99", float("inf"))],
)
def test_clocks_are_not_unchecked_metadata(key, value):
    proof = report(1)
    proof["performance"]["vad"][key] = value
    with pytest.raises(Invalid, match="wn4_time"):
        run._check(proof["performance"], proof["ready"])


def test_fresh_computations_verify_pins_and_reject_semantic_changes(
    tmp_path, monkeypatch
):
    assert run.source()["bank"]["plan_sha256"] == s.held.acoustic.PLAN
    root = tmp_path.resolve()
    root.chmod(0o700)
    pins = []
    reports = [report(1), report(2)]
    for i, r in enumerate(reports):
        body = encode(r)
        pins.append(sha(body))
        run.store.publish(root / run.OUTPUTS[i], body)

    def repeat(root, torch, i, held):
        r = deepcopy(reports[i - 1])
        r["performance"]["rss_kib"] = 900
        return r

    monkeypatch.setattr(run, "result", repeat)
    result = run.verify(root, None, pins, "d" * 64)
    assert not result["changed"] and not result["production_authorized"]
    assert not result["arms"]["original"]["discard"]
    for bad in (pins[:1], pins[::-1], [pins[0], "1" * 64]):
        with pytest.raises(Invalid):
            run.verify(root, None, bad, "d" * 64)
    reports[1]["wave_results_sha256"] = "f" * 64
    changed = run.compare(reports)
    assert changed["changed"]
    assert all(a["blockers"] == ["order_changed"] for a in changed["arms"].values())
    with pytest.raises(Invalid, match="wn4_rebuild"):
        run.verify(root, None, pins, "d" * 64)


def test_simultaneous_gains_and_losses_do_not_cancel():
    rows = []
    for i in range(4):
        rows.append(
            dict(
                original=dict(detected=i % 2 == 0),
                augmented=dict(detected=i % 2 == 1),
                voice=0,
                category="negated" if i < 2 else "confusable",
                item="forty",
                profile="room",
            )
        )
    d = s.changes(rows)
    assert d["total"] == dict(
        n=4, direct=2, not_addressed=2, new_hit=1, lost_hit=1, new_false=1, lost_false=1
    )
    assert d["by_category"]["negated"]["new_false"] == 0
    assert d["by_category"]["confusable"]["lost_hit"] == 0


def test_cli_stops_on_occupied_target_and_requires_held_pin(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(run.fit.base, "runtime", lambda: None)
    dest = root / run.OUTPUTS[0]
    dest.write_bytes(b"existing")
    for pin, why in (("wrong", "wn4_pin"), ("8" * 64, "wn4_occupied")):
        assert run.main([str(root), "--replica", "1", "--held", pin]) == 2
        msg = capsys.readouterr()
        assert msg.err.strip() == why and not msg.out
        assert dest.read_bytes() == b"existing"
