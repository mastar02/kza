"""FT58-D. Fabricated receipts only, including multiple waves sharing one PCM."""

from copy import deepcopy

import pytest

import causal_voice
from experiment import Invalid
from hybrid_run import encode
from test_transfer_projection import P, Q, T, U, Y, result, sample
import test_transfer_projection as fixtures
import transfer_disputes as d
import transfer_projection as projection
from transfer_timing import F, Frame

matrix = fixtures.matrix


def test_reconcile_each_reader_pair_order_and_view_without_pooling(matrix):
    data = d.report(*matrix)
    original = projection.report(*matrix)
    assert data["synthetic_only"] and not data["production_authorized_by_report"]
    assert not data["physical_actions_measured"] and not data["independent_validation"]
    assert {k: g["n"] for k, g in data["population"].items()} == {
        "light_request": 146,
        "non_change_request": 76,
        "control": 982,
    }
    assert sum(x["n"] for x in data["control_population"].values()) == 982
    assert set(data["arms"]) == {"rnnte", "turbo", "rnnte+turbo"}
    for name, arm in data["arms"].items():
        for order, run in arm.items():
            for view in ("short", "pause"):
                a = run[view]["screened"]
                b = original["arms"][name][order][view]
                assert a["qualified_uncredited"] == sum(
                    b[g]["light_change_uncredited_or_control"]
                    for g in ("request", "control")
                )
                assert (
                    b["request"]["credited_room"]
                    == a["by_reason"]["qualified_room"]["n"]
                )
                assert (
                    sum(v["n"] for v in a["by_reason"].values())
                    == a["strict_uncredited"]
                )
                assert sum(a["by_population"].values()) == a["qualified_uncredited"]
                for scope, delta in run["paired"].items():
                    total = run[view][scope]
                    expected = delta[f"{view}_only"]["n"] + delta["both"]["n"]
                    assert total["qualified_uncredited"] == expected
                    assert (
                        total["strict_uncredited"]
                        == expected + total["by_reason"]["qualified_room"]["n"]
                    )
    pair = data["arms"]["rnnte+turbo"]
    short = pair["forward"]["short"]["screened"]
    assert short["by_population"] == dict(
        light_request=118, non_change_request=76, control=982
    )
    reasons = short["by_reason"]
    assert reasons["control/withdrawal"] == dict(
        n=32, scripts=3, voices=5, voice_script=8, lost_marker=32
    )
    assert reasons["control/prohibition"]["lost_marker"] == 88
    assert reasons["control/other_request"]["n"] == 124
    assert reasons["non_change_request"]["n"] == 76
    assert pair["forward"]["paired"]["screened"]["short_only"]["other_stage"] == {
        "missing_name": 1176
    }
    assert pair["forward"]["paired"]["all"]["both"]["n"] == 1176
    assert pair["reverse"]["paired"]["screened"]["both"]["n"] == 1176
    case = next(iter(matrix[0].values()))
    for hidden in (T, U, Y, P, Q, case["voice"], case["id"], case["text"]):
        assert hidden.encode() not in encode(data)


def test_priority_and_ambiguity_respect_raw_typed_evidence(matrix):
    cases = matrix[0]
    off = cases["tune-0-001-0"]
    forty = cases["holdout-0-006-0"]
    yellow = cases["tune-0-009-0"]
    for case, changes, why in [
        (off, {}, None),
        (off, dict(targeted=True, explicit_room=True), "qualified_room"),
        (
            off,
            dict(intent="room_on", room_only=True, targeted=True, room="living"),
            "opposite_direction",
        ),
        (
            off,
            dict(intent="room_off", room_only=True, targeted=True, room="hall"),
            "different_room",
        ),
        (
            off,
            dict(intent="room_off", room_only=True, targeted=True),
            "different_scope",
        ),
        (off, dict(targeted=True), "ambiguous_fixture"),
        (off, dict(room="other", targeted=True, explicit_room=True), "unqualified"),
        (off, dict(room=None, targeted=True), "unqualified"),
        (forty, dict(intent="brightness", percent=39), "different_setting"),
        (
            forty,
            dict(intent="brightness", percent=40, other_slots=True),
            "different_setting",
        ),
        (yellow, dict(intent="brightness", percent=40), "different_setting"),
        (yellow, dict(intent="light_on", color="yellow"), "unqualified"),
        (
            yellow,
            dict(intent="yellow", color="yellow", targeted=True),
            "ambiguous_fixture",
        ),
        (cases["tune-0-011-0"], dict(room="living"), "non_change_request"),
        (cases["guard-0-016-0"], dict(room="living"), "control/withdrawal"),
    ]:
        row = result(T, **changes)
        assert d.router._receipt(encode(row), row["key"]) == row
        assert d._reason(case, row) == why


def test_match_after_room_qualification_is_not_a_new_error(matrix):
    cases, views, frames, readings, outputs = matrix
    outputs[d.router.key(T)].update(targeted=True, explicit_room=True)
    stats = d.report(cases, views, frames, readings, outputs)["arms"]
    run = stats["turbo"]["forward"]
    a = run["short"]["screened"]
    assert a["strict_uncredited"] == 1204
    assert a["qualified_uncredited"] == 1176
    assert a["by_reason"]["qualified_room"]["n"] == 28
    assert run["paired"]["screened"]["both"]["n"] == 1176
    # The second engine proposes an unqualified light. Do not mix fields.
    pair = stats["rnnte+turbo"]["reverse"]
    assert pair["short"]["all"]["strict_uncredited"] == 0
    assert pair["paired"]["screened"]["pause_only"]["other_stage"] == {
        "disagreement": 1176
    }


def test_swaps_and_changed_persistent_incidents_do_not_cancel(matrix):
    cases, views, frames, _, _ = matrix
    additional = "Nexa, prendé la luz"
    reader = {P: sample(), Q: sample(), "c" * 64: sample(additional)}
    outcomes = {r["key"]: r for r in [result(T), result(additional, intent="light_on")]}
    ids = list(cases)
    for view, key in (
        ("short", "tune-0-001-0"),
        ("pause", "tune-0-001-1"),
        ("pause", "guard-0-015-0"),
    ):
        views[view][ids.index(key)][0]["key"] = "c" * 64
    run = d.report(cases, views, frames, dict(turbo=(reader, reader)), outcomes)[
        "arms"
    ]["turbo"]["forward"]
    old, new = (run[k]["screened"]["qualified_uncredited"] for k in ("short", "pause"))
    assert old == new == 1177
    paired = run["paired"]["screened"]
    for key in ("short_only", "pause_only"):
        assert paired[key]["n"] == 1
        assert paired[key]["by_reason"] == {"opposite_direction": 1}
        assert paired[key]["other_stage"] == {"strict_match": 1}
    assert paired["both"]["changed_proposal"] == 1
    assert paired["both"]["changed_reason"] == 0


def test_no_rescue_from_second_crop_and_no_unclosed_screen(matrix):
    cases, views, frames, _, _ = matrix
    idx = list(cases).index("guard-0-016-0")
    case = list(cases.values())[idx]
    zero, hot = Frame(0.0, 0.0, 0.0, 0.0), Frame(0.9, 0.0, 0.0, 0.0)
    # Short has two segments. Pause bridges the gap and hits the time limit.
    seq = tuple(
        hot if i in (30, 31) or 40 <= i < 104 else zero
        for i in range(case["samples"] // F)
    )
    frames[case["id"]] = seq
    extra, long_clip = "c" * 64, "d" * 64
    for preset, (lead, quiet, keep) in d.timing.PRESETS.items():
        spans = causal_voice.intervals(
            (f.vad for f in seq), lead=lead, quiet_frames=quiet, keep=keep
        )
        keys = [P, extra] if preset == "short" else [long_clip]
        views[preset][idx] = [
            dict(key=key, start=a, end=b, closed=c)
            for key, (a, b, c) in zip(keys, spans, strict=True)
        ]
    reader = {
        P: dict(text=T, status="truncated", tokens=64),
        Q: dict(sample(), tokens=4),
        extra: dict(sample(Y), tokens=4),
        long_clip: dict(sample(), tokens=5),
    }
    results = {d.router.key(s): result(s) for s in (T, Y)}
    data = d.report(cases, views, frames, dict(q17=(reader, reader)), results)
    one = data["arms"]["q17"]["forward"]
    assert one["short"]["all"]["strict_uncredited"] == 0
    assert one["pause"]["all"]["by_reason"]["control/withdrawal"]["n"] == 32
    assert one["pause"]["screened"]["by_reason"]["control/withdrawal"]["n"] == 31
    assert one["paired"]["screened"]["pause_only"]["other_stage"] == {"unusable": 1175}
    del reader[extra]
    with pytest.raises(Invalid):
        d.report(
            cases,
            views,
            frames,
            dict(q17=(reader, reader)),
            {d.router.key(T): result(T)},
        )


def test_negative_marker_requires_the_same_omission_in_both_reads(matrix):
    case = matrix[0]["guard-0-016-0"]
    evidence = d.timing.Evidence(0, 1, 2, None, None, None, 2)
    a = {P: (result(T), d._markers("Nexa no"))}
    b = {P: (result(Y), d._markers("Nexa cancelá"))}

    def check(cols):
        return d._observe(
            case, d._markers("Nexa no cancelá"), [dict(key=P)], evidence, cols
        )

    assert check([a]).lost and check([b]).lost
    assert not check([a, b]).lost
    assert check([a, a]).lost


def test_validate_whole_ledgers_and_canonical_grid_before_credit(matrix):
    cases, views, frames, readings, outcomes = matrix
    for bad in [
        {},
        {**outcomes, "0" * 64: result(T)},
        {d.router.key(T): result(T)},
        outcomes | {d.router.key(T): result(Y)},
        outcomes | {d.router.key(T): result(T, explicit_room=True)},
    ]:
        with pytest.raises(Invalid):
            d._bind(views, readings, bad)
    for bad in ({"other": readings["turbo"]}, dict(turbo=({}, {}))):
        with pytest.raises(Invalid):
            d._bind(views, bad, outcomes)
    with pytest.raises(Invalid):
        d.report(cases, views, dict(reversed(frames.items())), readings, outcomes)
    corrupt = deepcopy(views)
    corrupt["pause"][0][0]["end"] += F
    with pytest.raises(Invalid):
        d.report(cases, corrupt, frames, readings, outcomes)
