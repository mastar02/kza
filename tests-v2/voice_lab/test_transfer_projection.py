"""FT58-P. Fabricated receipts and a synthetic matrix. No binary or real ASR."""

from copy import deepcopy

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode
import journey_inputs
from test_boundary_trace import _manifest
from test_transfer_router import _row
from test_transfer_score import FAKE
import transfer_projection as p
from transfer_timing import Frame, F

P = "a" * 64
Q = "b" * 64
T = "Nexa, apagá la luz"
Y = "Nexa, apagame la luz"
U = "apagá la luz"


def result(text, **kwargs):
    return _row(p.router.key(text)) | kwargs


def sample(text=T):
    return dict(text=text, status="ok" if text else "empty", tokens=None)


@pytest.fixture
def matrix(monkeypatch):
    cases, info = fj._matrix([c for s in fj.SPLITS for c in _manifest(s)])
    assert info["matrix_sha256"] == FAKE
    monkeypatch.setattr(journey_inputs, "MATRIX", FAKE)
    zero = Frame(0.0, 0.0, 0.0, 0.0)
    grid = {"pause": [], "short": []}
    waves = {}
    for i, case in enumerate(cases.values()):
        seq = [zero] * (case["samples"] // F)
        seq[30] = Frame(0.5, 0.0, 0.0, 0.0)
        seq[31] = Frame(0.5, float(i % 2), 0.0, float(1 - i % 2))
        waves[case["id"]] = tuple(seq)
        for name, (lead, quiet, keep) in p.timing.PRESETS.items():
            grid[name].append(
                [
                    dict(
                        start=(30 - lead) * F,
                        end=(32 + keep) * F,
                        closed=True,
                        key=P if name == "short" else Q,
                    )
                ]
            )
    a = {P: sample(), Q: sample()}
    b = {P: sample(Y), Q: sample(U)}
    c = {P: sample(Y), Q: sample()}
    outcomes = {p.router.key(t): result(t, named=t != U) for t in [T, Y, U]}
    return cases, grid, waves, dict(turbo=(a, a), rnnte=(b, c)), outcomes


def test_exact_pairing_keeps_distinct_reads_directions_and_control_exposures(matrix):
    r = p.report(*matrix)
    assert b"apag" not in encode(r)
    assert r["readers"]["rnnte"]["divergent"] == 1
    pair = r["arms"]["rnnte+turbo"]
    assert pair["aggregate_changed"] and not r["arms"]["turbo"]["aggregate_changed"]
    start = pair["forward"]["short"]
    assert start["off_literal"]["n"] == start["off_literal"]["exposed_goal"] == 6
    assert start["off_literal"]["byte_goal"] == 0
    assert start["off_literal"]["veto_still_required"] == 6
    assert start["prefix"]["light_change_uncredited_or_control"] == 68
    assert start["prefix"]["n"] == 68
    assert start["control/withdrawal"]["n"] == 32
    assert start["off_literal"]["exposed_qualified"] == 6
    assert start["off_literal"]["credited_room"] == 0
    assert start["control"]["light_change"] == 982
    assert start["control/withdrawal"]["light_change_lost_marker"] == 32
    assert start["control/deferred"]["light_change_lost_marker"] == 0
    assert (
        start["regular/control"]["light_change"]
        + start["probe_extra/control"]["light_change"]
        == 982
    )
    assert start["neither/control"]["light_change"] == 0
    stop = pair["forward"]["pause"]
    assert stop["request"]["typed_goal"] == start["request"]["typed_goal"] > 6
    assert stop["request"]["exposed_goal"] == 0
    assert stop["control"]["light_change"] == 0
    assert stop["control"]["proposed"] == 982
    assert pair["reverse"]["pause"]["off_literal"]["byte_goal"] == 6
    assert pair["forward"]["paired"]["off_literal"]["all"]["short_only"] == dict(
        n=6, scripts=1, voices=3, voice_script=3
    )
    assert pair["reverse"]["paired"]["off_literal"]["all"]["both"]["n"] == 6


def test_bad_maps_cannot_supply_a_good_first_segment():
    rows = [dict(text=T)]
    views = {"short": [[dict(key=P), dict(key=Q)]]}
    x = {P: sample(), Q: sample()}
    expected = {p.router.key(T): result(T)}

    def call(reads, labels):
        return p._views(rows, views, dict(turbo=(reads, reads)), labels)

    assert call(x, expected)["short"]["turbo"][0][0].row == result(T)
    for y in ({Q: x[Q]}, dict(x, other=sample()), {}):
        with pytest.raises(Invalid):
            call(y, expected)
    for z in ({}, {p.router.key(T): result(Y)}, dict(expected, extra=result(Y))):
        with pytest.raises(Invalid):
            call(x, z)
    for status in ("empty", "truncated"):
        f = deepcopy(x)
        f[P].update(text="" if status == "empty" else T, status=status)
        if status == "truncated":
            f[P]["tokens"] = 64
            f[Q]["tokens"] = 3
        engine = "q17" if status == "truncated" else "turbo"
        by_text = dict(expected)
        if status == "empty":
            by_text[p.router.key("")] = result(
                "",
                named=False,
                accepted=False,
                intent="blocked",
                object=None,
                room=None,
                proposal=False,
                abstain=True,
                route="rejected",
                path="PATH_TYPE_REJECTED",
                requires_veto=False,
            )
        assert p._views(rows, views, {engine: (f, f)}, by_text)["short"][engine][0] == [
            status
        ]


def test_equal_wrong_objects_differing_slots_and_unclosed_intervals():
    c = dict(
        goal="f02",
        expected="off",
        room="escritorio",
        request=True,
        cohort="reference",
        control=None,
    )
    e = p.timing.Evidence(1, 3, 7, 3, None, None, 10)

    def read(row):
        return p.Read(row, frozenset())

    def score(*rs, frame=e):
        return p._observe(c, frame, [read(r) for r in rs])

    a = result(T)
    b = result(Y, room="living")
    assert score(a, a)["byte_goal"]
    assert score(b, b)["byte_uncredited_or_control"]
    room = result(T, targeted=True, explicit_room=True)
    fixture = result(T, targeted=True)
    assert score(room, room)["credited_room"]
    assert not score(room, room)["exposed_goal"]
    assert score(room, room)["byte_qualified"]
    assert not score(room, room)["byte_uncredited_or_control"]
    assert score(fixture, fixture)["byte_uncredited_or_control"]
    assert not score(room, fixture)["exposed_qualified"]
    for alt in [
        b,
        result(Y, other_slots=True),
        result(Y, percent=41),
        result(Y, room_only=True),
        result(Y, targeted=True),
    ]:
        assert not score(a, alt)["same_specific"]
        assert not score(a, alt)["exposed"]
    assert not score(a, a, frame=e._replace(closed_at=None))["exposed_goal"]
    assert score(a, a, frame=e._replace(closed_at=None))["proposal_uncertain"]
    assert not score(result(T, intent="other"))["same_specific"]
    assert p._observe(c, None, [None, None]) == {"missing_crop": True}
    with pytest.raises(Invalid):
        score(a, frame=None)
    with pytest.raises(Invalid):
        p._observe(c, e, [None, read(a)])
    with pytest.raises(Invalid):
        p._observe(c, e, [])


def test_missing_empty_truncated_and_partial_never_confer_consensus():
    c = dict(
        goal="f02",
        expected="off",
        room="escritorio",
        request=True,
        cohort="reference",
        control=None,
    )
    e = p.timing.Evidence(1, 3, 7, 3, None, None, 10)
    a = p.Read(result(T), frozenset())
    records = [
        p._observe(c, None, [None, None]),
        p._observe(c, e, ["empty", "truncated"]),
        p._observe(c, e, ["empty", a]),
        p._observe(c, e, [a, "truncated"]),
        p._observe(c, e, [a, a]),
    ]
    group = {"all": set(range(len(records)))}
    s = p._summarize(records, group)["all"]
    assert s["n"] == s["missing_crop"] + s["failed"] + s["delivered"] == 5
    assert s["failed"] == s["any_proposed"] == s["any_named_proposal"] == 3
    assert s["empty"] == s["truncated"] == s["partial_read"] == 2
    assert s["light_change"] == s["exposed_qualified"] == s["proposed"] == 1
    for bad in (
        {"missing_crop": True, "delivered": True},
        {"unknown": False, "failed": True},
        {},
    ):
        with pytest.raises(Invalid):
            p._summarize([bad], {"all": {0}})
