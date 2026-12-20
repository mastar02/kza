"""Check the acoustic joins and paired outcomes with synthetic receipts."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_delivery_causal_table import _ready
from test_transfer_router import _row
import test_whisper_guard_votes as synth
import whisper_guard_table as t

data = synth.data
K = "a" * 64
CASE = dict(
    request=True,
    cohort="reference",
    room="escritorio",
    control=None,
    goal="f02",
    expected="off",
    id="fixture",
    onset=1280 * 5,
    end=1280 * 40,
    text="Nexa apagá la luz",
)
PART = dict(start=4 * 1280, end=41 * 1280, closed=True, key=K)
OFF = _row(t.router.key("Nexa apagá la luz"))


@pytest.fixture
def evidence(data, monkeypatch):
    monkeypatch.setitem(t.SIZE, "ba1", 1)
    obs, _ = data
    passes = {o: {n: [obs[n]] for n in synth.NAMES[:3]} for o in t.words.ORDERS}
    readers = {}
    for name in synth.NAMES[3:]:
        forward = dict(
            status="ok", text=obs[name][0], tokens=7 if name == "q17" else None
        )
        readers[name] = ({K: forward}, {K: forward.copy()})
    ballot, event, tail = _ready()
    raw = (
        [CASE],
        {"fixture": ballot},
        dict(pause=[[PART.copy()]]),
        dict(pause=[event]),
        dict(pause=[tail]),
        readers,
    )
    return "ba1", [CASE], [dict(pause=PART)], {K: 0}, passes, raw


def test_single_grid_preserves_the_two_schedules(evidence, data):
    *_, passes, raw = evidence
    obs, outcomes = data
    raw[2]["pause"][0].append({"key": "unread-future"})
    passes["reverse"]["wla2"][0] = ("Nexa no", False)
    raw[-1]["q17"][0][K].update(status="empty", text="")
    raw[-1]["nano"][1][K].update(status="empty", text="")
    (w,) = t._bind(*evidence)
    assert w.complete and tuple(w.gates) == t.SCHEDULE
    assert all(x == (True, True) for x in w.gates.values())
    a, b = w.observations
    assert a == dict(obs, q17=("", True))
    assert b == dict(obs, nano=("", True), wla2=("Nexa no", False))
    texts = t.texts(dict(ba1=[w]))
    assert t.router.key("") in texts and t.router.key("Nexa no") not in texts
    assert set(texts.values()) == {"", *(r[0] for r in obs.values())}
    with pytest.raises(Invalid):
        t._votes(w, outcomes)


@pytest.mark.parametrize(
    "field,value",
    [("start", 0), ("end", 0), ("key", "b" * 64), ("closed", False), ("closed", 1)],
)
def test_same_content_is_not_an_identical_interval(evidence, field, value):
    evidence[-1][2]["pause"][0][0][field] = value
    with pytest.raises(Invalid, match="wla7t_window"):
        t._bind(*evidence)


def test_misaligned_slot_or_transcript_invalid(evidence):
    raw = evidence[-1]
    raw[1]["other"] = raw[1].pop("fixture")
    with pytest.raises(Invalid, match="wla7t_ba"):
        t._bind(*evidence)
    raw[1]["fixture"] = raw[1].pop("other")
    raw[-1]["q17"][1][K].update(status="truncated", tokens=63)
    with pytest.raises(Invalid):
        t._bind(*evidence)


def test_vd54_holes_retained_and_never_given_a_room():
    case = dict(request=True)
    row = dict(case, profile="near", onset=None, end=None)
    t._one("vd54", 90, case, row, None, "90")
    for bad in (
        dict(row, room="escritorio"),
        dict(row, profile="far"),
        dict(row, onset=1),
    ):
        with pytest.raises(Invalid, match="wla7t_vd"):
            t._one("vd54", 90, case, bad, None, "90")
    with pytest.raises(Invalid, match="wla7t_hole"):
        t._one("vd54", 90, case, row, PART, "90")
    with pytest.raises(Invalid, match="wla7t_vd"):
        t._one("vd54", 92, case, row, None, "92")


@pytest.mark.parametrize("bank", t.SIZE)
def test_credit_needs_coverage_and_both_orders_risk_needs_one(bank):
    for pair, complete in (
        ((OFF, None), True),
        ((None, OFF), True),
        ((OFF, OFF), False),
        ((OFF, dict(OFF, intent="light_on")), True),
    ):
        bits = t._bits(bank, CASE, complete, pair)
        assert bits["uncredited"] and bits["proposal"] and bits["veto"]
        assert bits["partial"] is (not complete)
        assert not bits["qualified"] and not bits["values"]
    bits = t._bits(bank, CASE, True, (OFF, OFF))
    assert bits["values"] and not bits["uncredited"]
    assert bits["qualified"] is (bank == "ba1")
    other = dict(OFF, room="other")
    bits = t._bits(bank, CASE, True, (other, other))
    assert bits["values"] and not bits["qualified"]
    assert bits["uncredited"] is (bank == "ba1")


def test_closed_vote_is_not_a_vote_for_a_missing_pass(evidence):
    raw = evidence[-1]
    raw[1]["fixture"]["l6k2"] = (True, False)
    (w,) = t._bind(*evidence)
    assert w.gates["stable/original"] == (True, False)
    assert w.gates["ipa/original"] == (True, True)
    assert t._mask((None, OFF), w.gates["stable/original"]) == (None, None)
    assert t._mask((OFF, None), w.gates["stable/original"]) == (OFF, None)


def test_no_exposure_in_absence_or_future_repair(data):
    gates = t._schedule(None, None, None, False)
    missing = t.Window(False, gates, ())
    assert not t.texts(dict(ba1=[missing]))
    assert t._votes(missing, data[1]) == dict.fromkeys(synth.ARMS, (None, None))
    assert not any(any(pair) for pair in gates.values())


def test_report_paired_positions_denominators_and_no_text(evidence, data, capsys):
    _, outcomes = data
    (w,) = t._bind(*evidence)
    partial = w._replace(complete=False)
    missing = t.Window(False, t._schedule(None, None, None, False), ())
    opened = w._replace(gates=w.gates | {"stable/original": (False, True)})
    second = deepcopy(w.observations[1])
    second["q17"] = ("incomplete", False)
    veto = w._replace(observations=(w.observations[0], second))
    rows = [
        CASE,
        CASE,
        CASE,
        dict(CASE, request=False, text="Nexia no apagues cancela"),
        CASE,
    ]
    sets = dict(request={0, 1, 2, 4}, control={3})
    cases, groups, bound = (
        {b: x for b in t.SIZE}
        for x in (rows, sets, [w, opened, missing, partial, veto])
    )
    before = sha(encode(bound))
    r = t.report(cases, groups, bound, outcomes)
    assert sha(encode(bound)) == before and not r["physical_actions_measured"]
    assert b"Nexa" not in encode(r) and b"apagues" not in encode(r)
    assert r["paired"] == ["gained", "lost"]
    for b, groups in r["banks"].items():
        assert groups["request"]["n"] == 4 and groups["request"]["closed_complete"] == 3
        check = "stable/original"
        req = groups["request"]["policies"][check]
        assert req["eligible"] == 2 and req["eligible_either"] == 3
        bare = req["arms"]["wla1"]
        assert bare["values"] == 2 and bare["vs_available"]["values"] == [0, 1]
        assert bare["proposal"] == 3 and bare["uncredited"] == 1
        first = groups["request"]["wla1_raw"]["forward"]
        assert first["named_values"] == first["proposal"] == 3
        assert groups["control"]["wla1_raw"]["reverse"]["rival_to_nexa"] == 1
        assert bare["qualified"] == (None if b == "vd54" else 2)
        guarded = req["arms"]["guard_one"]
        assert guarded["vs_wla1"]["values"] == [0, 1] and guarded["disagree"] == 2
        assert guarded["uncredited"] == 2
        for k in ("negated", "rival", "unaddressed", "control", "cancel"):
            assert groups[k]["n"] == 1
            cell = groups[k]["policies"][check]["arms"]["guard_one"]
            assert cell["partial"] == cell["proposal"] == 1 and not cell["values"]
    assert capsys.readouterr() == ("", "")
    for invalid in ({}, dict(outcomes, extra={})):
        with pytest.raises(Invalid):
            t.report(cases, dict.fromkeys(t.SIZE, sets), bound, invalid)
