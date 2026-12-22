"""WT277-S. Synthetic observations on identical crops, both directions."""

import pytest

from experiment import Invalid
from hybrid_run import encode
import native_switch_score as lab
import test_cross_reader_score as samples
import test_ct2_rescue as rescue
from transfer_router import key

training, observations, cases = rescue.training, rescue.observations, rescue.cases


def _peers(data, text=rescue.OFF):
    keys = [r["native"]["key"] for r in data[3] if r["native"]]

    def column(name):
        return {
            k: dict(samples._item(text), tokens=7 if name == "q17" else None)
            for k in keys
        }

    readings = {n: (column(n), column(n)) for n in lab.READERS}
    return (*data, readings, {key(text): samples._receipt(text)})


@pytest.fixture
def grid(training, observations):
    slots, _, _ = samples._grid()
    # The native minimum is 14 frames. Put the nominal onset one frame
    # before our artificial 14-frame cut on this control.
    slots[samples.NO][2]["onset"] = samples.F

    def predict(i, v, order, arm):
        if arm == "base" and i == samples.NEAR:
            return rescue.ANON
        if i == samples.OTHER_FAR and order == "reverse":
            return rescue.ON
        if i == samples.OTHER and arm != "wla1":
            return ""
        return rescue.OFF

    spans = {
        samples.NEAR: dict(native=(0, 16 * samples.F, None)),
        # Reuse one identical crop for two distinct positions.
        samples.FAR: dict(native=(0, 16 * samples.F, None)),
        samples.OTHER: dict(native=(0, 16 * samples.F, None)),
        samples.OTHER_FAR: dict(native=(0, 16 * samples.F, None)),
        samples.NO: dict(native=(2 * samples.F, 16 * samples.F, None)),
    }
    return _peers(rescue._inputs("vd54", slots, spans, training, observations, predict))


def test_group_risks_and_gains_are_per_slot_in_both_directions(grid, capsys):
    original = encode(grid[3:])
    panel = lab.report(*grid)
    assert encode(grid[3:]) == original
    assert encode(panel) == encode(lab.report(*grid))
    assert not any(capsys.readouterr())
    assert panel["synthetic_only"] and not panel["room_scored"]
    assert (
        not panel["physical_actions_measured"]
        and not panel["production_authorized_by_report"]
    )
    assert panel["slots"] == 240 and panel["distinct_native"] == 4
    assert panel["reviews"].keys() == set(lab.READERS)
    rec = panel["reviews"]["ctces"]
    by = rec["subsets"]
    assert by["all"]["failed"] == len(samples.lab.observer.lexical._HOLES["vd54"])
    assert by["all"]["native"] == 5 and by["all"]["partial"] == 1
    assert by["all"]["n"] == by["request"]["n"] + by["control"]["n"] == 240
    assert by["evaluation/off_literal"]["native"] == 2
    assert by["clean/off_literal"]["n"] == 0
    assert sum(c["n"] for k, c in by.items() if k.startswith("control/")) == 120
    a = rec["arms"]
    bridge = a["bridge"]["groups"]
    assert bridge["evaluation/f02"]["gained"] == bridge["off_literal"]["stable"] == 2
    assert bridge["f02"]["omitted"] == 2
    assert bridge["all"]["veto_required"] == 4
    assert bridge["control"]["risk"] == bridge["control"]["control"] == 2
    assert bridge["control"]["partial"] == 1
    assert bridge["control"]["drift"] == 1
    assert a["bridge"]["veto"] == ["risk", "order"]
    assert a["joint"]["groups"]["f02"]["stable"] == 0
    assert a["adapted"]["groups"]["f02"]["stable"] == 2
    assert a["base"]["groups"]["control/other_name"]["drift"] == 1
    assert a["base"]["groups"]["control"]["risk"] == 2
    assert "no_held_off_gain" in a["joint"]["veto"]
    for text in (rescue.ON, rescue.OFF, rescue.ANON, *grid[2], *grid[5]):
        assert text.encode() not in encode(panel)


def test_ba1_preserves_original_reference_and_guard(
    cases, observations, training, monkeypatch
):
    data = rescue._ba1(cases, observations, training, monkeypatch)
    result = lab.report(*_peers(data))
    assert result["room_scored"] and result["slots"] == 1204
    rec = result["reviews"]["rnnte"]
    by = rec["subsets"]
    assert by["control"]["n"] == 982
    assert by["guard/control"]["n"] == 576
    assert by["tune/request"]["n"] + by["holdout/request"]["n"] == 222
    assert by["off_literal"]["native"] == 1 and by["off_literal"]["n"] == 6
    for arm in rec["arms"].values():
        assert arm["groups"]["off_literal"]["stable"] == 1
        assert arm["veto"] == ["no_held_off_gain"]


def test_missing_or_truncated_cannot_corroborate(grid):
    for pair in grid[-2].values():
        for col in pair:
            for k in col:
                col[k] = None
    grid[-1].clear()
    outcome = lab.report(*grid)["reviews"]
    for name, rec in outcome.items():
        assert rec["subsets"]["all"]["peer_missing"] == 5
        assert rec["arms"]["adapted"]["groups"]["f02"]["stable"] == 2
        assert rec["arms"]["bridge"]["groups"]["all"]["veto_required"] == 0
    left, right = grid[-2]["q17"]
    for col in [left, right]:
        for k in col:
            col[k] = dict(status="truncated", text=rescue.OFF, tokens=64)
    review = lab.report(*grid)["reviews"]["q17"]
    assert review["subsets"]["all"]["peer_truncated"] == 5
    assert review["subsets"]["all"]["peer_empty"] == 0
    assert review["arms"]["peer"]["groups"]["switch"]["stable"] == 0
    for k in right:
        right[k] = dict(status="empty", text="", tokens=1)
    grid[-1][key("")] = samples._receipt("")
    mixed = lab.report(*grid)["reviews"]["q17"]["subsets"]["all"]
    assert mixed["peer_mixed"] == mixed["peer_unusable"] == 5
    assert mixed["peer_truncated"] == mixed["peer_empty"] == 5


@pytest.mark.parametrize(
    "fault",
    [
        "reader",
        "pair",
        "single_missing",
        "receipt",
        "shared",
        "token",
        "suite",
        "overlap",
        "orders",
        "status",
        "reversal",
    ],
)
def test_fail_closed_on_malformed_inputs(grid, fault):
    suite, slots, pcm, layout, tapes, primary, overlap, peers, other = grid
    a, b = peers["ctces"]
    k = next(iter(a))
    if fault == "reader":
        peers.pop("ctces")
    if fault == "pair":
        b.pop(k)
    if fault == "single_missing":
        a[k] = None
    if fault == "receipt":
        other.clear()
    if fault == "shared":
        other[key(rescue.OFF)]["named"] = False
    if fault == "token":
        a[k]["tokens"] = 11
    if fault == "suite":
        suite = "vd86"
    if fault == "overlap":
        overlap["scheduled"] = 0
    if fault == "orders":
        tapes = dict(reversed(tapes.items()))
    if fault == "status":
        a[k]["status"] = "empty"
    if fault == "reversal":
        peers["ctces"] = (a,)
    with pytest.raises(Invalid):
        lab.report(suite, slots, pcm, layout, tapes, primary, overlap, peers, other)


def test_wrong_sign_in_either_order_and_wrong_destination_remain_visible():
    case = dict(
        goal="f02",
        expected="off",
        request=True,
        room="escritorio",
        cohort="variant",
        control=None,
    )
    slots = [
        (case, None, None),
        (dict(case, room="living"), None, None),
        (dict(case, goal="f06"), None, None),
    ]
    choices = tuple(
        {i: {"base": v} for i, v in enumerate(tokens)}
        for tokens in [
            ("light_off", "light_off", "light_off"),
            ("light_on", "light_off", None),
        ]
    )
    flags = lab._events(
        slots, {i: i for i in range(3)}, {0, 1, 2}, choices, "base", True
    )
    assert (
        flags["risk"] == {0, 1, 2}
        and flags["wrong_sign"] == {0}
        and flags["wrong_target"] == {1}
    )
    assert flags["drift"] == {0, 2} and flags["other_request"] == {2}
    assert not flags["stable"]
    assert lab._arm_report(flags, {0}, {"all": {0, 1, 2}}, {0})["veto"] == [
        "risk",
        "order",
        "lost",
        "no_held_off_gain",
    ]


def test_scoring_rejects_forged_observations(grid, monkeypatch):
    def forged(*args):
        return dict.fromkeys(lab.ARMS, "light_on")

    monkeypatch.setattr(lab, "decisions", forged)
    with pytest.raises(Invalid):
        lab.report(*grid)


@pytest.mark.parametrize("form", ["empty", "opposite", "both", "extra"])
def test_verify_the_full_omission_instead_of_trusting_a_bridge(form, monkeypatch):
    name = rescue.OFF
    first, base = {
        "empty": ("", None),
        "opposite": (rescue.ON, "light_on"),
        "both": (name, "light_off"),
        "extra": ("Por favor apagá la luz", None),
    }[form]
    forged = dict.fromkeys(lab.ARMS, "light_off") | dict(base=base, joint=None)
    monkeypatch.setattr(lab, "decisions", lambda *_: forged)
    r = samples._receipt(first)
    if form == "extra":
        r["named"] = False
    receipts = {key(first): r, key(name): samples._receipt(name)}
    col = {"base": {"a": (first, True)}, "wla2": {"a": (name, True)}}
    with pytest.raises(Invalid):
        lab._decide(col, {"a": samples._item(name)}, receipts, {"a"})


def test_no_serialization_error_chain(monkeypatch):
    def invalid(*args):
        raise KeyError("synthetic-canary")

    monkeypatch.setattr(lab, "_report", invalid)
    with pytest.raises(Invalid, match="^wt277_input$") as err:
        lab.report(None)
    assert err.value.__cause__ is err.value.__context__ is None


def test_report_drops_validator_and_callers_context(monkeypatch):
    def invalid(*args):
        raise Invalid("synthetic-canary")

    monkeypatch.setattr(lab, "_report", invalid)
    try:
        raise ValueError("other-canary")
    except ValueError:
        with pytest.raises(Invalid, match="^wt277_input$") as err:
            lab.report(None)
    assert err.value.__cause__ is err.value.__context__ is None
    assert err.value.__traceback__.tb_next.tb_next is None
