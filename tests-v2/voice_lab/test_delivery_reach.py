"""FT73-T. Synthetic BA1, generated masks and independent frozen ASR doubles."""

from itertools import combinations

import pytest

import delivery_reach as reach
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_fence as fixture

matrix = fixture.matrix
bank = fixture.bank
inputs = fixture.inputs


def _positions(data, goal):
    return [
        i
        for i, c in enumerate(data["cases"].values())
        if (c["cohort"] == "reference" and c["goal"] == goal) or c["control"] == goal
    ]


def _insert(data, i, hits):
    """Add a previously absent wave, keeping the FT57-B clock and PCM order."""
    k = list(data["cases"])[i]
    seq = fixture.synthetic.fixture(hits, data["cases"][k]["samples"] // fixture.F)
    parts, tails = fixture._cuts(seq)
    data["frames"][k] = seq
    for name, cuts in parts.items():
        assert not data["views"][name][i]
        for p in cuts:
            p["key"] = sha(encode([k, p["start"], p["end"]]))
        data["views"][name][i] = cuts
        data["tails"][name][i] = tails[name]


@pytest.fixture
def trial(inputs):
    data = inputs
    # First prohibition has a complete crop. A second one ends in EOF with
    # too little tail. Another has a second onset after the first closure.
    a, b, c = _positions(data, "prohibition")[:3]
    _insert(data, a, range(30, 57))
    _insert(data, b, (98, 99))
    _insert(data, c, (20, 21, 40, 41))
    _insert(data, _positions(data, "withdrawal")[0], (120, 121))
    views = data["views"]
    keys = dict.fromkeys(
        p["key"]
        for i in range(len(data["cases"]))
        for col in views.values()
        for p in col[i]
    )
    extra = fixture._columns(dict.fromkeys(keys, fixture.T))
    readings = {
        name: tuple(x | y for x, y in zip(extra[name], cols, strict=True))
        for name, cols in data["readings"].items()
    }
    clock = reach.timing.align(data["cases"], views, data["frames"])
    flags = {
        k: dict.fromkeys(
            reach.MASKS, len(parts) == 1 and parts[0]["closed"] and event.onset >= 6
        )
        for k, parts, event in zip(
            data["cases"], views["pause"], clock["pause"], strict=True
        )
    }
    return dict(
        cases=data["cases"].copy(),
        baseline=data["baseline"],
        flags=flags,
        views=views,
        clock=clock,
        tails=data["tails"],
        readings=readings,
        outcomes=data["outcomes"],
    )


def _key(data, pos):
    return data["views"]["pause"][pos][0]["key"]


def _readers(groups, group, mode="masked"):
    return groups[group]["masks"]["single"][mode]["readers"]


def test_denominators_full_population_six_plus_fifteen_and_closed_output(trial):
    result = reach.report(**trial)
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert not result["physical_actions_measured"]
    groups = result["groups"]
    assert {g: v["n"] for g, v in groups.items()} == dict(
        all=1204,
        request=222,
        control=982,
        missed=90,
        reference_missed=36,
        off_literal=6,
        off_missed=1,
        desk_off_literal=6,
        prefix=68,
        withdrawal=32,
        prohibition=88,
        holdout=280,
        holdout_request=120,
        holdout_control=160,
    )
    engines = sorted(reach.pro.NAMES)
    names = set(engines) | {"+".join(p) for p in combinations(engines, 2)}
    for group in groups.values():
        assert group["closed"] + group["open"] + group["absent"] == group["n"]
        assert group["closed"] == sum(group["tails"].values())
        for mask in group["masks"].values():
            for cell in mask.values():
                assert (
                    cell["n"]
                    == cell["complete"] + cell["partial"]
                    == sum(cell["tails"].values())
                )
                assert cell["readers"].keys() == names
    assert groups["desk_off_literal"]["absent"] == 6
    assert groups["withdrawal"]["open"] == 1
    raw = encode(result)
    assert len(raw) < 6 << 20
    assert not any(k.encode() in raw for k in trial["cases"])
    assert (
        fixture.T.encode() not in raw
        and _key(trial, _positions(trial, "f02")[0]).encode() not in raw
    )


def test_nested_masks_never_credit_partial_or_select_better_short_or_second(trial):
    positions = _positions(trial, "f02")
    for j, count in ((0, 1), (1, 2), (3, 3)):
        flag = trial["flags"][list(trial["cases"])[positions[j]]]
        flag.update(dict.fromkeys(reach.MASKS[count:], False))
    groups = reach.report(**trial)["groups"]
    off = groups["off_literal"]
    # One absent, one with two intervals. Of the four singletons the
    # complete first lacks the name on pause, despite a named short read.
    assert off["closed"] == 5 and off["absent"] == 1
    assert [off["masks"][m]["masked"]["n"] for m in reach.MASKS] == [4, 3, 2, 1]
    cell = _readers(groups, "off_literal")["nano+turbo"]
    assert cell["exposed_goal"]["complete"]["both"] == 1
    assert cell["exposed_qualified"]["partial"]["both"] == 1
    assert cell["credited_goal"] == cell["credited_qualified"] == 1
    assert cell["risks"] == dict(
        veto_still_required=3,
        light_change=3,
        light_change_uncredited_or_control=1,
        light_change_lost_marker=0,
        partial_light_change=2,
        light_change_without_credit=2,
    )
    assert _readers(groups, "off_missed")["nano"]["credited_goal"] == 1


def test_negation_missing_retained_as_risk_unknown_never_borrows_other_tail(trial):
    groups = reach.report(**trial)["groups"]
    # The third control has a continuation and two intervals. Keep it in
    # the denominator but neither interval is eligible for a single mask.
    assert groups["prohibition"]["tails"] == dict(quiet=1, unknown=1, continued=1)
    for filt, n in (("masked", 2), ("quiet", 1)):
        cell = _readers(groups, "prohibition", filt)["nano+turbo"]
        assert cell["risks"]["light_change_uncredited_or_control"] == n
        assert cell["risks"]["light_change_lost_marker"] == n
        assert not cell["credited_qualified"]


def test_no_cross_order_or_cross_reader_rescue_and_no_cancelled_risks(trial):
    k = _key(trial, _positions(trial, "f02")[-1])
    r = trial["readings"]
    r["nano"][1][k] = dict(text=fixture.ON, status="ok", tokens=None)
    r["turbo"][0][k] = dict(text=fixture.ON, status="ok", tokens=None)
    r["q17"][0][k] = dict(text=fixture.T, status="truncated", tokens=64)
    r["cohere"][1][k] = dict(text=fixture.U, status="ok", tokens=None)
    readers = _readers(reach.report(**trial)["groups"], "off_missed")
    assert readers["rnnte"]["credited_goal"] == 1
    assert readers["nano"]["exposed_goal"]["complete"] == dict(
        forward=1, reverse=0, both=0, either=1, disagree=1
    )
    assert readers["turbo"]["exposed_goal"]["complete"]["reverse"] == 1
    assert readers["nano"]["risks"]["light_change_uncredited_or_control"] == 1
    assert readers["nano"]["typed_disagreement"] == 1
    assert readers["nano+turbo"]["exposed"]["complete"]["either"] == 0
    assert readers["cohere+q17"]["exposed"]["complete"]["either"] == 0
    for name in ("nano", "turbo", "cohere", "q17", "nano+turbo", "q17+rnnte"):
        assert readers[name]["credited_qualified"] == 0


def test_equal_totals_on_different_waves_cannot_offset_disagreement(trial):
    # Two complete F02 spans. Swap accepted named and unnamed versions
    # on the second pass, keeping identical totals but disjoint positives.
    pos = _positions(trial, "f02")
    cols = trial["readings"]["turbo"]
    a, b = (_key(trial, i) for i in (pos[0], pos[-1]))
    cols[1][a], cols[1][b] = cols[1][b], cols[1][a]
    cell = _readers(reach.report(**trial)["groups"], "off_literal")["turbo"]
    assert cell["exposed_goal"]["complete"] == dict(
        forward=1, reverse=1, both=0, either=2, disagree=2
    )
    assert cell["credited_goal"] == cell["credited_qualified"] == 0
    assert cell["risks"]["light_change"] == 4


def test_equal_qualified_indicators_do_not_hide_different_slots(trial):
    k = _key(trial, _positions(trial, "f02")[-1])
    text = "Nexa, apagá la luz del escritorio"
    trial["outcomes"][reach.pro.router.key(text)] = fixture.result(
        text, targeted=True, explicit_room=True
    )
    for engine in ("nano", "ctces"):
        trial["readings"][engine][1][k] = dict(text=text, status="ok", tokens=None)
    # A different wording with the same typed projection is still a match.
    trial["readings"]["rnnte"][1][k] = dict(text=fixture.Y, status="ok", tokens=None)
    readers = _readers(reach.report(**trial)["groups"], "off_missed")
    assert readers["rnnte+turbo"]["credited_goal"] == 1
    x = readers["ctces+nano"]
    assert x["exposed_qualified"]["complete"]["both"] == 1
    assert x["typed_disagreement"] == 1 and x["credited_qualified"] == 0
    assert readers["nano+turbo"]["exposed"]["complete"]["reverse"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "cases",
        "baseline",
        "flags",
        "column",
        "seal",
        "missing_engine",
        "receipt",
        "missing_key",
        "mask_shape",
        "numeric",
        "non_nested",
        "phantom",
        "clock",
        "swapped_pause",
        "tail",
        "tail_type",
        "quiet_short",
        "unclosed",
        "altered_cut",
    ],
)
def test_contract_rejects_misaligned_or_invented_evidence(trial, bad):
    i = _positions(trial, "f02")[0]
    k = list(trial["cases"])[i]
    flags = trial["flags"]
    col = trial["readings"]["nano"][1]
    tails = trial["tails"]["pause"]
    if bad in ("cases", "baseline", "flags", "column"):
        table = col if bad == "column" else trial[bad]
        first = next(iter(table))
        table[first] = table.pop(first)
    elif bad == "seal":
        trial["baseline"][k] = {}
    elif bad == "missing_engine":
        del trial["readings"]["q17"]
    elif bad == "receipt":
        trial["outcomes"].popitem()
    elif bad == "missing_key":
        del col[_key(trial, i)]
    elif bad == "mask_shape":
        flags[k]["extra"] = False
    elif bad == "numeric":
        flags[k]["long"] = 1
    elif bad == "non_nested":
        flags[k]["default"] = False
    elif bad == "phantom":
        flags[list(flags)[_positions(trial, "f02")[4]]] = dict.fromkeys(
            reach.MASKS, True
        )
    elif bad == "clock":
        trial["clock"]["pause"][i] = trial["clock"]["pause"][i]._replace(onset=31)
    elif bad == "swapped_pause":
        j = _positions(trial, "f02")[1]
        for name in ("views", "clock", "tails"):
            slots = trial[name]["pause"]
            slots[i], slots[j] = slots[j], slots[i]
    elif bad == "tail":
        tails[i] = trial["tails"]["short"][i]
    elif bad == "tail_type":
        tails[i] = tails[i]._replace(
            original=reach.veto.Verdict("quiet", True, "quiet")
        )
    elif bad == "quiet_short":
        tails[i] = tails[i]._replace(original=reach.veto.Verdict("quiet", 23, "quiet"))
    elif bad == "unclosed":
        tails[_positions(trial, "withdrawal")[0]] = tails[i]
    elif bad == "altered_cut":
        grid = trial["views"]["pause"]
        grid[i] = [dict(grid[i][0], end=grid[i][0]["end"] + fixture.F)]
    with pytest.raises(Invalid):
        reach.report(**trial)
