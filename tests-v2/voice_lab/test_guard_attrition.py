"""GP803. Invented pressure captures, with no microphones or inference."""

from copy import deepcopy
from itertools import product
import json
import struct

import pytest

from experiment import Invalid
import guard_attrition as study
import guard_takeover as gt
from name_cover import native_score as f32
import test_guard_takeover as fake

F = fake.F
STATES = ("no_detection", "detected_only", "selected_only", "published")


def _batch(rows):
    """Use different labels and transitions, including two control classes."""
    cases = {}
    for i, label, _ in rows:
        key = f"tune-0-{i:03}-0"
        case = fake._case(key, control=label == "none", named=i != 17)
        cases[key] = case | dict(expected=label, onset=7 * F, end=47 * F)
    run = fake._version(cases, crossing=f32(0.88))
    for key, (_, _, states) in zip(cases, rows, strict=True):
        for arm, phase in zip(
            ("original", "normal", "strict", "cooldown"),
            states[0] + states,
            strict=True,
        ):
            e = run[arm][key]
            e["trace"][25][0] = f32(0.42)
            e.update(
                detected=int(phase != "0"),
                selected=int(phase in "SP"),
                dropped=int(phase == "S"),
                no_speech=int(phase == "D"),
                clips=[
                    fake._clip() | dict(kind=1, score=e["peak"], shadow="", shadow_ms=0)
                ]
                if phase == "P"
                else [],
            )
    return cases, run


def _mix():
    return _batch(
        [
            (0, "on", "0P0"),
            (1, "off", "PD0"),
            (4, "off", "SSP"),
            (6, "room_on", "PPS"),
            (7, "room_off", "P0P"),
            (17, "none", "PS0"),
            (56, "none", "0PP"),
        ]
    )


def _totals(panel):
    n = panel["n"]
    assert sum(sum(r.values()) for r in panel["crossings"].values()) == n
    for observation in panel["arms"].values():
        states = observation["states"]
        assert sum(states.values()) == n and tuple(states) == STATES
        first = observation["first"]
        assert first["primary"] + first["secondary"] == states["published"]
        assert first["full"] + first["disjoint"] <= states["published"]
        assert observation["multiple"] <= states["published"]


def _same_population(cases, run, groups):
    prior = gt.report(cases, run, run)["groups"]
    sizes = {k: p["n"] for k, p in groups.items()}
    for arm, panels in prior.items():
        assert {k: p["n"] for k, p in panels.items()} == sizes
        for key, panel in panels.items():
            view = groups[key]["arms"][arm]
            assert view["states"]["published"] == panel["published_before"]
            assert view["multiple"] == panel["multiple_before"]


def test_common_misses_and_attrition_never_cancel_against_gains():
    cases, run = _mix()
    saved = deepcopy((cases, run))
    result = study.report(cases, run)
    assert saved == (cases, run)
    assert result["historical_drift"] == 0
    groups = result["groups"]
    _same_population(cases, run, groups)
    assert {k: p["n"] for k, p in groups.items()} == dict(
        all=7, requests=5, f02=2, controls=2, unnamed=1
    )
    strict = groups["requests"]["vs_normal"]["strict"]
    assert strict["published"] == dict(both=1, lost=2, gained=1, neither=1)
    assert (strict["net_loss"], strict["net_gain"]) == (1, 0)
    assert strict["transitions"]["published"]["detected_only"] == 1
    assert strict["transitions"]["selected_only"]["selected_only"] == 1
    assert strict["lost"]["arms"]["strict"]["guarded"] == 2
    assert strict["lost"]["arms"]["strict"]["no_speech"] == 1
    assert strict["neither"]["arms"]["strict"]["dropped"] == 1
    assert groups["requests"]["never"]["n"] == 0
    f02 = groups["f02"]["vs_normal"]
    assert f02["strict"]["published"] == dict(both=0, lost=1, gained=0, neither=1)
    assert f02["cooldown"]["published"] == dict(both=0, lost=1, gained=1, neither=0)
    assert f02["cooldown"]["net_loss"] == f02["cooldown"]["net_gain"] == 0
    assert groups["controls"]["vs_normal"]["strict"]["gained"]["n"] == 1
    assert groups["unnamed"]["vs_normal"]["cooldown"]["lost"]["n"] == 1
    for panel in groups.values():
        _totals(panel)
        _totals(panel["never"])
        for target, pair in panel["vs_normal"].items():
            assert sum(pair["published"].values()) == panel["n"]
            assert (
                sum(pair["transitions"][s]["published"] for s in STATES)
                == panel["arms"][target]["states"]["published"]
            )
            for state in STATES:
                assert (
                    sum(pair["transitions"][state].values())
                    == panel["arms"]["normal"]["states"][state]
                )
            for name in ("lost", "gained", "neither"):
                assert pair[name]["n"] == pair["published"][name]
                _totals(pair[name])


def test_real_synthetic_loader_and_no_detail_or_text_in_the_report(
    tmp_path, monkeypatch
):
    cases, run = gt.load(*fake._inputs(tmp_path, monkeypatch))
    result = study.report(cases, run)
    first = result["groups"]["f02"]["arms"]["strict"]["first"]
    assert first["secondary"] == first["late_over_100ms"] == first["disjoint"] == 1
    assert first["full"] == 0

    def check(tree):
        if type(tree) is dict:
            for key, child in tree.items():
                assert type(key) is str and fake.ID not in key
                check(child)
        else:
            assert type(tree) is int and tree >= 0

    check(result)
    assert json.loads(json.dumps(result)) == result
    assert not result["groups"]["controls"]["n"]
    _totals(result["groups"]["controls"])


def test_four_by_four_transitions_and_three_way_absence():
    for i, j in product(range(4), repeat=2):
        cases, run = _batch([(1, "off", "0DSP"[i] + "0DSP"[j] + "0")])
        f02 = study.report(cases, run)["groups"]["f02"]
        strict = f02["vs_normal"]["strict"]
        assert strict["transitions"][STATES[i]][STATES[j]] == 1
        assert strict["net_gain"] == int(i != 3 and j == 3)
        assert strict["net_loss"] == int(i == 3 and j != 3)
        assert f02["never"]["n"] == int(i != 3 and j != 3)


def _below(value):
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


@pytest.mark.parametrize(
    "primary,p",
    [
        (0.0, "below_40"),
        (_below(0.4), "below_40"),
        (f32(0.4), "40_to_45"),
        (_below(0.45), "40_to_45"),
        (f32(0.45), "45_to_85"),
        (_below(0.85), "45_to_85"),
        (f32(0.85), "at_least_85"),
    ],
)
@pytest.mark.parametrize(
    "bank,b",
    [
        (0.0, "below_55"),
        (_below(0.55), "below_55"),
        (f32(0.55), "55_to_85"),
        (_below(0.85), "55_to_85"),
        (f32(0.85), "at_least_85"),
        (f32(0.9), "at_least_85"),
    ],
)
def test_binary32_bands_are_joint_inclusive_and_not_a_prediction(primary, p, bank, b):
    cases, run = _batch([(1, "off", "000")])
    for events in run.values():
        event = events[fake.ID]
        event["trace"][25][0] = 0.0
        event["trace"][32][0] = primary
        event["trace"][21][1] = bank
        event.update(peak=primary, secondary=bank, guard=0)
    group = study.report(cases, run)["groups"]["f02"]
    for subset in (group, group["never"], group["vs_normal"]["strict"]["neither"]):
        _totals(subset)
        assert subset["crossings"][p][b] == 1
        assert subset["arms"]["strict"]["states"]["no_detection"] == 1
        assert subset["arms"]["strict"]["guarded"] == 0


@pytest.mark.parametrize("peak", [f32(0.55), _below(0.85), f32(0.85)])
def test_bank_only_miss_can_have_no_primary_guard_frame(peak):
    cooldown = peak == f32(0.85)
    cases, run = _batch([(1, "off", "PPP" if cooldown else "PP0")])
    for events in run.values():
        event = events[fake.ID]
        event["trace"][25][0] = event["trace"][32][0] = 0.0
        event["trace"][21][1] = peak
        event.update(peak=0.0, secondary=peak, guard=0)
        if event["clips"]:
            event["clips"][0].update(kind=5, score=peak)
    pairs = study.report(cases, run)["groups"]["f02"]["vs_normal"]
    assert pairs["strict"]["published"]["both"] == 1
    assert pairs["cooldown"]["published"]["lost"] == int(not cooldown)
    assert pairs["cooldown"]["lost"]["arms"]["cooldown"]["guarded"] == 0
    if not cooldown:
        run["cooldown"][fake.ID].update(detected=1)
        with pytest.raises(Invalid, match="^gp803_counts$"):
            study.report(cases, run)


@pytest.mark.parametrize("offset", [0, 1, 1600, 1601])
def test_coverage_is_sample_exact_and_distinct_from_gp1_lateness(offset):
    cases, run = _batch([(1, "off", "PPP")])
    cases[fake.ID]["onset"] -= offset
    first = study.report(cases, run)["groups"]["f02"]["arms"]["strict"]["first"]
    assert first["full"] == int(offset == 0)
    assert first["late"] == int(offset > 0)
    assert first["late_over_100ms"] == int(offset > 1600)


def test_no_later_clip_repairs_first_coverage_or_erases_cut():
    cases, run = _batch([(1, "off", "PPP")])
    e = run["strict"][fake.ID]
    e.update(selected=2, detected=2)
    e["clips"].insert(
        0, fake._clip() | dict(start=9 * F, end=46 * F, leading_speech_cut=True)
    )
    normal = run["normal"][fake.ID]
    normal["clips"][0]["leading_speech_cut"] = True
    result = study.report(cases, run)
    assert result["historical_drift"] == 1
    panel = result["groups"]["f02"]
    a = panel["arms"]["normal"]["first"]
    assert a["full"] == a["cut"] == 1
    s = panel["arms"]["strict"]
    assert s["multiple"] == 1
    assert s["first"] == dict(
        primary=0,
        secondary=1,
        full=0,
        late=1,
        late_over_100ms=1,
        early_end=1,
        disjoint=0,
        cut=1,
    )
    assert panel["vs_normal"]["strict"]["first_full"]["lost"] == 1
    assert panel["vs_normal"]["strict"]["published"]["lost"] == 0


def test_timings_are_structural_checks_not_an_outcome():
    cases, run = _batch([(1, "off", "PPP")])
    initial = study.report(cases, run)
    run["original"][fake.ID]["clips"][0]["shadow_ms"] = 19
    for arm in ("normal", "strict", "cooldown"):
        e = run[arm][fake.ID]
        e["trace"][0][2] = e["max_wake_ms"] = 25.0
    assert study.report(cases, run) == initial


@pytest.mark.parametrize(
    "mutation,code",
    [
        ("order", "case_order"),
        ("missing", "case_order"),
        ("bool", "bad_capture"),
        ("selected", "bad_capture"),
        ("no_speech", "gp803_counts"),
        ("dropped", "gp803_counts"),
        ("guard", "gp803_counts"),
        ("detected", "gp803_counts"),
        ("trace", "gp787_scores"),
        ("max", "invalid_trace"),
        ("time", "invalid_trace"),
        ("bad_onset", "gp803_marks"),
        ("end", "gp803_marks"),
        ("missing_end", "gp803_marks"),
    ],
)
def test_corrupted_pair_never_removes_a_position(mutation, code):
    cases, run = _mix()
    events = run["strict"]
    last = next(reversed(events))
    event = events[last]
    changes = {
        "order": lambda: run.update(strict=dict(reversed(events.items()))),
        "missing": lambda: events.pop(last),
        "bool": lambda: event.update(guard=True),
        "selected": lambda: event.update(selected=0),
        "guard": lambda: event.update(guard=2),
        "detected": lambda: event.update(detected=3),
        "no_speech": lambda: event.update(no_speech=1),
        "dropped": lambda: event.update(clips=[], dropped=0),
        "trace": lambda: event["trace"][0].__setitem__(0, 0.1),
        "max": lambda: event.update(max_wake_ms=0.0),
        "time": lambda: event["trace"][-1].__setitem__(2, False),
        "bad_onset": lambda: cases[last].update(onset=False),
        "end": lambda: cases[last].update(end=cases[last]["samples"] + 1),
        "missing_end": lambda: cases[last].pop("end"),
    }
    changes[mutation]()
    with pytest.raises(Invalid, match=f"^{code}$"):
        study.report(cases, run)


@pytest.mark.parametrize("index,unnamed", [(17, 1), (56, 0)])
def test_control_loader_preserves_marks_and_gp800_denominators(
    tmp_path, monkeypatch, index, unnamed
):
    cases, run = gt.load(*fake._inputs(tmp_path, monkeypatch, index=index))
    groups = study.report(cases, run)["groups"]
    _same_population(cases, run, groups)
    assert {k: p["n"] for k, p in groups.items()} == dict(
        all=1, requests=0, f02=0, controls=1, unnamed=unnamed
    )
    first = groups["controls"]["arms"]["strict"]["first"]
    assert first["disjoint"] == first["secondary"] == 1


def test_incomplete_is_detected_but_not_selected_or_published():
    cases, run = _batch([(1, "off", "PDS")])
    run["strict"][fake.ID].update(no_speech=0, incomplete=1)
    p = study.report(cases, run)["groups"]["f02"]["vs_normal"]["strict"]
    lost = p["lost"]["arms"]["strict"]
    assert lost["incomplete"] == lost["states"]["detected_only"] == 1
    assert lost["no_speech"] == lost["dropped"] == 0


@pytest.mark.parametrize(
    "arm,p,b",
    [
        ("normal", 0.4, 0.0),
        ("strict", 0.44999998, 0.0),
        ("strict", 0.0, 0.55),
        ("cooldown", 0.85, 0.0),
        ("cooldown", 0.0, 0.85),
    ],
)
def test_native_counts_and_bands_agree_for_short_json(arm, p, b):
    cases, run = _batch([(1, "off", "000")])
    for events in run.values():
        e = events[fake.ID]
        e["trace"][25][0] = 0.0
        e["trace"][32][:2] = [p, b]
        e["trace"][21][1] = 0.0
        e.update(peak=p, secondary=b, guard=0)
    run[arm][fake.ID].update(detected=1, incomplete=1)
    raw = json.loads(json.dumps(run))
    expected = deepcopy(run)
    for events in expected.values():
        e = events[fake.ID]
        e["trace"][32][:2] = [f32(p), f32(b)]
        e.update(peak=f32(p), secondary=f32(b))
    assert study.report(cases, raw) == study.report(cases, expected)


@pytest.mark.parametrize("p", [0.4, 0.85])
def test_native_guard_count_obeys_both_edges_on_short_json(p):
    cases, run = _batch([(1, "off", "000")])
    for events in run.values():
        e = events[fake.ID]
        e["trace"][25][0] = 0.0
        e["trace"][32][0] = p
        e.update(peak=p, guard=0)
    run["cooldown"][fake.ID]["guard"] = 1
    if p == 0.85:
        with pytest.raises(Invalid, match="^gp803_counts$"):
            study.report(cases, run)
    else:
        assert (
            study.report(cases, run)["groups"]["all"]["arms"]["cooldown"]["guarded"]
            == 1
        )
