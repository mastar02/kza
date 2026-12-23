"""KS820. Synthetic traces and votes only. No WAVs, models or service."""

from copy import deepcopy
import json
import struct

import pytest

from experiment import Invalid
from name_cover import native_score as f32
import ssl_panel as study
import test_bridge_proof as fake

F = fake.S
N = fake.N
OFF = "tune-0-001-0"
VARIANT = "tune-0-004-0"
ROOM = "tune-0-007-0"
NAMED = "tune-0-056-0"
UNNAMED = "tune-0-017-0"
LABELS = {OFF: "off", VARIANT: "off", ROOM: "room_off", NAMED: "none", UNNAMED: "none"}


def _batch(*keys):
    cases, votes = {}, {}
    run = {arm: {} for arm in ("original", "normal", "strict", "cooldown")}
    for key in keys:
        case = cases[key] = dict(
            id=key,
            split="tune",
            expected=LABELS[key],
            request=LABELS[key] != "none",
            named=key != UNNAMED,
            onset=28 * F,
            end=52 * F,
            samples=N * F,
            sha256="a" * 64,
        )
        votes[key] = dict(vad=27, alert=40)
        for arm, events in run.items():
            event = fake.capture(case, "current")
            event["trace"][20][0] = f32(0.9)
            event["trace"][27][1] = f32(0.88)
            event["trace"][0][2] = 4.5 if arm == "original" else 1.5
            event.update(
                peak=f32(0.9), secondary=f32(0.88), max_wake_ms=event["trace"][0][2]
            )
            events[key] = event
    return cases, run, votes


def _publish(event, *ends):
    event.update(
        detected=len(ends),
        selected=len(ends),
        clips=[fake.clip() | dict(score=event["secondary"], end=end) for end in ends],
    )


def _totals(p):
    present, absent = p["published"], p["absent"]
    assert p["n"] == present["n"] + absent["n"]
    assert (
        present["any"]
        == present["before_first_end"]
        + present["equal_first_end"]
        + present["after_first_end"]
    )
    assert absent["timely_window"]["n"] == absent["timely"]
    crossings = absent["crossings"]
    assert tuple(crossings) == ("neither", "primary_only", "secondary_only", "both")
    for cell in [present, absent, *crossings.values()]:
        assert cell["n"] == cell["no_alert"] + cell["any"]
        assert (
            cell["no_alert"]
            == cell["no_vad"] + cell["short"] + cell["complete_no_alert"]
        )
        assert cell["any"] == cell["premature"] + cell["timely"] + cell["late"]
    for name in ("n", "any", "timely", "premature", "late", "no_alert"):
        assert sum(x[name] for x in crossings.values()) == absent[name]


def test_common_clock_keeps_every_wave_and_separates_controls_and_f02():
    cases, run, votes = _batch(*LABELS)
    _publish(run["original"][OFF], 56 * F)
    _publish(run["normal"][OFF], 56 * F)
    _publish(run["strict"][VARIANT], 51 * F)
    _publish(run["normal"][UNNAMED], 54 * F)
    votes[VARIANT] = dict(vad=15, alert=28)
    votes[ROOM] = dict(vad=50, alert=63)
    votes[NAMED] = dict(vad=None, alert=None)
    saved = deepcopy((cases, run, votes))
    result = study.report(cases, run, votes)
    assert (cases, run, votes) == saved
    assert (
        study.report(cases, dict(reversed(run.items())), dict(reversed(votes.items())))
        == result
    )
    assert tuple(result) == ("normal", "strict", "cooldown")
    for groups in result.values():
        assert {k: p["n"] for k, p in groups.items()} == dict(
            all=5, requests=3, f02=2, controls=2, unnamed=1
        )
        for panel in groups.values():
            _totals(panel)
    assert result["normal"]["f02"]["published"]["timely"] == 1
    assert result["normal"]["f02"]["absent"]["premature"] == 1
    assert result["strict"]["f02"]["published"]["premature"] == 1
    assert result["strict"]["f02"]["absent"]["timely"] == 1
    assert result["strict"]["requests"]["absent"]["late"] == 1
    assert result["strict"]["f02"]["absent"]["late"] == 0
    assert result["strict"]["controls"]["absent"]["no_vad"] == 1
    assert result["strict"]["unnamed"]["absent"]["timely"] == 1
    assert result["normal"]["unnamed"]["published"]["before_first_end"] == 1
    assert result["cooldown"]["all"]["absent"]["n"] == 5


def test_empty_groups_have_only_zero_counters_and_no_identifiers_escape():
    cases, run, votes = _batch(UNNAMED)
    _publish(run["normal"][UNNAMED], 52 * F)
    result = study.report(cases, run, votes)

    def check(tree, empty):
        if type(tree) is dict:
            for k, v in tree.items():
                assert (
                    type(k) is str and UNNAMED not in k and "synthetic string" not in k
                )
                check(v, empty or k in ("requests", "f02"))
        else:
            assert type(tree) is int and tree >= 0 and (not empty or tree == 0)

    check(result, False)
    assert json.loads(json.dumps(result)) == result
    _totals(result["strict"]["requests"])


@pytest.mark.parametrize(
    "onset,end,state",
    [
        (40 * F, 51 * F, "premature"),
        (40 * F - 1, 51 * F, "timely"),
        (20 * F, 30 * F, "timely"),
        (20 * F, 30 * F - 1, "late"),
    ],
)
def test_clock_is_open_on_the_left_and_inclusive_after_800ms(onset, end, state):
    cases, run, votes = _batch(OFF)
    cases[OFF].update(onset=onset, end=end)
    _publish(run["normal"][OFF], 56 * F)
    result = study.report(cases, run, votes)
    assert result["normal"]["f02"]["published"][state] == 1
    absent = result["strict"]["f02"]["absent"]
    assert absent[state] == 1
    assert absent["timely_window"]["n"] == int(state == "timely")


def test_window_counts_missing_samples_and_preceding_frames_exactly():
    cases, run, votes = _batch(*LABELS)
    cases[OFF].update(onset=24 * F, end=40 * F)
    cases[VARIANT].update(onset=24 * F - 1, end=40 * F + 1)
    cases[ROOM].update(onset=27 * F, end=51 * F)
    cases[NAMED].update(onset=2 * F, end=10 * F)
    votes[NAMED] = dict(vad=0, alert=13)
    votes[UNNAMED] = dict(vad=0, alert=13)
    groups = study.report(cases, run, votes)["strict"]
    assert groups["all"]["absent"]["timely_window"] == dict(
        n=4,
        onset_covered=3,
        end_covered=2,
        full=2,
        left_padded=1,
        missing_end=2,
        missing_end_samples=11 * F + 1,
        max_missing_end_samples=11 * F,
    )
    assert groups["f02"]["absent"]["timely_window"]["full"] == 1
    assert groups["controls"]["absent"]["premature"] == 1


def test_no_anchor_short_signal_and_no_alert_on_complete_window_do_not_disappear():
    cases, run, votes = _batch(*LABELS)
    votes[OFF] = dict(vad=N - 13, alert=N)
    votes[VARIANT] = dict(vad=N - 13, alert=None)
    votes[ROOM] = dict(vad=N - 12, alert=None)
    votes[NAMED] = dict(vad=N - 1, alert=None)
    votes[UNNAMED] = dict(vad=None, alert=None)
    p = study.report(cases, run, votes)["cooldown"]["all"]
    a = p["absent"]
    assert a["n"] == 5 and a["any"] == a["late"] == 1
    assert (
        a["no_alert"] == 4
        and a["no_vad"] == a["complete_no_alert"] == 1
        and a["short"] == 2
    )
    _totals(p)


def test_first_end_is_a_sample_boundary_without_verifier_latency_or_later_clips():
    cases, run, votes = _batch(OFF, VARIANT, ROOM)
    for k, d in zip(cases, (-F // 2, 0, F // 2), strict=True):
        e = run["strict"][k]
        _publish(e, 40 * F + d, 67 * F)
        e["clips"][0]["shadow_ms"] = 900
    result = study.report(cases, run, votes)["strict"]
    p = result["all"]["published"]
    assert p["any"] == 3
    assert p["before_first_end"] == p["equal_first_end"] == p["after_first_end"] == 1
    assert result["f02"]["published"]["before_first_end"] == 0


def _below(value):
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


@pytest.mark.parametrize("p", [_below(0.4), 0.4, f32(0.4)])
@pytest.mark.parametrize("b", [_below(0.55), 0.55, f32(0.55)])
def test_joint_bands_include_binary32_ties_even_at_different_frames(p, b):
    cases, run, votes = _batch(OFF)
    for events in run.values():
        event = events[OFF]
        event["trace"][20][0] = event["peak"] = p
        event["trace"][27][1] = event["secondary"] = b
    for groups in study.report(cases, run, votes).values():
        a = groups["all"]["absent"]
        label = {
            (False, False): "neither",
            (True, False): "primary_only",
            (False, True): "secondary_only",
            (True, True): "both",
        }[p >= 0.4, b >= 0.55]
        assert a["crossings"][label]["timely"] == 1
        _totals(groups["all"])


@pytest.mark.parametrize(
    "vote",
    [
        None,
        {},
        {"vad": 1},
        {"alert": 14},
        dict(vad=0, alert=13, extra=False),
        dict(vad=None, alert=13),
        dict(vad=True, alert=14),
        dict(vad=False, alert=None),
        dict(vad=0, alert=True),
        dict(vad=0, alert=13.0),
        dict(vad=0.0, alert=None),
        dict(vad=-1, alert=None),
        dict(vad=N, alert=None),
        dict(vad=0, alert=12),
        dict(vad=1, alert=15),
        dict(vad=N - 12, alert=N + 1),
    ],
)
def test_bad_votes_are_not_unalerted_waves(vote):
    cases, run, votes = _batch(OFF, ROOM)
    votes[ROOM] = vote
    with pytest.raises(Invalid, match="^ks820_(vote|vad|alert)$"):
        study.report(cases, run, votes)


@pytest.mark.parametrize(
    "mutation",
    [
        "no_cases",
        "missing_vote",
        "extra_vote",
        "shift",
        "arm",
        "new_arm",
        "missing_event",
        "order",
        "id",
        "trace",
        "marks",
        "negative",
        "reversed",
        "length",
        "split",
        "alias",
        "class",
        "f02",
    ],
)
def test_inventory_marks_and_arm_binding_fail_closed(mutation):
    cases, run, votes = _batch(OFF, VARIANT)
    events = run["cooldown"]
    last = events[VARIANT]
    changes = {
        "no_cases": cases.clear,
        "missing_vote": lambda: votes.pop(VARIANT),
        "extra_vote": lambda: votes.update({ROOM: votes[OFF]}),
        "shift": lambda: votes.update({ROOM: votes.pop(VARIANT)}),
        "arm": lambda: run.pop("original"),
        "new_arm": lambda: run.update(other=events),
        "missing_event": lambda: events.pop(VARIANT),
        "order": lambda: run.update(cooldown=dict(reversed(events.items()))),
        "id": lambda: last.update(id=OFF),
        "trace": lambda: last["trace"][0].__setitem__(0, 0.01),
        "marks": lambda: cases[VARIANT].update(onset=True),
        "negative": lambda: cases[VARIANT].update(onset=-1),
        "reversed": lambda: cases[VARIANT].update(onset=52 * F),
        "length": lambda: cases[VARIANT].update(end=N * F + 1),
        "split": lambda: cases[VARIANT].update(split="guard"),
        "alias": lambda: cases[VARIANT].update(named=1),
        "class": lambda: cases[VARIANT].update(request=False),
        "f02": lambda: cases[VARIANT].update(expected="room_off"),
    }
    changes[mutation]()
    with pytest.raises(Invalid):
        study.report(cases, run, votes)
