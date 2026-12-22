"""Invented captures only. No access to the house, trained weights or recordings."""

from dataclasses import replace

import pytest

import bridge_proof
import bridge_proof_inputs as cap
import closing_ceiling as cc
import closing_inputs as inputs
from experiment import Invalid


def _frame(**changes):
    x = dict(start=3, close=20, submitted=44)
    return cc.endpoint(x | changes, 50)


def _trial(**changes):
    clip = dict(
        start=2560,
        end=25600,
        kind=5,
        solo=True,
        shadow="sintético",
        shadow_ms=1,
        leading_speech_cut=False,
        command_tail="quiet",
        score=0.99,
        rms=0.15,
    )
    return (
        dict(dict.fromkeys(cap.COUNTERS, 0), detected=1, selected=1, clips=[clip])
        | changes
    )


def _base():
    return _trial(selected=0, detected=0, clips=[])


def _sample(
    *, trial=None, base=None, window=None, old="new", ref=("f02", True), **changes
):
    case = (
        dict(
            id="id",
            split="guard",
            onset=2560,
            end=12800,
            sha256="b" * 64,
        )
        | changes
    )
    before = dict(
        origin=old,
        cohort="action",
        clip_sha256=bridge_proof.signature(_trial()["clips"][0])
        if old != "unpublished"
        else None,
    )
    return cc.sample(
        case, before, ref, base or _base(), trial or _trial(), window or _frame()
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"start": False},
        {"start": 0},
        {"start": 3.0},
        {"start": None},
        {"start": 20},
        {"close": 2},
        {"close": None},
        {"close": True},
        {"close": 20.0},
        {"submitted": 43},
        {"submitted": 45},
        {"submitted": 44.0},
        {"submitted": 51},
        {"future": 1},
        {"start": 51, "close": None, "submitted": None},
    ],
)
def test_clocks_fail_closed(changes):
    with pytest.raises(Invalid):
        _frame(**changes)


@pytest.mark.parametrize(
    ("window", "outcome"),
    [
        (_frame(start=None, close=None, submitted=None), "no_start"),
        (_frame(close=None, submitted=None), "no_close"),
        (_frame(submitted=None), "cancelled"),
    ],
)
def test_cancellation_is_still_visible_but_never_a_delivery(window, outcome):
    row = _sample(window=window, trial=_base(), old="unpublished")
    assert row.outcome == outcome and not row.eligible and not row.issues
    assert row.window == window


def test_dropped_post_offer_does_not_become_an_extra():
    r = _sample(trial=_trial(clips=[], dropped=1), old="unpublished")
    assert r.outcome == "unpublished" and not r.eligible and not r.issues
    assert r.output_lag - r.lag == 1920 * 16
    assert cc.counts([r])["offered"] == 1


def test_intervals_in_samples_and_rounding():
    row = _sample()
    assert row.eligible and not row.issues
    x = cc.counts([row])
    assert x["by_800_ms"] == x["eligible"] == x["local_off"] == 1
    assert x["closure"]["p99_ms"] == 800 and x["offer"]["p99_ms"] == 2720
    assert _sample(onset=2559).outcome == "missing_start"
    assert _sample(end=25601).outcome == "missing_end"
    assert _sample(end=25600).eligible
    assert cc.counts([_sample(end=12799)])["by_800_ms"] == 0
    # Check both sides of 1600 ms with a physically possible positive span.
    w = _frame(start=1, close=26, submitted=50)
    trial = _trial()
    trial["clips"][0].update(start=0, end=26 * cc.STEP)
    arg = dict(trial=trial, window=w, onset=2)
    assert _sample(**arg, end=6 * cc.STEP).outcome == "timely"
    assert _sample(**arg, end=6 * cc.STEP - 1).outcome == "late"


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", 1280),
        ("end", 26880),
        ("kind", 1),
        ("leading_speech_cut", True),
        ("shadow", "   "),
        ("solo", False),
        ("command_tail", "unknown"),
    ],
)
def test_a_submitted_interval_still_needs_a_unique_quiet_publication(field, value):
    trial = _trial()
    trial["clips"][0][field] = value
    row = _sample(trial=trial)
    assert not row.eligible and "unverified_extra" in row.issues


def test_changed_publication_or_disappearance_is_a_veto():
    for trial in (_base(), _trial()):
        if trial["clips"]:
            trial["clips"][0]["end"] += cc.STEP
        r = _sample(trial=trial, base=_trial(), old="ordinary")
        assert not r.eligible and "ordinary_changed" in r.issues
    trial = _trial()
    trial["clips"] *= 2
    assert "multiple" in _sample(trial=trial).issues


def test_only_shadow_duration_is_volatile():
    trial = _trial()
    trial["clips"][0]["shadow_ms"] += 9
    w = _frame(start=None, close=None, submitted=None)
    r = _sample(trial=trial, base=_trial(), old="ordinary", window=w)
    assert not r.issues and not r.eligible
    trial["clips"][0]["shadow"] += "!"
    assert (
        "ordinary_changed"
        in _sample(trial=trial, base=_trial(), old="ordinary", window=w).issues
    )


@pytest.mark.parametrize("field", cap.COUNTERS)
def test_each_publication_counter_is_bound(field):
    trial = _trial()
    trial[field] += 1
    row = _sample(trial=trial)
    assert not row.eligible and "counter_" + field in row.issues


def test_reference_promotion_ceiling():
    rows = [
        replace(_sample(), key=str(i), goal="f01" if i else "f02") for i in range(5)
    ]
    r = cc.ceiling(rows, 0)
    assert r["training_permitted"] and not r["production_authorized_by_report"]
    assert not cc.ceiling(rows, 1)["training_permitted"]
    assert not cc.ceiling(rows[:-1], 0)["training_permitted"]
    assert not cc.ceiling([replace(e, goal="f01") for e in rows], 0)[
        "training_permitted"
    ]
    for other in (_sample(ref=None), _sample(ref=("f02", False)), _sample(onset=2559)):
        assert not cc.ceiling([*rows[:-1], other], 0)["training_permitted"]
    assert not cc.ceiling([*rows, replace(rows[0], key="6", issues=("drift",))], 0)[
        "training_permitted"
    ]


def test_pcm_alignment_excludes_two_different_locations():
    frame = bytes(2 * cc.STEP)
    one = bytes([1]) * len(frame)
    inputs.unique(frame + one + frame, cc.STEP, 2 * cc.STEP)
    with pytest.raises(Invalid, match="ambiguous"):
        inputs.unique(frame + one + frame, 0, cc.STEP)
    with pytest.raises(Invalid, match="range"):
        inputs.unique(one, 1, cc.STEP)


def test_expected_inventory_order_and_plan_digest():
    names = list(inputs.paths())
    assert len(names) == len(set(names)) == 36
    assert names[0] == "forward-tune-current.jsonl"
    assert names[17] == "forward-holdout-endpoint.time"
    assert names[18] == "reverse-holdout-endpoint.jsonl"
    assert names[-1] == "reverse-tune-current.time"
    assert inputs.exp.digest(inputs.exp.LAB / "CLOSING_VETO.md") == inputs.PLAN


@pytest.mark.parametrize("arm", inputs.ARMS)
def test_exact_policy_and_sidecar(arm):
    row = dict.fromkeys(inputs.guard.SIDECAR)
    row["policy"] = {} if arm == "current" else {"probe_subordinate": True}
    assert inputs._policy(row, arm)["policy"] == {}
    for other in (row | {"more": 1}, row | {"policy": {"probe_subordinate": 1}}):
        with pytest.raises(Invalid):
            inputs._policy(other, arm)


def test_clock_omission_or_cross_arm_collection():
    event = dict(
        _base(),
        id="x",
        sha256="b" * 64,
        frames=50,
        threshold=inputs.binder.THRESHOLD,
        peak=0.25,
        secondary=0.13,
        max_wake_ms=1.0,
        trace=[[0.25, 0.13, 1.0]] * 50,
    )
    cases = {"x": {"sha256": event["sha256"], "samples": cc.STEP * 50}}
    raw = inputs.encode(event)
    measured = inputs.encode(event | {inputs.CLOCK: inputs.asdict(_frame())})
    assert inputs._decode(raw, cases, "current") == ({"x": event}, {})
    assert inputs._decode(measured, cases, "endpoint") == (
        {"x": event},
        {"x": _frame()},
    )
    for body, arm in ((raw, "endpoint"), (measured, "current")):
        with pytest.raises(Invalid, match="wk300_fields"):
            inputs._decode(body, cases, arm)


@pytest.mark.parametrize("goal", [None, False, "", "f13", 0])
def test_missed_requires_a_registered_goal(goal):
    r = replace(_sample(), goal=goal)
    assert not r.eligible
    with pytest.raises(Invalid, match="reference_keys"):
        cc.ceiling([r], 0)


def test_cannot_train_by_multiplying_the_same_local_off():
    with pytest.raises(Invalid, match="reference_keys"):
        cc.ceiling([_sample()] * 5, 0)
