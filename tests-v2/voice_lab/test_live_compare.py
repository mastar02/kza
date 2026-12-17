"""Synthetic BA14 captures. No runtime, audio, shadow engine or household."""

import json
from copy import deepcopy

import pytest

import bridge_proof_inputs as source
import experiment
import rebind_reads as binder
from hybrid_run import encode
from live_compare import compare

HIT = "Nexa, porfa, apagá la luz."
MISS = "Nexa, no apagues la luz, marcador sintético."
FRAMES = 96
FIRST = "fixture-sentinel-0"
SECOND = "fixture-sentinel-1"


def _clip(text, kind=5):
    return dict(
        start=8 * source.FRAME,
        end=55 * source.FRAME,
        kind=kind,
        score=binder.PROBE_MIN,
        rms=0.1,
        solo=True,
        leading_speech_cut=False,
        shadow=text,
        shadow_ms=19,
        command_tail="quiet",
    )


def _bank(*scenarios):
    cases = {}
    run = {name: {} for name in ("current", "observe", "veto")}
    reports = {name: [] for name in ("observe", "veto")}
    for i, (request, scenario) in enumerate(scenarios):
        key = f"fixture-sentinel-{i}"
        sha = f"{100+i:064x}"
        cases[key] = dict(
            id=key, request=request, samples=FRAMES * source.FRAME, sha256=sha
        )
        assert scenario in (
            "primary",
            "tempo",
            "empty",
            "hit",
            "miss",
            "late_hit",
            "late_miss",
        )
        for arm, events in run.items():
            ordinary = scenario in ("primary", "tempo")
            checked = int(
                arm != "current"
                and scenario in ("hit", "miss", "late_hit", "late_miss")
            )
            matched = int(checked and scenario.endswith("hit"))
            published = int(
                checked
                and (arm == "observe" or matched)
                and not scenario.startswith("late")
            )
            if arm != "current":
                reports[arm].append(
                    dict(
                        id=key,
                        checked=checked,
                        matched=matched,
                        published=published,
                        matched_published=matched * published,
                    )
                )
            clips = []
            if ordinary:
                clips.append(_clip(MISS, 1 if scenario == "primary" else 5))
            if published:
                clips.append(_clip(HIT if matched else MISS))
            trace = [[0.15, 0.25, 1.5] for _ in range(FRAMES)]
            trace[24] = [0.6, 0.75, 2.5] if ordinary else [0.2, 0.3, 2.5]
            peak, secondary, ms = trace[24]
            events[key] = dict(
                id=key,
                sha256=sha,
                frames=FRAMES,
                trace=trace,
                threshold=binder.THRESHOLD,
                peak=peak,
                secondary=secondary,
                max_wake_ms=ms,
                detected=ordinary + checked,
                selected=ordinary + checked,
                guard=0,
                incomplete=0,
                dropped=checked - published,
                no_speech=0,
                clips=clips,
            )
    return cases, (run, deepcopy(run)), (reports, deepcopy(reports))


def _compare(cases, runs, meters):
    # Exercise the real ingress contract before the semantic comparison.
    for run in runs:
        for events in run.values():
            source.validate_events(events, cases)
    result = compare(cases, runs, meters)
    assert result["production_authorized_by_report"] is False
    assert result["independent_validation"] is False
    raw = encode(result)
    assert json.loads(raw) == result
    for sentinel in (FIRST, "Nexa", "marcador", cases[FIRST]["sha256"]):
        assert sentinel.encode() not in raw
    return result


def test_two_passes_distinguish_shared_tempo_hidden_checks_and_actual_removals():
    data = _bank(
        (True, "primary"),
        (True, "tempo"),
        (True, "hit"),
        (True, "miss"),
        (False, "empty"),
        (False, "miss"),
        (False, "late_hit"),
        (False, "late_miss"),
    )
    cases, runs, meters = data
    # Reverse insertion order of the arms, never the WAVs.
    runs = (runs[0], dict(reversed(runs[1].items())))
    for events in runs[1].values():
        for event in events.values():
            for clip in event["clips"]:
                clip["shadow_ms"] = 2**32 - 1
    original = deepcopy((cases, runs, meters))
    result = _compare(cases, runs, meters)
    assert (cases, runs, meters) == original
    assert result["vetoes"] == []
    assert result["passes"][0] == result["passes"][1]
    assert all(not any(counts.values()) for counts in result["repeat"].values())
    groups = result["passes"][0]
    req, ctrl = groups["requests"], groups["controls"]
    assert req["waves"] == ctrl["waves"] == 4
    assert req["current"]["deliveries"] == 2
    assert req["observe"]["deliveries"] == 4
    assert req["observe"]["additional"] == req["observe"]["attributed"] == 2
    assert req["observe"]["published"] == req["observe"]["checked"] == 2
    assert req["veto"]["deliveries"] == 3
    assert req["veto"]["published"] == req["veto"]["matched_published"] == 1
    assert req["veto"]["dropped"] == req["veto"]["literal_vetoes"] == 1
    assert req["ba7"]["kept"] == req["ba7"]["removed"] == 1
    assert ctrl["observe"]["checked"] == ctrl["veto"]["checked"] == 3
    assert ctrl["observe"]["published"] == 1 and ctrl["veto"]["published"] == 0
    assert ctrl["observe"]["unpublished"] == ctrl["observe"]["dropped"] == 2
    assert ctrl["veto"]["unpublished"] == ctrl["veto"]["dropped"] == 3
    assert ctrl["veto"]["matched_unpublished"] == 1
    assert ctrl["veto"]["literal_vetoes"] == 2
    assert ctrl["ba7"]["unobservable"] == 2 and ctrl["ba7"]["removed"] == 1


@pytest.mark.parametrize("column", [0, 1, 2])
def test_cached_trace_drift_below_unchanged_peaks_even_without_delivery(column):
    cases, runs, meters = _bank((True, "empty"))
    runs[1]["observe"][FIRST]["trace"][0][column] = 0.05
    report = _compare(cases, runs, meters)
    assert report["repeat"]["observe"]["inference"] == 1
    assert report["vetoes"] == ["observe_inference_changed", "repeat_observe"]


def test_repetition_checks_all_arms_by_wave_even_when_group_totals_are_constant():
    cases, runs, meters = _bank((True, "hit"), (True, "miss"))
    for arm in runs[1]:
        a, b = runs[1][arm].values()
        for name in (*source.COUNTERS, "clips"):
            a[name], b[name] = b[name], a[name]
        for e in (a, b):
            e["trace"][1][2] = 0.5
        if arm in meters[1]:
            left, right = meters[1][arm]
            meters[1][arm] = [right | {"id": FIRST}, left | {"id": SECOND}]
    report = _compare(cases, runs, meters)
    assert report["passes"][0] == report["passes"][1]
    assert report["vetoes"] == ["repeat_current", "repeat_observe", "repeat_veto"]
    assert report["repeat"]["veto"] == dict(
        waves=2, inference=2, clips=2, counters=2, meter=2
    )
    assert report["repeat"]["observe"]["meter"] == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("start", source.FRAME),
        ("end", 56 * source.FRAME),
        ("kind", 1),
        ("shadow", HIT),
        ("leading_speech_cut", True),
        ("command_tail", "unknown"),
        ("score", 0.95),
        ("rms", 0.05),
        ("solo", False),
    ],
)
def test_changed_ordinary_same_count_is_never_an_attributed_extra(field, value):
    cases, runs, meters = _bank((True, "tempo"))
    runs[1]["veto"][FIRST]["clips"][0][field] = value
    result = _compare(cases, runs, meters)
    assert "veto_ordinary_changed" in result["vetoes"]
    assert result["repeat"]["veto"]["clips"] == 1
    totals = result["passes"][1]["requests"]["veto"]
    assert totals["missing"] == totals["additional"] == 1
    assert not totals["attributed"]


def test_reordering_and_duplicate_intervals_are_visible_with_unchanged_totals():
    cases, runs, meters = _bank((True, "tempo"))
    for run in runs:
        for arm, events in run.items():
            e = events[FIRST]
            e["clips"].append(_clip(HIT, 1))
            e.update(detected=2, selected=2)
            if arm == "observe":
                e["clips"].reverse()
    result = _compare(cases, runs, meters)
    assert "observe_ordinary_changed" in result["vetoes"]
    assert "current_duplicate_interval" in result["vetoes"]
    assert "veto_multiple_publications" in result["vetoes"]


def test_meter_cannot_claim_an_ordinary_tempo_or_an_extra_without_a_delivery():
    cases, runs, meters = _bank((True, "tempo"), (True, "empty"))
    for run, log in zip(runs, meters, strict=True):
        for key, row in zip(cases, log["observe"], strict=True):
            row.update(checked=1, published=1)
            run["observe"][key].update(detected=2, selected=2)
    result = _compare(cases, runs, meters)
    assert result["passes"][0]["vetoes"]["observe_unattributed"] == 2
    assert result["passes"][0]["requests"]["observe"]["attributed"] == 0


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("kind", 1, "missing_witness"),
        ("shadow", " ", "missing_witness"),
        ("shadow", MISS, "literal_disagreement"),
        ("solo", False, "unverified_extra"),
        ("leading_speech_cut", True, "unverified_extra"),
        ("command_tail", "continued", "unverified_extra"),
    ],
)
def test_screen_must_bind_the_insertion_to_actual_verifier_reading(
    field, value, reason
):
    cases, runs, meters = _bank((True, "hit"))
    for run in runs:
        for arm in ("observe", "veto"):
            run[arm][FIRST]["clips"][0][field] = value
    result = _compare(cases, runs, meters)
    assert {"observe_" + reason, "veto_" + reason} <= set(result["vetoes"])


def test_rejected_control_cannot_hide_a_publication_behind_a_zero_meter():
    cases, runs, meters = _bank((False, "miss"))
    runs[1]["veto"][FIRST]["clips"] = [_clip(MISS)]
    result = _compare(cases, runs, meters)
    assert {"veto_unattributed", "ba7_unexpected", "new_control_publication"} <= set(
        result["vetoes"]
    )
    group = result["passes"][1]["controls"]
    assert group["veto"]["literal_vetoes"] == group["ba7"]["removed"] == 0


def test_matched_control_and_changed_interval_even_when_both_literals_pass():
    cases, runs, meters = _bank((False, "hit"))
    for run in runs:
        run["veto"][FIRST]["clips"][0]["end"] += source.FRAME
    result = _compare(cases, runs, meters)
    assert result["vetoes"] == ["ba7_changed", "new_control_publication"]
    assert result["passes"][0]["controls"]["ba7"]["changed"] == 1


def test_lost_match_and_unmatched_publication_do_not_cancel_in_aggregates():
    cases, runs, meters = _bank((True, "hit"), (True, "miss"))
    for run, log in zip(runs, meters, strict=True):
        run["veto"][FIRST].update(clips=[], dropped=1)
        log["veto"][0].update(published=0, matched_published=0)
        run["veto"][SECOND].update(clips=[_clip(MISS)], dropped=0)
        log["veto"][1].update(published=1)
    result = _compare(cases, runs, meters)
    assert {"ba7_lost", "ba7_unexpected", "veto_unmatched_publication"} <= set(
        result["vetoes"]
    )
    assert result["passes"][0]["vetoes"]["publication_changed"] == 2


@pytest.mark.parametrize(
    "drop,reason", [(0, "veto_missing_drop"), (2, "veto_extra_drop")]
)
def test_literal_rejection_requires_one_drop_relative_to_current(drop, reason):
    cases, runs, meters = _bank((True, "miss"))
    for run in runs:
        run["veto"][FIRST]["dropped"] = drop
    result = _compare(cases, runs, meters)
    assert {reason, "ba7_unconfirmed"} <= set(result["vetoes"])
    assert result["passes"][0]["requests"]["veto"]["literal_vetoes"] == 0


@pytest.mark.parametrize("field", source.COUNTERS)
def test_unexplained_counters_are_not_allowed_on_idle_waves(field):
    cases, runs, meters = _bank((False, "empty"))
    if field == "selected":
        for run in runs:
            for events in run.values():
                events[FIRST].update(detected=1, dropped=1)
    runs[1]["observe"][FIRST][field] = 1
    result = _compare(cases, runs, meters)
    assert "repeat_observe" in result["vetoes"]
    reason = "extra_drop" if field == "dropped" else "counter_changed"
    assert "observe_" + reason in result["vetoes"]


@pytest.mark.parametrize(
    "column", ["checked", "matched", "published", "matched_published"]
)
@pytest.mark.parametrize("value", [True, False, 1.0, 2, -1, "private-sentinel", None])
def test_strict_binary_meters_even_for_two_identical_passes(column, value):
    cases, runs, meters = _bank((True, "hit"))
    for reports in meters:
        reports["observe"][0][column] = value
    with pytest.raises(experiment.Invalid, match="^screen_row$"):
        compare(cases, runs, meters)


@pytest.mark.parametrize(
    "update",
    [
        dict(checked=0),
        dict(matched=0),
        dict(published=0),
        dict(matched_published=0),
    ],
)
def test_inconsistent_joint_count_is_not_a_binary_experiment(update):
    cases, runs, meters = _bank((True, "hit"))
    meters[1]["veto"][0].update(update)
    with pytest.raises(experiment.Invalid, match="^screen_arithmetic$"):
        compare(cases, runs, meters)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("empty", "cases"),
        ("label", "cases"),
        ("run_list", "pair"),
        ("one", "pair"),
        ("missing_arm", "arms"),
        ("extra_arm", "arms"),
        ("missing_meter", "inventory"),
        ("reverse_rows", "row"),
        ("duplicate", "row"),
        ("extra_field", "row"),
        ("missing_field", "row"),
        ("events", "order"),
        ("id", "event"),
        ("latency", "event"),
    ],
)
def test_invalid_inventory_fails_closed_with_an_opaque_code(fault, code):
    cases, runs, meters = _bank((True, "hit"), (False, "empty"))
    rows = meters[1]["observe"]
    if fault == "empty":
        cases.clear()
    elif fault == "label":
        cases[FIRST]["request"] = 1
    elif fault == "run_list":
        runs = list(runs)
    elif fault == "one":
        meters = meters[:1]
    elif fault == "missing_arm":
        del runs[1]["current"]
    elif fault == "extra_arm":
        meters[0]["private-sentinel"] = []
    elif fault == "missing_meter":
        rows.pop()
    elif fault == "reverse_rows":
        rows.reverse()
    elif fault == "duplicate":
        rows[1] = rows[0]
    elif fault == "extra_field":
        rows[0]["private-sentinel"] = 0
    elif fault == "missing_field":
        del rows[0]["matched"]
    elif fault == "events":
        runs[0]["veto"] = dict(reversed(runs[0]["veto"].items()))
    elif fault == "id":
        runs[1]["observe"][FIRST]["id"] = "different"
    elif fault == "latency":
        runs[0]["observe"][FIRST]["clips"][0]["shadow_ms"] = True
    with pytest.raises(experiment.Invalid, match=f"^screen_{code}$"):
        compare(cases, runs, meters)


def test_occupied_tempo_and_distinct_insertion_never_assign_a_shared_origin():
    cases, runs, meters = _bank((True, "tempo"))
    for run, log in zip(runs, meters, strict=True):
        for arm in ("observe", "veto"):
            e = run[arm][FIRST]
            e["clips"].append(_clip(HIT))
            e.update(detected=2, selected=2)
            log[arm][0].update(checked=1, published=1, matched=1, matched_published=1)
    result = _compare(cases, runs, meters)
    assert {"observe_occupied_probe", "veto_occupied_probe"} <= set(result["vetoes"])
    for group in result["passes"]:
        assert group["requests"]["observe"]["additional"] == 1
        assert group["requests"]["observe"]["attributed"] == 0
        assert group["requests"]["ba7"]["kept"] == 0


def test_meter_drift_without_delivery_never_invents_literal_agreement():
    cases, runs, meters = _bank((True, "late_hit"))
    meters[1]["veto"][0]["matched"] = 0
    result = _compare(cases, runs, meters)
    assert result["repeat"]["veto"] == dict(
        waves=1, inference=0, clips=0, counters=0, meter=1
    )
    assert result["vetoes"] == ["repeat_veto", "screen_changed"]
    for group in result["passes"]:
        assert group["requests"]["ba7"]["unobservable"] == 1
        assert not group["requests"]["ba7"]["removed"]


def test_preexisting_drops_are_neither_ignored_nor_charged_to_the_screen():
    cases, runs, meters = _bank((True, "miss"))
    for run in runs:
        for events in run.values():
            events[FIRST]["dropped"] += 1
    result = _compare(cases, runs, meters)
    assert not result["vetoes"]
    req = result["passes"][0]["requests"]
    assert req["observe"]["dropped"] == 1
    assert req["veto"]["dropped"] == 2 and req["ba7"]["removed"] == 1
    runs[1]["veto"][FIRST]["dropped"] = 1
    assert "veto_missing_drop" in _compare(cases, runs, meters)["vetoes"]
