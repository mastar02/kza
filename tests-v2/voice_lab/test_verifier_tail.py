"""WT456. Synthetic WT453 inventory and independent, ordered FT68 RPCs."""

from copy import deepcopy
import json
from uuid import UUID

import pytest

from experiment import Invalid
from hybrid_run import encode
import test_delivery_tail_probe as ft68
import test_verifier_clip as clips
import test_verifier_wire as wt
from verifier_tail import verify

inventory, sample = clips.inventory, clips.sample
matrix, campaign, source = wt.matrix, wt.campaign, wt.source


def _record(cases, positions, key, *, reverse=False, states=(1,)):
    reading = positions[key]["readings"]["base"]["forward"]
    clip = reading["clip"]
    panel = cases, {key: clip["entry"]}, {key: reading}, {key: clip["item"]}, None
    record = ft68._record(panel, key, states=states)
    record["elapsed_us"] = record["audio"]["frames"] * 80000 + 2200000
    if reverse:
        for p in record["commands"]:
            p["id"] = str(UUID(int=UUID(p["id"]).int + 1000))
            p["captured_ms"] += 15
            p["bound_ms"] += 4
            p["shadow_ms"] += 7
    return record


@pytest.fixture
def data(source):
    cases, positions, _ = deepcopy(source)
    return (
        cases,
        positions,
        dict(
            forward=[_record(cases, positions, k) for k in cases],
            reverse=[
                _record(cases, positions, k, reverse=True) for k in reversed(cases)
            ],
        ),
    )


def test_all_six_stamps_repeated_without_disclosing_inputs(data):
    original = deepcopy(data)
    rows, counts = verify(*data)
    cases, _, obs = data
    assert data == original and tuple(rows) == tuple(cases)
    assert json.loads(encode(rows)) == rows and json.loads(encode(counts)) == counts
    assert counts["synthetic_only"] is True
    for key in (
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
        "functional_success_measured",
        "historical_tail_replaced",
    ):
        assert counts[key] is False
    for key, c in cases.items():
        # In this WT455 fixture WLA2 inherited a different shadow on the
        # variant F04. Even identical new replies cannot erase the mismatch.
        drift = (c["goal"], c["cohort"]) == ("f04", "variant")
        assert rows[key]["eligible_quiet"] is not drift
        assert rows[key]["reasons"] == (["shadow_changed"] if drift else [])
        for cell in rows[key]["orders"].values():
            assert cell["exact"] is not drift and cell["probe"] == "quiet"
            assert cell["matches"] == (4 if drift else 6)
        assert c["text"] not in str(rows) and key not in str(counts)
    for p in obs["forward"][0]["commands"]:
        for field in ("id", "shadow_sha256", "pcm_sha256"):
            assert p[field] not in str(rows)
    groups = counts["groups"]
    assert groups["all"]["n"] == groups["all"]["quiet_both"] == 8
    assert groups["all"]["eligible_quiet"] == 7
    assert groups["all"]["reasons"] == {"shadow_changed": 1}
    for goal in ("f02", "f04"):
        assert counts["by_goal"][goal] == groups[goal]
        assert groups[goal]["n"] == 2
        assert groups[goal + "_references"]["eligible_quiet"] == 1
        assert groups[goal + "_variants"]["eligible_quiet"] == int(goal == "f02")
    assert groups["all"]["orders"]["reverse"]["rpc"]["quiet"] == 8


@pytest.fixture
def single(data):
    cases, positions, obs = data
    key = next(iter(cases))
    return (
        {key: cases[key]},
        {key: positions[key]},
        dict(forward=obs["forward"][:1], reverse=obs["reverse"][-1:]),
    )


def _one(single):
    rows, counts = verify(*single)
    (row,) = rows.values()
    assert counts["groups"]["all"]["eligible_quiet"] == int(row["eligible_quiet"])
    return row


@pytest.mark.parametrize(
    "states,verdict",
    [
        ((), "absent"),
        ((None,), "error"),
        ((0,), "unspecified"),
        ((2,), "continued"),
        ((1, 2), "multiple"),
    ],
)
def test_incomparable_publication_keeps_actual_states_and_all_rpcs(
    single, states, verdict
):
    cases, positions, obs = single
    rec = _record(cases, positions, next(iter(cases)), reverse=True, states=states)
    if len(states) > 1:
        rec["commands"][0]["started_us"] += 1  # Second receipt preceded first start.
    obs["reverse"] = [rec]
    row = _one(single)
    assert not row["eligible_quiet"] and not row["quiet_both"]
    assert row["reasons"] == sorted([verdict, "probe_changed"])
    witness = row["orders"]["reverse"]
    assert witness["probe"] == verdict and witness["commands"] == len(states)
    assert sum(witness["rpc"].values()) == len(states)
    assert witness["first_error"] == (14 if verdict == "error" else None)
    assert witness["delayed_poll"] is (verdict == "multiple")
    if verdict == "multiple":
        assert witness["first"] == "quiet"
        assert witness["rpc"]["quiet"] == witness["rpc"]["continued"] == 1


@pytest.mark.parametrize(
    "engine,order", [(a, o) for a in wt.PRIMARY for o in wt.ORDERS]
)
def test_single_historical_change_cannot_hide_behind_five_matches(
    single, engine, order
):
    _, positions, _ = single
    (pos,) = positions.values()
    pos["readings"][engine][order]["clip"]["item"]["rms"] = 0.125
    row = _one(single)
    assert row["quiet_both"] and not row["eligible_quiet"]
    assert row["reasons"] == ["rms_changed"]
    assert all(r["matches"] == 5 for r in row["orders"].values())


def test_same_pcm_drift_in_both_directions_is_not_stable(single):
    for records in single[2].values():
        records[0]["commands"][0]["pcm_sha256"] = "c" * 64
    row = _one(single)
    assert row["quiet_both"] and not row["stable"] and not row["eligible_quiet"]
    assert row["reasons"] == ["pcm_changed"]


def test_only_historical_unknown_or_quiet_can_qualify(single):
    (pos,) = single[1].values()
    item = pos["readings"]["wla2"]["reverse"]["clip"]["item"]
    for state in ("quiet", "unknown", "continued"):
        item["command_tail"] = state
        row = _one(single)
        assert row["stable"] and row["quiet_both"]
        assert row["eligible_quiet"] is (state != "continued")
        assert row["historical_continued"] is (state == "continued")
        assert item["command_tail"] == state


@pytest.mark.parametrize(
    "marker,field", [("ambiguous", "ambiguous"), ("leading_cut", "leading_speech_cut")]
)
def test_matching_veto_is_not_clearance(single, marker, field):
    _, positions, obs = single
    (pos,) = positions.values()
    for block in pos["readings"].values():
        for r in block.values():
            r["clip"]["entry"][marker] = r["clip"]["item"][field] = True
            if marker == "ambiguous":
                r["bits"]["ambiguous"] = True
    for records in obs.values():
        records[0]["commands"][0][field] = True
    row = _one(single)
    assert row["stable"] and row["quiet_both"] and row["quiet_without_warnings"]
    assert row["quiet_uncut"] is (marker != "leading_cut")
    assert row["quiet_unambiguous"] is (marker != "ambiguous")
    assert row["reasons"] == [marker] and not row["eligible_quiet"]


@pytest.mark.parametrize(
    "warning",
    [
        "incomplete_frames",
        "eof_timeout",
        "subscribers",
        "dropped",
        "missing_bound",
        "publication_mismatch",
        "playback_blocked",
    ],
)
def test_acoustic_warnings_have_an_independent_denominator(single, warning):
    rec = single[2]["reverse"][0]
    audio = rec["audio"]
    meter = audio["rooms"][0]
    if warning == "incomplete_frames":
        meter["observed"] -= 1
        meter["frames_complete"] = False
    elif warning == "eof_timeout":
        audio.update(eof_timeout=True, eof_wait_us=2_000_000)
    elif warning == "subscribers":
        audio["subscribers_at_stop"] = 0
    elif warning == "dropped":
        meter.update(detected=2, dropped=1)
    elif warning == "missing_bound":
        rec["commands"][0]["bound_ms"] = 0
    elif warning == "publication_mismatch":
        meter.update(detected=2, selected=2, published=2)
    else:
        meter["playback_blocked_frames"] = 1
    row = _one(single)
    assert row["quiet_both"] and row["quiet_unambiguous"]
    assert not row["quiet_without_warnings"] and not row["eligible_quiet"]
    assert row["orders"]["reverse"]["warnings"] == [warning]


@pytest.mark.parametrize(
    "fault",
    [
        "permutation",
        "order",
        "missing",
        "extra",
        "repeated",
        "recycled_id",
        "wrong_case",
        "model",
        "schema",
        "rpc",
        "counter",
        "phases",
        "unscheduled",
    ],
)
def test_bad_schedule_and_malformed_native_evidence_abort(data, fault):
    cases, positions, obs = data
    first = obs["forward"][0]
    if fault == "permutation":
        obs["reverse"].reverse()
    elif fault == "order":
        positions = dict(reversed(positions.items()))
    elif fault == "missing":
        obs["forward"].pop()
    elif fault == "extra":
        obs["other"] = []
    elif fault == "repeated":
        obs["forward"][1] = first
    elif fault == "recycled_id":
        obs["reverse"][-1]["commands"][0]["id"] = first["commands"][0]["id"]
    elif fault == "wrong_case":
        first["case"]["id"] = "private-canary"
    elif fault == "model":
        first["case"]["model"] = "turn_on"
    elif fault == "schema":
        first["schema"] = "other"
    elif fault == "rpc":
        first["commands"][0]["state"] = True
    elif fault == "counter":
        first["audio"]["rooms"][0]["published"] = True
    elif fault == "phases":
        first["commands"][0]["ended_us"] = 0
    elif fault == "unscheduled":
        first["text"] = "private-canary"
    with pytest.raises(Invalid) as exc:
        verify(cases, positions, obs)
    assert "private-canary" not in str(exc.value)


@pytest.mark.parametrize(
    "fault",
    [
        "request",
        "bit",
        "cut",
        "unknown",
        "scene",
        "dropped",
        "kind",
        "samples",
        "score",
    ],
)
def test_invalid_historical_bindings_abort(single, fault):
    cases, positions, _ = single
    (case,) = cases.values()
    (pos,) = positions.values()
    original = pos["readings"]["wla1"]["reverse"]
    item = original["clip"]["item"]
    if fault == "request":
        case["request"] = 1
    elif fault == "bit":
        original["bits"]["command"] = 1
    elif fault == "cut":
        item["leading_speech_cut"] = 0
    elif fault == "unknown":
        item["command_tail"] = "private-canary"
    elif fault == "scene":
        for block in pos["readings"].values():
            for r in block.values():
                r["condition"]["scene"] = "delayed"
    elif fault == "dropped":
        del pos["readings"]["wla1"]["reverse"]
    elif fault == "kind":
        item["kind"] = 5.0
    elif fault == "samples":
        item["samples"] = float(item["samples"])
    elif fault == "score":
        item["score"] = float("inf")
    with pytest.raises(Invalid) as exc:
        verify(*single)
    assert "private-canary" not in str(exc.value)


@pytest.mark.parametrize("label", ["missing", "not_required", "unknown"])
def test_unobserved_historical_quiet_stays_unobserved(single, label):
    (pos,) = single[1].values()
    item = pos["readings"]["wla2"]["forward"]["clip"]["item"]
    item["trace"]["tail"] = label
    item["command_tail"] = "unknown"
    assert _one(single)["eligible_quiet"]
    assert item["trace"]["tail"] == label and item["command_tail"] == "unknown"
    item["trace"]["tail"] = "continued"
    with pytest.raises(Invalid, match="wt456_historical_tail"):
        verify(*single)


@pytest.mark.parametrize(
    "state,code,stable",
    [(0, "unspecified", False), (2, "continued", True), (None, "error", False)],
)
def test_repetition_alone_never_supplies_quiet(single, state, code, stable):
    for records in single[2].values():
        records[0]["commands"][0].update(
            state=state, error=14 if state is None else None
        )
    row = _one(single)
    assert row["stable"] is stable
    assert row["reasons"] == [code] and not row["eligible_quiet"]


def test_empty_population_and_shared_interval_error_are_not_evidence(single):
    with pytest.raises(Invalid):
        verify({}, {}, dict(forward=[], reverse=[]))
    (pos,) = single[1].values()
    for block in pos["readings"].values():
        for reading in block.values():
            entry = reading["clip"]["entry"]
            entry["begin"] += 1
            entry["end"] += 1
    with pytest.raises(Invalid, match="wt456_interval"):
        verify(*single)


def test_wt453_native_trace_and_fresh_telemetry_are_separate(sample):
    args = sample(kind=5, earlier=True)
    _, case, _, _, baseline = args
    key = case["id"]
    clip = clips.extract(*args)
    del clip["pcm"]
    assert clip["item"]["trace"]["prior_publications"] == 1
    reading = dict(clip=clip, condition=baseline["condition"], bits=baseline["bits"])
    cases = {key: case}
    columns = {
        (case["cohort"], a, o): {key: deepcopy(reading)}
        for a in wt.PRIMARY
        for o in wt.ORDERS
    }
    (pos,), _ = wt.verifier_source._positions(cases, columns)
    positions = {key: pos}
    obs = {
        o: [_record(cases, positions, key, reverse=o == "reverse")] for o in wt.ORDERS
    }
    historical = encode(positions)
    assert _one((cases, positions, obs))["eligible_quiet"]
    obs["forward"][0]["commands"][0]["state"] = 2
    assert not _one((cases, positions, obs))["eligible_quiet"]
    assert encode(positions) == historical
