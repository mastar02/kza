"""FT85-M. Native-shaped ABBA streams and synthetic signed PCM in memory."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_geometry as metric
from test_dual_phase_events import idle, publish
import voice_design_capture as capture

F = 1280
A, END = 24 * F, 44 * F


def _fixture(*specs):
    slots, runs = [], {k: [] for k in ("af", "bf", "br", "ar")}
    for i, spec in enumerate(specs):
        off = spec.get("request", True)
        case = dict(
            id=f"fictional-script-{i // 2}",
            split=spec.get("split", "evaluation"),
            request=off,
            goal="f02" if off else None,
            expected="off" if off else "none",
            cohort=spec.get("cohort", "reference") if off else "control",
            text="NEVER PRINT THIS",
        )
        if spec.get("missing"):
            slots.append((case, None, None))
            for rows in runs.values():
                rows.append(None)
            continue
        # Exact S16, with one non-periodic sign transition and constant RMS.
        pcm = np.full(80 * F, 0.125, dtype="<f4")
        pcm[A + 4 + i :] *= -1
        marks = dict(
            onset=spec.get("onset", A),
            end=spec.get("end", END),
            samples=pcm.size,
            sha256=sha(b"synthetic" + bytes([i])),
            pcm_sha256=sha((pcm * 32768).astype("<i2")),
        )
        slots.append((case, pcm, marks))
        for clock, (key, rows) in enumerate(runs.items(), 1):
            event = idle(dict(marks, id=f"adapter-{i}"))
            event["max_wake_ms"] = event["trace"][0][2] = float(clock)
            if not spec.get("idle"):
                extra = spec.get("extra", 0) if key.startswith("b") else 0
                clip = publish(
                    event, spec.get("kind", 1), first=24 - extra, last=44, tick=39
                )
                clip["leading_speech_cut"] = spec.get("cut", False)
                clip["command_tail"] = spec.get("tail", "quiet")
                if spec.get("second"):
                    publish(event, 5, first=48, last=72, tick=66)
                for c in event["clips"]:
                    if c["kind"] == 5:
                        c["shadow_ms"] += clock
                    capture._clip_pcm(pcm, c)
            capture.native._capture({event["id"]: marks}, [event])
            rows.append(event)
    return slots, runs


def test_once_per_position_geometry_and_unavailable_slots_are_not_votes():
    slots, runs = _fixture(
        dict(onset=A - 960, extra=1, split="holdout", cohort="variant"),
        dict(
            onset=A - 2240,
            end=END + 300,
            extra=2,
            second=True,
            cut=True,
            tail="continued",
        ),
        dict(onset=A - 3841, extra=3, request=False, split="guard"),
        dict(onset=A + 1, extra=3, request=False),
        dict(kind=5, tail="unknown"),
        dict(idle=True),
        dict(missing=True),
    )
    before = encode(runs)
    result = metric.report(slots, runs)
    assert before == encode(runs)
    assert result["slots"] == 7 and result["changed_slots"] == [0, 1, 2, 3]
    assert result["repeats_match"] and not result["production_authorized_by_report"]
    groups = result["groups"]
    g = groups["all"]
    assert (g["scheduled"], g["readable"], g["unavailable"], g["unpublished"]) == (
        7,
        6,
        1,
        1,
    )
    assert (
        g["published"],
        g["first_command"],
        g["first_multi_rate"],
        g["multiple"],
    ) == (5, 4, 1, 1)
    assert (g["cut"], g["nonquiet"], g["changed"]) == (1, 2, 4)
    assert g["added_frames"] == {"1": 1, "2": 1, "3": 2}
    assert g["added_samples"] == 9 * F
    assert g["restored_samples"] == 960 + 2240 + 3840
    assert g["outside_marks_samples"] == 9 * F - g["restored_samples"]
    assert g["restored_positions"] == [0, 1, 2]
    assert (g["recovered_onset"], g["gained_complete"], g["lost_complete"]) == (2, 1, 0)
    assert g["changed_positions"] == [0, 1, 2, 3]
    assert g["recovered_onset_positions"] == [0, 1]
    assert g["gained_complete_positions"] == [0]
    assert g["lost_complete_positions"] == []
    assert g["a"]["lost_start_samples"] == 7041
    assert g["b"]["lost_start_samples"] == 1
    assert g["a"]["lost_end_samples"] == g["b"]["lost_end_samples"] == 300
    for arm in ("a", "b"):
        m = g[arm]
        assert (
            m["covered_samples"] + m["lost_start_samples"] + m["lost_end_samples"]
            == m["marked_samples"]
        )
    assert groups["request/uncut"]["gained_complete_positions"] == [0]
    assert groups["request/cut"]["restored_positions"] == [1]
    assert groups["control"]["restored_positions"] == [2]
    assert groups["control/uncut"]["changed"] == 2
    assert groups["f02/holdout"]["scheduled"] == 1
    assert groups["off_literal/evaluation"]["published"] == 2
    assert groups["off_literal"]["gained_complete"] == 0
    assert groups["uncut"]["scheduled"] == 4
    for secret in (
        b"adapter-",
        b"fictional-script",
        b"NEVER PRINT",
        b"synthetic-sentinel",
        b"shadow_ms",
    ):
        assert secret not in encode(result)


@pytest.mark.parametrize("ms", [60, 140, 160, 220, 240])
def test_exact_native_sample_edges_including_ties(ms):
    slots, runs = _fixture(dict(onset=A - ms * 16, extra=3))
    g = metric.report(slots, runs)["groups"]["request"]
    assert g["a"]["late"] == g["b"]["complete"] == g["recovered_onset"] == 1
    assert g["restored_samples"] == 16 * ms
    assert g["outside_marks_samples"] == 3840 - 16 * ms


@pytest.mark.parametrize(
    "left,right,gain",
    [
        (A - 2 * F, A - F, 0),
        (A - F, A, F),
        (A - F - 1, A - F + 1, 1),
        (A, A + 1, 0),
        (END, END + 1, 0),
        (END - 1, END + 1, 0),
    ],
)
def test_intersections_saturate_at_both_reference_edges(left, right, gain):
    slots, runs = _fixture(dict(onset=left, end=right, extra=1))
    g = metric.report(slots, runs)["groups"]["all"]
    assert g["restored_samples"] == gain
    assert g["outside_marks_samples"] == F - gain
    assert g["b"]["covered_samples"] <= right - left


def test_primary_and_markers_do_not_depend_on_truth_labels_or_other_clips():
    slots, runs = _fixture(dict(extra=3, second=True, onset=48 * F, end=60 * F))
    g = metric.report(slots, runs)["groups"]["all"]
    assert g["b"]["disjoint"] == 1 and g["b"]["complete"] == 0
    assert g["restored_samples"] == 0
    for key in runs:
        runs[key][0]["clips"][0]["leading_speech_cut"] = True
    assert metric.report(slots, runs)["groups"]["cut"]["changed"] == 1


@pytest.mark.parametrize("arm,code", [("ar", "aa"), ("br", "bb")])
def test_reverse_drift_cannot_be_undone_as_a_permitted_edit(arm, code):
    slots, runs = _fixture(dict(extra=2))
    runs[arm][0]["clips"][0]["start"] -= F
    with pytest.raises(Invalid, match=f"^ft85m_{code}_start$"):
        metric.report(slots, runs)


@pytest.mark.parametrize(
    "field,value,index",
    [
        ("end", END - F, 0),
        ("start", 47 * F, 1),
        ("score", 0.8, 0),
        ("leading_speech_cut", True, 0),
        ("leading_speech_cut", True, 1),
        ("rms", 0.2, 0),
        ("solo", False, 0),
        ("command_tail", "unknown", 0),
        ("kind", 5, 0),
        ("shadow", "another synthetic reply", 1),
    ],
)
def test_ab_cannot_hide_a_second_edit_under_extension(field, value, index):
    slots, runs = _fixture(dict(extra=2, second=True))
    for arm in ("bf", "br"):
        runs[arm][0]["clips"][index][field] = value
    with pytest.raises(Invalid, match=f"^ft85m_ab_{field}$"):
        metric.report(slots, runs)


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda e: e["clips"].pop(), "publications"),
        (
            lambda e: e["clips"][0].update(leading_speech_cut=False),
            "leading_speech_cut",
        ),
        (lambda e: e.update(sha256="8" * 64), "sha256"),
        (lambda e: e.update(peak=0.99), "peak"),
        (lambda e: e.update(guard=2), "counters"),
        (lambda e: e["trace"][3].__setitem__(0, -0.0), "trace"),
    ],
)
def test_ab_failure_reasons_are_closed_and_specific(change, reason):
    slots, runs = _fixture(dict(extra=1, second=True, cut=True))
    for arm in ("bf", "br"):
        change(runs[arm][0])
    with pytest.raises(Invalid, match=f"^ft85m_ab_{reason}$"):
        metric.report(slots, runs)


@pytest.mark.parametrize(
    "kind,extra,reason", [(5, 1, "ineligible"), (1, -1, "prefix"), (1, 4, "prefix")]
)
def test_only_a_first_primary_may_gain_one_to_three_frames(kind, extra, reason):
    slots, runs = _fixture(dict(kind=kind, extra=extra))
    with pytest.raises(Invalid, match=f"^ft85m_{reason}$"):
        metric.report(slots, runs)


def test_grid_shape_and_alias_identity_cannot_shift():
    slots, runs = _fixture({}, dict(idle=True), dict(missing=True))
    for variant in (
        dict(reversed(runs.items())),
        dict(runs, af=runs["af"][:-1]),
        dict(runs, c=[]),
    ):
        with pytest.raises(Invalid, match="^ft85m_grid$"):
            metric.report(slots, variant)
    for mutate, reason in (
        (lambda r: r["ar"][0].update(id="other"), "alias"),
        (lambda r: r["ar"].__setitem__(1, None), "missing"),
        (lambda r: r["ar"].__setitem__(2, r["af"][0]), "unavailable"),
        (lambda r: r["ar"][0]["trace"][0].append(42), "event"),
        (lambda r: r["ar"][0]["clips"][0].update(start=True), "clip"),
        (lambda r: r["ar"][0]["clips"][0].update(start=A + 1), "clip"),
    ):
        variant = deepcopy(runs)
        mutate(variant)
        with pytest.raises(Invalid, match=f"^ft85m_{reason}$"):
            metric.report(slots, variant)
    for rows in runs.values():
        rows[1]["id"] = rows[0]["id"]
    with pytest.raises(Invalid, match="^ft85m_alias$"):
        metric.report(slots, runs)


def test_bad_reference_pcm_substitution_and_unavailable_ghost_marks():
    slots, runs = _fixture({})
    case, pcm, m = slots[0]
    for marks in (
        dict(m, onset=True),
        dict(m, end=m["onset"]),
        dict(m, end=pcm.size + 1),
    ):
        with pytest.raises(Invalid, match="^ft85m_marks$"):
            metric.report([(case, pcm, marks)], runs)
    changed = pcm.copy()
    changed[100] = 0
    with pytest.raises(Invalid, match="^ft85m_pcm$"):
        metric.report([(case, changed, m)], runs)
    changed[100] = 0.1
    with pytest.raises(Invalid, match="^not_pcm16$"):
        metric.report([(case, changed, m)], runs)
    with pytest.raises(Invalid, match="^ft85m_unavailable$"):
        metric.report([(case, None, m)], {k: [None] for k in runs})


def test_minimal_mark_contract_handles_changed_background_and_missing_reference():
    slots, runs = _fixture(dict(extra=2, split="tune"), dict(missing=True))
    case, pcm, _ = slots[0]
    # Only the reference interval is required when PCM was bound by the caller.
    slots[0] = case, pcm, dict(onset=A, end=END)
    group = metric.report(slots, runs)["groups"]["request"]
    assert group["changed_positions"] == [0]
    assert group["restored_positions"] == group["recovered_onset_positions"] == []
    assert group["a"] == group["b"] and group["outside_marks_samples"] == 2 * F


@pytest.mark.parametrize("arm,code", [("ar", "aa"), ("br", "bb")])
def test_idle_trace_is_not_exempt_from_replica_check(arm, code):
    slots, runs = _fixture(dict(idle=True))
    runs[arm][0]["trace"][0][1] = -0.0
    with pytest.raises(Invalid, match=f"^ft85m_{code}_trace$"):
        metric.report(slots, runs)
