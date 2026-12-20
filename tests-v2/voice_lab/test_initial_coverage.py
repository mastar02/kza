"""FT56-M. Fabricated active edges, frozen PCM and native-shaped events in RAM."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import initial_coverage as metric
from test_dual_phase_events import idle, publish
import voice_design_adapter as adapter
import voice_design_capture as capture
import voice_design_intervals as intervals
from voice_design_matrix import cases

F = 1280
# Signed start delay, end deficit, kind, prefix veto, tail.
_CLIPS = {
    0: (640, 320, 1, True, "quiet"),
    1: (1280, 0, 5, False, "quiet"),
    40: (1600, 0, 1, False, "continued"),
    41: (-640, 0, 1, False, "quiet"),
    82: (640, 0, 1, False, "quiet"),
    83: (320, 320, 1, False, "unknown"),
    162: (1600, 0, 1, False, "quiet"),
    163: (0, -320, 1, False, "quiet"),
}
_CHANGED = [40, 41, 82, 83, 162]


def _inventory(changes):
    slots, arms, pcm = [], ([], []), {}
    views = {k: [None] * 480 for k in intervals.VIEWS}
    catalog = cases()
    for i in range(240):
        case, profile = catalog[i // 2], ("near", "far")[i % 2]
        events = [None, None]
        wave = None
        marks = dict(
            profile=profile,
            wav=None,
            sha256=None,
            status="truncated",
            native_status="truncated",
        )
        if i // 2 not in (45, 72):
            level = (i + 1) / 32768
            wave = np.frombuffer(np.full(68 * F, level, dtype="<f4").tobytes(), "<f4")
            late, early, kind, cut, tail = _CLIPS.get(i, (0, 0, 1, False, "quiet"))
            marks.update(
                status="ok",
                native_status="ok",
                samples=wave.size,
                onset=30 * F,
                end=53 * F,
                active_onset=32 * F - late,
                active_end=48 * F + early,
                pcm_sha256=sha((wave * 32768).astype("<i2")),
                sha256=sha(b"synthetic-wav" + bytes([i])),
            )
            for j in (0, 1):
                event = idle(dict(marks, id=adapter.label(i)))
                if i in _CLIPS:
                    start = 31 if j and i in changes else 32
                    clip = publish(event, kind, first=start, last=48)
                    clip.update(leading_speech_cut=cut, command_tail=tail)
                    if i == 40:
                        publish(event, 5, first=49, last=67, tick=60)
                    for c in event["clips"]:
                        c["rms"] = level
                        if c["kind"] == 5:
                            c["shadow_ms"] += j
                elif i == 2:
                    event.update(detected=1, no_speech=1)
                event["max_wake_ms"] = event["trace"][0][2] = float(j + 1)
                events[j] = event
        slots.append((case, "forward", profile, wave, marks))
        for arm, event in zip(arms, events, strict=True):
            arm.append(event)
    slots.extend((c.copy(), "reverse", p, x, m.copy()) for c, _, p, x, m in slots[:])
    for arm in arms:
        for i, event in enumerate(arm[:]):
            arm.append(
                None if event is None else dict(event, id=adapter.label(i + 240))
            )
    # Real VD54-G proof and immutable input views with an in-memory WAV stand-in.
    rows = []
    with patch.object(intervals.stage, "locked") as locked:
        for i, slot in enumerate(slots):
            if slot[3] is not None:
                locked.return_value = (
                    bytes(44) + (slot[3] * 32768).astype("<i2").tobytes()
                )
            events = tuple(a[i] for a in arms)
            rows.append(intervals._row(Path("synthetic"), i, slot, events, pcm, views))
    proof = dict(
        rows=rows,
        schema="nexa-synthetic-vd54-intervals-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        physical_actions_measured=False,
        variants_match=not changes,
        repeats_match=True,
        files={k: sha(k.encode()) for k in capture.RUNS},
        views_sha256=sha(encode(views)),
    )
    return intervals.Inventory(slots, arms, pcm, views, proof)


@pytest.fixture(scope="module")
def inv():
    return _inventory(_CHANGED)


def test_only_first_clip_per_unique_position_with_half_open_activity(inv):
    before = sha(encode(inv.arms))
    out = metric.report(inv)
    assert sha(encode(inv.arms)) == before
    assert out["slots"] == 480 and out["readable_slots"] == 472
    assert out["changed_slots"] == _CHANGED + [i + 240 for i in _CHANGED]
    all_ = out["all"]
    assert all_["positions"] == _CHANGED
    assert (all_["scheduled"], all_["readable"], all_["failed"]) == (240, 236, 4)
    assert (all_["published"], all_["unpublished"], all_["undetected"]) == (8, 228, 227)
    assert (all_["first_command"], all_["first_multi_rate"], all_["multiple"]) == (
        7,
        1,
        1,
    )
    assert all_["changed"] == 5 and all_["changed_nonquiet"] == 2
    assert all_["nonquiet_positions"] == [40, 83]
    assert all_["detected_unpublished"] == 1
    assert all_["restored_samples"] == 3520
    assert all_["recovered_onset"] == 2 and all_["gained_complete"] == 1
    a, b = all_["a"], all_["b"]
    assert (a["late_40ms"], a["late_under_40ms"], a["early_end"], a["complete"]) == (
        5,
        1,
        2,
        2,
    )
    assert (b["late_40ms"], b["late_under_40ms"], b["early_end"], b["complete"]) == (
        2,
        2,
        2,
        3,
    )
    assert a["lost_end_samples"] == b["lost_end_samples"] == 640
    assert b["covered_samples"] - a["covered_samples"] == 3520
    assert a["start_offset_ms"]["p95"] == 100
    assert b["start_offset_ms"]["p95"] == 80
    assert a["original_leading_speech_cut"] == b["original_leading_speech_cut"] == 1
    for field in ("scheduled", "readable", "published", "changed", "restored_samples"):
        assert out["request"][field] + out["control"][field] == all_[field]
    assert out["off_local"]["scheduled"] == 24
    literal = out["off_literal"]
    assert literal["scheduled"] == 4 and literal["positions"] == [82, 83, 162]
    cells = {(c["start"], c["early_end"]): c for c in literal["by_initial"]}
    assert cells["late_40ms", False]["published"] == 2
    early = cells["late_under_40ms", True]
    assert early["recovered_onset"] == 1 and early["gained_complete"] == 0
    assert early["changed_nonquiet"] == 1
    assert early["initial_lost_samples"] == 320 and early["remaining_lost_samples"] == 0
    assert out["production_authorized_by_report"] is False
    assert not any(
        x in encode(out) for x in (b"synthetic-sentinel", b"Nexa", b"blind-", b"wav")
    )


def test_identical_geometry_with_different_timers_is_valid():
    result = metric.report(_inventory([]))
    assert result["changed_slots"] == []
    assert result["all"]["a"] == result["all"]["b"]


def test_empty_distances_and_fully_missed_activity_are_not_padded():
    empty = metric._geometry([], {})
    assert empty["start_offset_ms"] == dict(n=0, p50=None, p95=None, p99=None)
    missed = metric._geometry([0], {0: (3 * F, 6 * F, F, F + 320, False)})
    assert missed["lost_start_samples"] == 320 and missed["covered_samples"] == 0


@pytest.mark.parametrize("position", [0, 1])
def test_no_extra_frame_on_prefix_veto_or_secondary(position):
    with pytest.raises(Invalid, match="ft56m_prefix"):
        metric.report(_inventory([position]))


@pytest.mark.parametrize(
    "mutation",
    [
        "shorter",
        "two",
        "end",
        "second",
        "omit",
        "extra",
        "rms",
        "solo",
        "tail",
        "cut",
        "kind",
        "score",
        "shadow",
        "trace",
        "guard",
        "signed_zero",
    ],
)
def test_even_one_more_nonclock_change_is_a_drift(inv, mutation):
    a, b = (deepcopy(arm[40]) for arm in inv.arms)
    first, second = b["clips"]
    if mutation == "second":
        second["start"] -= F
    elif mutation == "omit":
        b["clips"].pop()
    elif mutation == "extra":
        b["clips"].append(second.copy())
    elif mutation == "shadow":
        second["shadow"] += "!"
    elif mutation in ("signed_zero", "trace"):
        b["trace"][1][0] = -0.0 if mutation == "signed_zero" else 0.001
    elif mutation == "guard":
        b["guard"] += 1
    else:
        first.update(
            {
                "shorter": dict(start=33 * F),
                "two": dict(start=30 * F),
                "end": dict(end=47 * F),
                "rms": dict(rms=first["rms"] + 1e-10),
                "solo": dict(solo=1),
                "tail": dict(command_tail="unknown"),
                "cut": dict(leading_speech_cut=True),
                "kind": dict(kind=5),
                "score": dict(score=first["score"] + 1e-10),
            }[mutation]
        )
    with pytest.raises(Invalid, match="ft56m_(drift|prefix)"):
        metric._extension(a, b)


@pytest.mark.parametrize(
    "part",
    [
        "repeat",
        "promotion",
        "variants",
        "order",
        "count",
        "alias",
        "geometry",
        "view",
        "mirror",
        "changed_marks",
        "changed_proof",
        "timer",
        "flag",
        "name",
        "extra",
    ],
)
def test_reject_broken_inventory_or_one_generation_drift(inv, part):
    slots, views, proof = inv.slots.copy(), deepcopy(inv.views), deepcopy(inv.proof)
    a, b = (arm.copy() for arm in inv.arms)
    b[40] = deepcopy(b[40])
    if part == "repeat":
        proof["repeats_match"] = 1
    elif part == "promotion":
        proof["production_authorized_by_report"] = True
    elif part == "variants":
        proof["variants_match"] = True
    elif part == "order":
        slots[0], slots[2] = slots[2], slots[0]
    elif part == "count":
        b.pop()
    elif part == "alias":
        b[40]["id"] = adapter.label(41)
    elif part == "geometry":
        slots[40] = (*slots[40][:4], dict(slots[40][4], active_onset=True))
    elif part == "view":
        views["b"][40] = views["a"][40]
        proof["views_sha256"] = sha(encode(views))
    elif part == "changed_marks":
        for j in (40, 280):
            slots[j] = (*slots[j][:4], dict(slots[j][4], active_onset=31 * F))
    elif part == "changed_proof":
        proof["rows"][40]["a"][1]["leading_speech_cut"] = True
    elif part == "mirror":
        b[280] = dict(b[280], guard=1)
    elif part == "timer":
        b[40]["clips"][1]["shadow_ms"] = True
    elif part == "flag":
        b[40]["clips"][0]["leading_speech_cut"] = 0
    elif part == "name":
        proof["files"]["a2"] = proof["files"]["a1"]
    else:
        b[40]["invented_vad"] = "private-sentinel"
    with pytest.raises(Invalid) as error:
        metric.report(replace(inv, slots=slots, views=views, arms=(a, b), proof=proof))
    assert "sentinel" not in str(error.value)
