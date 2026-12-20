"""SS98-C. Synthetic PCM and capture events only, all comparisons in memory."""

import builtins
from copy import deepcopy
import json

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import separation_cross as lab
from test_boundary_trace import _manifest
from test_dual_phase_events import F, idle, publish
import test_fresh_detection as fixtures

vd86 = fixtures.lab


def _trial(vd86):
    slots, events = vd86
    normalized = [(c, x, m) for c, m, x in slots]
    baseline = [events.get(i) for i in range(len(slots))]
    filtered = [x for c, x, m in normalized]
    measured = {
        i: dict(deepcopy(r), id=f"blind-ss98-{i:04d}") for i, r in events.items()
    }
    return normalized, deepcopy(baseline), filtered, measured


def _digest(x):
    return sha(to_wave((x * 32768).astype("<i2").tobytes()))


def _reset(measured, signals, i):
    row = idle(
        dict(id=lab.label(i), samples=len(signals[i]), sha256=_digest(signals[i]))
    )
    measured[i] = row
    return row


def _clip(row, x, kind=1, first=16, last=64):
    clip = publish(row, kind, first=first, last=last)
    region = x[first * F : last * F].astype("<f8")
    clip["rms"] = float(np.float32(np.sqrt((region @ region) / len(region))))
    return clip


def _check(slots, baseline, filtered, events, suite="vd86"):
    return lab.validated(suite, slots, baseline, filtered, *fixtures._streams(events))


def test_identity_all_profiles_passes_and_no_io(vd86, monkeypatch):
    slots, baseline, filtered, measured = _trial(vd86)
    before = encode(baseline)
    forward, reverse = fixtures._streams(measured)
    with monkeypatch.context() as m:
        m.setattr(
            builtins, "open", lambda *a, **kw: pytest.fail("unexpected file access")
        )
        rows, report = lab.validated(
            "vd86", slots, baseline, filtered, forward, reverse
        )
    assert encode(baseline) == before
    assert rows == [measured.get(i) for i in range(1536)]
    assert report["scheduled"] == 1536 and report["readable"] == 25
    assert report["synthetic_only"] and report["geometric_coverage_only"]
    assert not any(
        report[k]
        for k in (
            "asr_content_measured",
            "functional_success_measured",
            "physical_actions_measured",
            "production_authorized_by_report",
            "deadlines_observed",
        )
    )
    assert report["repeats_match"]
    a, b = (report["captures"][side] for side in ("forward", "reverse"))
    assert a["sha256"] == sha(forward) != b["sha256"] == sha(reverse)
    assert a["capture_content_sha256"] == b["capture_content_sha256"]
    g = report["groups"]
    for name, n in {
        "request": 768,
        "control": 768,
        "off_literal": 24,
        "off_variant": 96,
        "profile/near": 384,
        "profile/far": 384,
        "profile/overlap": 384,
        "profile/music": 384,
        "profile/overlap/request": 192,
        "split/design": 512,
        "split/evaluation": 1024,
        "cohort/reference": 288,
        "cohort/variant": 480,
    }.items():
        assert (
            g[name]["scheduled"]
            == n
            == g[name]["readable"] + len(g[name]["missing_positions"])
        )
    assert report["unavailable"]["background_unavailable"] == [6, 14, 18, 62]
    all_rows = g["all"]
    assert all_rows["paired_publications"] == 6
    assert all_rows["totals"]["before"]["publications"] == 7
    assert all_rows["totals"]["before"] == all_rows["totals"]["after"]
    assert all(not x for x in all_rows["changes"].values())
    flags = all_rows["transitions"]
    for name, n in (
        ("published", 6),
        ("multiple", 1),
        ("first_secondary", 2),
        ("first_cut", 1),
        ("first_continued", 1),
        ("first_tail_unknown", 1),
        ("any_cut", 2),
    ):
        assert flags[name] == dict(
            before=n, after=n, gained=0, lost=0, gained_positions=[], lost_positions=[]
        )
    assert "first_active" in flags
    payload = encode(report)
    assert not any(
        k in payload for k in (b"synthetic-sentinel", b"blind-", b"vd86-v", b'"text"')
    )


def test_gains_losses_and_control_exposure_are_never_netted(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    _reset(events, filtered, 4)
    for i in (7, 640):
        _clip(_reset(events, filtered, i), filtered[i])
    events[4 * 129].update(dropped=1, selected=1, no_speech=0)
    _, report = _check(slots, baseline, filtered, events)
    group = report["groups"]
    off = group["off_literal"]["transitions"]
    assert off["published"]["gained_positions"] == [7]
    assert off["published"]["lost_positions"] == [4]
    assert off["first_full_primary_solo_quiet_uncut"]["gained_positions"] == [7]
    assert off["first_full_primary_solo_quiet_uncut"]["lost_positions"] == [4]
    assert off["single_full_primary_solo_quiet_uncut"]["lost_positions"] == []
    assert off["multiple"]["lost_positions"] == [4]
    assert off["dropped"]["gained_positions"] == [4 * 129]
    assert off["no_speech"]["lost_positions"] == [4 * 129]
    assert group["control"]["transitions"]["published"]["gained_positions"] == [640]
    changes = group["all"]["changes"]
    assert changes["new_publication"] == [7, 640]
    assert changes["new_control_publication"] == [640]
    assert changes["lost_publication"] == [4]


def test_changed_input_inside_or_outside_clip_and_metadata(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    for i, pos in ((4, 32 * F), (5, 0)):
        x = filtered[i] = filtered[i].copy()
        assert x[pos] != 0
        x[pos] *= -1
        events[i]["sha256"] = _digest(x)
    events[60]["clips"][0]["command_tail"] = "unknown"
    events[643]["clips"][0]["shadow"] = "private-synthetic"
    _, result = _check(slots, baseline, filtered, events)
    changes = result["groups"]["all"]["changes"]
    assert changes["wave_changed"] == [4, 5]
    assert changes["paired_first_pcm_changed"] == [4]
    assert changes["paired_first_bounds_changed"] == []
    assert changes["clip_metadata_changed"] == [60, 643]
    assert changes["clips_changed"] == changes["first_clip_changed"] == [4, 60, 643]
    assert b"private-synthetic" not in encode(result)


@pytest.mark.parametrize(
    "change", ["cut", "solo", "unknown", "continued", "secondary", "early", "late"]
)
def test_first_geometry_and_tail_are_independent(vd86, change):
    slots, baseline, filtered, events = _trial(vd86)
    i = 60
    row = _reset(events, filtered, i)
    c = _clip(
        row,
        filtered[i],
        kind=5 if change == "secondary" else 1,
        first=32 if change == "late" else 16,
        last=41 if change == "early" else 64,
    )
    if change == "cut":
        c["leading_speech_cut"] = True
    if change == "solo":
        c["solo"] = False
    if change in ("unknown", "continued"):
        c["command_tail"] = change
    _, out = _check(slots, baseline, filtered, events)
    flags = out["groups"]["all"]["transitions"]
    assert flags["first_full_primary_solo_quiet_uncut"]["lost_positions"] == [i]
    assert flags["first_full"]["lost_positions"] == (
        [i] if change in ("early", "late") else []
    )


@pytest.mark.parametrize(
    "change",
    [
        "dtype",
        "shape",
        "negative_zero",
        "fraction",
        "nan",
        "too_loud",
        "missing",
        "fill_hole",
        "baseline_hole",
        "baseline_absent",
        "baseline_alias",
        "baseline_rms",
        "wave",
        "slot",
        "profile",
        "bounds",
        "partner",
    ],
)
def test_inputs_are_rebound_before_accepting_receipts(vd86, change):
    slots, baseline, filtered, events = _trial(vd86)
    x = filtered[4] = filtered[4].copy()
    if change == "dtype":
        filtered[4] = x.astype("<f8")
    elif change == "shape":
        filtered[4] = x.reshape(-1, F)
    elif change in ("negative_zero", "fraction", "nan", "too_loud"):
        x[0] = {
            "negative_zero": -0.0,
            "fraction": 0.5 / 32768,
            "nan": np.nan,
            "too_loud": 1.0,
        }[change]
    elif change == "missing":
        filtered[4] = None
    elif change == "fill_hole":
        filtered[0] = x
    elif change == "baseline_hole":
        baseline[0] = baseline[4]
    elif change == "baseline_absent":
        baseline[4] = None
    elif change == "baseline_alias":
        baseline[4]["id"] = events[4]["id"]
    elif change == "baseline_rms":
        baseline[4]["clips"][0]["rms"] = 0.0
    elif change == "wave":
        x[0] = 0.25
    elif change == "slot":
        slots[4], slots[5] = slots[5], slots[4]
    else:
        c, pcm, m = slots[4]
        damaged = {
            "profile": dict(profile="music"),
            "bounds": dict(active_onset=m["onset"] - 1),
            "partner": dict(background_id="wrong"),
        }[change]
        slots[4] = (c, pcm, dict(m, **damaged))
    with pytest.raises(Invalid):
        _check(slots, baseline, filtered, events)


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "count",
        "extra",
        "duplicate",
        "lf",
        "crlf",
        "alias",
        "pin",
        "shape",
        "rms",
        "timer",
        "nan",
        "drift",
        "second",
        "tail",
        "cut",
        "unpublished",
    ],
)
def test_reverse_must_match_even_on_idle_frames_and_later_clips(vd86, change):
    slots, baseline, filtered, events = _trial(vd86)
    forward, reverse = fixtures._streams(events)
    rows = [json.loads(x) for x in reverse.splitlines()]
    by_key = {r["id"]: r for r in rows}
    row = by_key[lab.label(4)]
    if change == "order":
        rows.reverse()
    elif change == "count":
        rows.pop()
    elif change == "extra":
        rows.append(row)
    elif change == "alias":
        row["id"] = baseline[4]["id"]
    elif change == "pin":
        row["sha256"] = "9" * 64
    elif change == "shape":
        row["trace"].pop()
    elif change == "rms":
        row["clips"][0]["rms"] = 1.0
    elif change == "timer":
        row["clips"][0]["shadow_ms"] = 1
    elif change == "drift":
        row["trace"][5][0] = 0.2
    elif change == "second":
        row["clips"][1]["shadow"] = "changed"
    elif change == "tail":
        row["clips"][0]["command_tail"] = "continued"
    elif change == "cut":
        row["clips"][0]["leading_speech_cut"] = True
    elif change == "unpublished":
        by_key[lab.label(7)]["guard"] += 1
    reverse = b"".join(map(encode, rows))
    if change == "lf":
        reverse = reverse[:-1]
    if change == "crlf":
        reverse = reverse.replace(b"\n", b"\r\n")
    if change == "duplicate":
        reverse = reverse.replace(b'{"clips"', b'{"id":"duplicate","clips"', 1)
    if change == "nan":
        reverse = reverse.replace(b'"peak":', b'"extra":NaN,"peak":', 1)
    with pytest.raises(Invalid):
        lab.validated("vd86", slots, baseline, filtered, forward, reverse)


def test_an_empty_vd86_schedule_has_no_parity_or_deliveries():
    slots = [(c, x, m) for c, m, x in fixtures._slots({})]
    missing = [None] * len(slots)
    rows, out = lab.validated("vd86", slots, missing, missing, b"", b"")
    assert rows == missing
    assert out["repeats_match"] is None and out["readable"] == 0
    assert out["groups"]["request"]["missing_positions"]
    assert not out["groups"]["request"]["transitions"]
    with pytest.raises(Invalid):
        lab.validated("vd86", slots, missing, missing, b"\n", b"")


def test_vd86_nominal_mark_can_be_partial_while_active_mark_is_whole(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    i = 60
    m = slots[i][2]
    assert m["active_end"] <= 42 * F < m["end"]
    _clip(_reset(events, filtered, i), filtered[i], last=42)
    _, result = _check(slots, baseline, filtered, events)
    g = result["groups"]["all"]
    assert g["transitions"]["first_full"]["lost_positions"] == [i]
    assert g["transitions"]["first_active"]["lost_positions"] == []
    assert g["transitions"]["first_active_primary_solo_quiet_uncut"]["lost"] == 0
    assert g["changes"]["paired_first_bounds_changed"] == [i]


def test_vd86_second_clip_pcm_difference_does_not_change_first(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    i = 4
    x = filtered[i] = filtered[i].copy()
    c = events[i]["clips"][1]
    region = x[c["start"] : c["end"]]
    k = np.abs(region).argmax()
    assert region[k] != 0
    region[k] *= -1
    events[i]["sha256"] = _digest(x)
    _, result = _check(slots, baseline, filtered, events)
    changes = result["groups"]["all"]["changes"]
    assert changes["clips_changed"] == [i]
    assert changes["clip_metadata_changed"] == changes["first_clip_changed"] == []


@pytest.fixture(scope="module")
def ba1():
    # Keep the recipe, order, identities and 1204 annotations. Use a local
    # matrix pin for these short artificial PCM buffers and their WAV hashes.
    templates = [r for split in lab.inputs.fj.SPLITS for r in _manifest(split)]
    pcm = []
    for i, m in enumerate(templates):
        n = (64 if i in (2, 3, 8, 628) else 1) * F
        x = np.full(n, (i + 1) / 32768, dtype="<f4")
        x.setflags(write=False)
        m.update(
            samples=n,
            sha256=_digest(x),
            onset=20 * F if n > F else 0,
            end=40 * F if n > F else F,
        )
        pcm.append(x)
    cases, info = lab.inputs.fj._matrix(templates)
    slots = [(c, x, c) for c, x in zip(cases.values(), pcm, strict=True)]
    baseline = [idle(c) for c in cases.values()]
    _clip(baseline[2], pcm[2])
    events = {i: dict(deepcopy(e), id=lab.label(i)) for i, e in enumerate(baseline)}
    _reset(events, pcm, 2)
    _clip(events[3], pcm[3])
    _clip(events[8], pcm[8], kind=5)
    _clip(events[628], pcm[628])
    return slots, baseline, pcm, events, info["matrix_sha256"]


def test_ba1_profiles_anchors_controls_and_publications(ba1, monkeypatch):
    slots, baseline, filtered, events, matrix = ba1
    monkeypatch.setattr(lab.inputs, "MATRIX", matrix)
    rows, report = _check(slots, baseline, filtered, events, "ba1")
    assert rows == list(events.values())
    assert report["matrix_sha256"] == matrix
    assert report["scheduled"] == report["readable"] == 1204
    assert report["unavailable"] == {}
    g = report["groups"]
    for name, n in {
        "request": 222,
        "control": 982,
        "cohort/reference": 80,
        "cohort/variant": 142,
        "off_literal": 6,
        "off_variant": 22,
        "split/tune": 348,
        "split/holdout": 280,
        "split/guard": 576,
        "profile/near": 388,
        "profile/far": 388,
        "profile/pause": 214,
        "profile/overlap": 214,
    }.items():
        assert g[name]["scheduled"] == g[name]["readable"] == n
    flags = g["all"]["transitions"]
    assert "first_active" not in flags
    assert flags["primary_crossing"]["gained_positions"] == [3, 628]
    assert flags["secondary_crossing"]["gained_positions"] == [8]
    assert flags["first_at_eof"]["lost_positions"] == [2]
    assert flags["detected"]["after"] == flags["published"]["after"] == 3
    assert g["off_literal"]["transitions"][
        "first_full_primary_solo_quiet_uncut"
    ] == dict(
        before=1, after=1, gained=1, lost=1, gained_positions=[3], lost_positions=[2]
    )
    assert g["off_variant"]["transitions"]["first_secondary"]["gained_positions"] == [8]
    assert g["control"]["changes"]["new_control_publication"] == [628]
    assert all(x not in encode(report) for x in (b"tune-", b"blind-", b'"text"'))


@pytest.mark.parametrize(
    "change",
    ["suite", "size", "seal", "marks", "cohort", "order", "hole", "signal", "missing"],
)
def test_ba1_binds_original_labels_wave_and_schedule(ba1, monkeypatch, change):
    slots, baseline, filtered, events, matrix = ba1
    slots, baseline, filtered = list(slots), list(baseline), list(filtered)
    if change != "seal":
        monkeypatch.setattr(lab.inputs, "MATRIX", matrix)
    c, x, m = slots[0]
    if change == "size":
        slots.pop()
    elif change == "marks":
        slots[0] = (c, x, dict(m, active_onset=m["onset"]))
    elif change == "cohort":
        forged = dict(c, cohort="control")
        slots[0] = (forged, x, forged)
    elif change == "order":
        slots[0], slots[1] = slots[1], slots[0]
    elif change == "hole":
        slots[0] = (c, None, m)
        baseline[0] = filtered[0] = None
    elif change == "signal":
        slots[0] = (c, -x, m)
    elif change == "missing":
        filtered[0] = None
    with pytest.raises(Invalid):
        _check(
            slots, baseline, filtered, events, "vd54" if change == "suite" else "ba1"
        )


def test_cap_shape_is_not_a_timeout_or_evidence_of_a_quiet_tail(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    i = 60
    clip = _clip(_reset(events, filtered, i), filtered[i])
    clip["end"] = clip["start"] + 21 * F + 5 * 16000
    x = filtered[i][clip["start"] : clip["end"]].astype("<f8")
    clip.update(
        rms=float(np.float32(np.sqrt((x @ x) / len(x)))), command_tail="unknown"
    )
    _, report = _check(slots, baseline, filtered, events)
    flags = report["groups"]["all"]["transitions"]
    assert flags["first_cap_shape"]["gained_positions"] == [i]
    assert flags["first_at_eof"]["gained_positions"] == []
    assert flags["first_primary_solo"]["lost_positions"] == []
    assert flags["first_primary_solo_quiet_uncut"]["lost_positions"] == [i]
    assert not report["deadlines_observed"]
    clip["end"] -= 1
    with pytest.raises(Invalid):
        _check(slots, baseline, filtered, events)


def test_reject_oversized_stream_before_parsing(vd86, monkeypatch):
    slots, baseline, filtered, events = _trial(vd86)
    a, b = fixtures._streams(events)
    monkeypatch.setattr(lab, "LIMIT", len(a) - 1)
    monkeypatch.setattr(
        lab.store, "record", lambda *args: pytest.fail("parsed oversized input")
    )
    with pytest.raises(Invalid):
        lab.validated("vd86", slots, baseline, filtered, a, b)


def test_exact_pcm16_extremes_and_valid_clock_drift(vd86):
    slots, baseline, filtered, events = _trial(vd86)
    x = filtered[7] = filtered[7].copy()
    x[:2] = [-1.0, 32767 / 32768]
    events[7]["sha256"] = _digest(x)
    events[5]["clips"][0]["shadow_ms"] += 7
    _, result = _check(slots, baseline, filtered, events)
    changes = result["groups"]["all"]["changes"]
    assert changes["wave_changed"] == [7]
    assert changes["clips_changed"] == []
