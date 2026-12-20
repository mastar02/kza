"""Fabricated VD54-G whole-wave slots and causal scores, without models."""

from dataclasses import replace

import numpy as np
import pytest

import causal_sweep as sweep
from causal_voice import FRAME as F
from experiment import Invalid
from hybrid_run import encode, sha
from voice_design_intervals import Inventory
from voice_design_matrix import cases


@pytest.fixture(scope="module")
def fixture():
    # The four literal requests exercise a clipped first interval, a complete
    # one, a premature split with a later complete interval, and no detection.
    hits = {
        82: range(14, 16),
        83: range(13, 17),
        162: (0, 1, 13, 14, 15, 16),
        40: range(82),  # control, 80-frame cap then a fresh hit
        41: range(10, 40),  # control, EOF during speech
    }
    catalog = cases()
    slots, scores, rows, keys, pcm = [], [], [], [], {}
    for i in range(240):
        case = catalog[i // 2]
        profile = ("near", "far")[i % 2]
        wave = key = vector = ref = whole = None
        marks = dict(
            status="truncated",
            native_status="truncated",
            profile=profile,
            wav=None,
            sha256=None,
        )
        if i // 2 not in (45, 72):
            n = 100 if i == 40 else 40
            wave = np.frombuffer(
                np.full(n * F, (i + 1) / 32768, "<f4").tobytes(), "<f4"
            )
            key = sha(wave)
            pcm[key] = wave
            marks.update(
                status="ok",
                native_status="ok",
                samples=wave.size,
                wav=f"forward-{i}",
                sha256=sha(bytes([i])),
                onset=F,
                end=20 * F,
                active_onset=10 * F + 640,
                active_end=18 * F + 640,
            )
            vector = tuple(0.5 if j in hits.get(i, ()) else 0.0 for j in range(n))
            ref = dict(
                native=[F, 20 * F], active=[marks["active_onset"], marks["active_end"]]
            )
            whole = dict(pcm_f32le_sha256=key)
        scores.append(vector)
        slots.append((case, "forward", profile, wave, marks))
        rows.append(
            dict(
                slot=i,
                status=marks["status"],
                wav_sha256=marks["sha256"],
                whole=whole,
                reference=ref,
            )
        )
        keys.append(key)
    for i, (case, _, profile, wave, marks) in enumerate(slots[:]):
        mirror = dict(marks, wav=None if wave is None else f"reverse-{i}")
        slots.append((case.copy(), "reverse", profile, wave, mirror))
        rows.append(dict(rows[i], slot=i + 240))
    proof = dict(
        schema="nexa-synthetic-vd54-intervals-v1",
        synthetic_only=True,
        repeats_match=True,
        variants_match=False,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        rows=rows,
    )
    # Even incompatible wake observations cannot change this whole-wave assay.
    views = dict(whole=keys * 2, a=keys * 2, b=[None] * 480)
    return Inventory(slots, ([{}] * 480, [None] * 480), pcm, views, proof), scores * 2


def test_presets_unique_denominators_and_first_vs_any_coverage(fixture):
    inv, scores = fixture
    report = sweep.report(inv, tuple(scores))
    rows = report["presets"]
    assert report["slots"] == 480 and report["readable_slots"] == 472
    assert (
        report["independent_validation"]
        is report["production_authorized_by_report"]
        is False
    )
    assert [(r["lead"], r["quiet_frames"], r["keep"]) for r in rows] == [
        (3, 6, 2),
        (6, 6, 2),
        (6, 10, 2),
        (6, 14, 2),
        (6, 18, 2),
        (6, 14, 4),
        (9, 14, 4),
        (6, 18, 4),
    ]
    for row in rows:
        assert row["all"]["scheduled"] == 240
        assert row["all"]["failed"] == 4
        assert row["off_local"]["scheduled"] == 24
        for name in ("request", "control"):
            group = row[name]
            assert group["scheduled"] == 120 and group["failed"] == 2
            assert (
                group["none"] + group["single"] + group["multiple"]
                == group["readable"]
                == 118
            )
    s = rows[0]["off_literal"]
    assert (s["scheduled"], s["none"], s["single"], s["multiple"], s["segments"]) == (
        4,
        1,
        2,
        1,
        4,
    )
    assert (s["first_complete"], s["any_complete"]) == (1, 2)
    assert (s["first_late_start"], s["first_early_end"], s["first_disjoint"]) == (
        1,
        2,
        1,
    )
    assert (
        s["first_missing_start"],
        s["first_missing_end"],
        s["first_missing_both"],
    ) == (
        2,
        2,
        2,
    )
    assert s["first_pcm_seconds"] == 1.6 and s["total_pcm_seconds"] == 2.32
    # The first confirmation clocks are frames 8, 22 and 23 versus 18.5.
    assert s["first_delay_ms"] == dict(n=3, p50=280, p95=360, p99=360)
    assert s["first_confirmed_complete_delay_ms"] == dict(
        n=1, p50=360, p95=360, p99=360
    )
    assert not any(k in encode(report) for k in (b"Nexa", b"forward-", b"active_end"))


def test_keep_moves_coverage_and_pcm_but_not_the_clock(fixture):
    rows = sweep.report(*fixture)["presets"]
    short, long, retain = (rows[i]["off_literal"] for i in (2, 3, 5))
    assert short["multiple"] == 1 and long["multiple"] == retain["multiple"] == 0
    assert long["first_complete"] == 2 and retain["first_complete"] == 3
    assert (
        long["first_delay_ms"]
        == retain["first_delay_ms"]
        == dict(n=3, p50=1000, p95=1000, p99=1000)
    )
    assert retain["first_pcm_seconds"] == pytest.approx(
        long["first_pcm_seconds"] + 3 * 0.16
    )
    assert rows[1]["off_literal"]["first_late_start"] == 0


def test_cap_and_eof_never_invent_a_confirmation_or_add_a_wait(fixture):
    controls = sweep.report(*fixture)["presets"][0]["control"]
    assert controls["first_uncertain"] == controls["uncertain_segments"] == 2
    assert controls["first_complete"] == 2 and controls["any_confirmed_complete"] == 0
    assert controls["segments"] == 3
    assert controls["first_confirmed_delay_ms"] == dict(
        n=0, p50=None, p95=None, p99=None
    )
    assert controls["first_delay_ms"] == dict(n=2, p50=1720, p95=4920, p99=4920)


def test_negative_delay_reports_a_premature_first_clip(fixture):
    inv, scores = fixture
    only = scores.copy()
    for i in (82, 83):
        only[i] = only[i + 240] = (0.0,) * 40
    group = sweep.report(inv, only)["presets"][0]["off_literal"]
    assert group["first_delay_ms"] == dict(n=1, p50=-840, p95=-840, p99=-840)
    assert group["first_complete"] == 0 and group["any_complete"] == 1


def test_invalid_or_unequal_scores_fail_even_below_threshold(fixture):
    inv, scores = fixture
    for i, bad in (
        (90, []),
        (0, None),
        (0, scores[0][:-1]),
        (240, [0.1] * 40),
        (240, [False] * 40),
        (240, [np.nan] * 40),
        (240, [1.1] * 40),
    ):
        altered = scores.copy()
        altered[i] = bad
        with pytest.raises(Invalid):
            sweep.report(inv, altered)
    with pytest.raises(Invalid):
        sweep.report(inv, scores[:-1])
    # Mixed precision must not hide a threshold crossing in the mirror.
    altered = scores.copy()
    altered[0] = [0.4999999999999] * 40
    altered[240] = np.full(40, 0.5, np.float32)
    with pytest.raises(Invalid):
        sweep.report(inv, altered)


def test_mirror_binding_and_reference_drift_fail(fixture):
    inv, scores = fixture
    for field, value in (
        ("active_end", 18 * F),
        ("active_onset", True),
        ("sha256", "0" * 64),
        ("samples", 1),
    ):
        slots = inv.slots.copy()
        slots[240] = (*slots[240][:4], dict(slots[240][4], **{field: value}))
        with pytest.raises(Invalid):
            sweep.report(replace(inv, slots=slots), scores)
    for k, v in ((0, inv.slots[2][0]), (3, inv.slots[1][3])):
        slots = inv.slots.copy()
        bad = list(slots[240])
        bad[k] = v
        slots[240] = tuple(bad)
        with pytest.raises(Invalid):
            sweep.report(replace(inv, slots=slots), scores)


def test_half_open_touching_edges_do_not_count_as_coverage():
    waves = {i: ((), 10 * F, 20 * F) for i in range(3)}
    clips = {
        0: ((0, 10 * F, True),),
        1: ((20 * F, 30 * F, True),),
        2: ((10 * F, 20 * F, True),),
    }
    group = sweep._group(set(waves), waves, clips, 4 * F)
    assert group["first_disjoint"] == group["first_missing_both"] == 2
    assert group["first_missing_start"] == group["first_missing_end"] == 2
    assert group["first_late_start"] == group["first_early_end"] == 1
    assert group["first_complete"] == 1
