"""LP5-S. Generated mono samples and a stateful Silero double, no model or files."""

from itertools import product
from math import sqrt
from pathlib import Path
import struct
from typing import get_args

import numpy as np
import pytest

from experiment import Invalid
from function_journey_types import Control
from hybrid_run import encode
import late_prefix_screen as lp

F = 1280


def _levels(first=9, n=25):
    v = np.full(n, 0.01, dtype="<f4")
    r = np.full(n, 0.001, dtype="<f4")
    v[first:] = 0.9
    r[first:] = 0.02
    return v, r


def test_exact_s16_rms_context_pending_and_cold_reset():
    # Odd frame counts leave 256 pending samples. Every signed integer and
    # the two pairs surrounding the nominal RMS boundaries occur here.
    raw = np.concatenate(
        [
            np.resize(np.arange(-32768, 32768, dtype="<i2"), 52 * F),
            np.repeat(np.array([0, 131, 132, 196, 197], dtype="<i2"), F),
        ]
    )
    pcm = raw.astype("<f4") / np.float32(32768)

    class Model:
        calls = 0

        def run(self, outputs, data):
            assert outputs == ["output", "stateN"] and data["sr"].item() == 16000
            i = self.calls
            assert np.all(data["state"] == i)
            start = i * 512
            expected = (
                pcm[start - 64 : start + 512] if i else np.r_[np.zeros(64), pcm[:512]]
            )
            np.testing.assert_array_equal(data["input"][0], expected)
            self.calls += 1
            # The first high block straddles frames 0 and 1. It belongs to 1.
            return np.array([[float(i == 2)]], dtype=np.float32), data["state"] + 1

    model = Model()
    for _ in range(2):
        model.calls = 0
        vad, rms = lp._trace(model, pcm)
        assert model.calls == len(pcm) // 512
        assert np.flatnonzero(vad).tolist() == [1]
        expected = b"".join(
            struct.pack("<f", sqrt(sum(float(x) ** 2 for x in chunk) / F))
            for chunk in pcm.reshape(-1, F)
        )
        assert rms.tobytes() == expected
        assert rms[-4] < 0.004 < rms[-3] and rms[-2] < 0.006 < rms[-1]


@pytest.mark.parametrize(
    "pcm",
    [
        np.zeros(F - 1, np.float32),
        np.zeros((1, F), np.float32),
        np.zeros(F),
        *(np.full(F, x, np.float32) for x in (np.nan, 1.0, -1.1, -0.0, 0.5 / 32768)),
    ],
)
def test_no_padding_rounding_or_noncanonical_pcm(pcm):
    with pytest.raises(Invalid, match="lp5_pcm"):
        lp._trace(None, pcm)


@pytest.mark.parametrize("values", [[], [0.1, 0.1], [np.nan], [1.1], [-0.01]])
def test_vad_holes_and_invalid_probabilities_are_not_silence(monkeypatch, values):
    monkeypatch.setattr(lp.window, "_peaks", lambda *a: np.array(values, "<f4"))
    with pytest.raises(Invalid, match="lp5_vad"):
        lp._trace(None, np.zeros(F, np.float32))


@pytest.mark.parametrize("first", range(25))
def test_exact_eligible_offsets_and_w0_cannot_supply_voice(first):
    v, r = _levels(first)
    counters, mask, _ = lp._wave(v, r, 5 * F, 24 * F)
    expected = 20 if first in (4, 5, 6, 7) else 15 if first in (9, 10, 11, 12) else 0
    assert list(mask) == [expected]
    assert counters["either"]["eligible"] == int(expected != 0)
    assert counters["keep20"]["eligible"] == int(expected == 20)
    assert counters["keep15"]["eligible"] == int(expected == 15)
    assert counters["either"]["no_vad"] == int(first == 24)


@pytest.mark.parametrize(
    "field,index,level,reason",
    [
        (0, 0, 0.35, "position"),
        (0, 10, np.nextafter(np.float32(0.5), np.float32(0)), "run_vad"),
        (1, 11, np.nextafter(np.float32(0.006), np.float32(0)), "run_rms"),
        (0, 8, 0.20, "prior_vad"),
        (1, 4, 0.0, "zero"),
        (1, 7, 0.0056, "detached"),
        (1, 8, 0.006, "too_loud"),
    ],
)
def test_closed_vetoes(field, index, level, reason):
    v, r = _levels()
    (v, r)[field][index] = level
    assert lp._wave(v, r, F, 20 * F)[0]["either"][reason] == 1


def test_weak_bridge_only_when_adjacent_and_idle_fallback_is_separate():
    v, r = _levels(7)
    counts, mask, idle = lp._wave(v, r, 0, 20 * F)
    assert list(mask) == [20] and list(idle) == [21]
    assert counts["keep20"]["base_changed"] == 1
    v[6], r[6] = 0.13, 0.0056
    counts, mask, idle = lp._wave(v, r, 0, 20 * F)
    assert list(mask) == list(idle) == [20]
    assert counts["either"]["bridge"] == counts["either"]["idle_recoverable"] == 1
    r[5] = 0.0056
    assert lp._wave(v, r, 0, 20 * F)[0]["either"]["detached"] == 1


def test_idle_tracker_updates_before_w0_and_forgets_older_samples(monkeypatch):
    v, r = _levels(145, n=161)
    v[-1], r[-1] = 0.0, 0.003
    r[:145] = np.arange(145) * 0.00001 + 0.0005
    seen = []
    old = lp._floor

    def record(noise):
        seen.append(list(noise))
        return old(noise)

    monkeypatch.setattr(lp, "_floor", record)
    lp._wave(v, r, F, 145 * F)
    assert seen[-1] == r[21:145].tolist() + [float(r[-1])]


def test_mask_is_independent_of_onset_and_neighbors_require_the_same_kept_length():
    v, r = _levels(9, 27)
    counts, mask, idle = lp._wave(v, r, 5 * F, 23 * F)
    assert list(mask) == [15, 0, 20]
    assert list(idle) == [15, 0, 21]
    assert (mask, idle) == lp._wave(v, r, 0, 25 * F)[1:]
    first = counts["keep15"]
    assert first["prev_edge"] == first["next_lost"] == 1
    assert (
        first["recoverable"]
        == first["earlier_partial"]
        == first["later_recoverable"]
        == 1
    )
    v, r = _levels(12, 28)
    both = lp._wave(v, r, 10 * F, 24 * F)[0]["keep15"]
    assert both["eligible"] == 4
    assert both["next_kept"] == both["prev_kept"] == 3


@pytest.mark.parametrize(
    "onset,end,category",
    [
        (9 * F, 20 * F, "covered"),
        (9 * F - 1, 20 * F, "recoverable"),
        (5 * F, 20 * F, "recoverable"),
        (5 * F - 1, 20 * F, "partial"),
        (0, 5 * F, "too_late"),
        (25 * F, 28 * F, "too_early"),
        (-1, 10 * F, "outside_mark"),
        (8 * F, 8 * F, "outside_mark"),
    ],
)
def test_sample_exact_half_open_intervals(onset, end, category):
    assert lp._geometry(24, 15, onset, end) == category


def test_one_ulp_is_a_sensitivity_only_and_the_incomplete_left_edge_is_excluded():
    v, r = _levels()
    r[7], r[9], v[9] = 0.004, 0.006, 0.50
    _, mask, _ = lp._wave(v, r, F, 20 * F)
    stats = lp._sensitivity(v, r, mask)
    assert (
        stats["quiet"]["lower_loss"]
        == stats["level"]["higher_loss"]
        == stats["strong"]["higher_loss"]
        == 1
    )
    assert list(mask) == [15]
    v[8] = 0.20
    _, mask, _ = lp._wave(v, r, F, 20 * F)
    assert lp._sensitivity(v, r, mask)["background"]["higher_gain"] == 1
    assert list(mask) == [0]
    for n in (1, 23, 24):
        counts, mask, idle = lp._wave(v[:n], r[:n], 0, F)
        assert not mask and not idle and not any(counts.values())


def test_disjoint_geometry_and_every_first_veto_form_partitions():
    for first, length, bridge in product(
        range(25), (0, 1, 2, 3, 5), (0.0, 0.001, 0.0056)
    ):
        v, r = _levels(first, 36)
        v[first + length :] = 0.01
        if first:
            r[first - 1] = bridge
        counts, mask, _ = lp._wave(v, r, 2 * F, 30 * F)
        for group in counts.values():
            n = group["eligible"]
            assert n + sum(group[k] for k in lp.VETO) == len(mask)
            assert n == group["idle"] + group["base_changed"]
            for prefix in ("", "earlier_", "later_"):
                assert n == sum(group[prefix + k] for k in lp.GEOMETRY)
            assert group["idle"] == sum(group["idle_" + k] for k in lp.GEOMETRY)
        assert (
            counts["keep15"]["eligible"] + counts["keep20"]["eligible"]
            == counts["either"]["eligible"]
        )


@pytest.fixture
def bank(monkeypatch):
    cases = {}
    for cohort, size in (("reference", 80), ("variant", 142), ("control", 982)):
        for i in range(size):
            key = f"synthetic-row-{cohort}-{i}"
            groups = get_args(Control)
            cases[key] = dict(
                id=key,
                cohort=cohort,
                control=groups[i % len(groups)] if cohort == "control" else None,
                samples=27 * F,
                onset=5 * F,
                end=23 * F,
                sha256="a" * 64,
                text="unreported label",
            )
    calls = []
    pcm = np.repeat(np.array([32] * 9 + [1024] * 18, dtype="<f4") / 32768, F)

    def tracks(root, case, scene):
        assert scene == "solo"
        calls.append(case["id"])
        return {"escritorio": (pcm, 0)}

    monkeypatch.setattr(lp.journey_inputs, "bank", lambda root: cases)
    monkeypatch.setattr(lp.journey_crops, "_tracks", tracks)
    monkeypatch.setattr(lp.front, "engine", lambda root: object())
    monkeypatch.setattr(lp.window, "_peaks", lambda engine, raw: _levels(9, 27)[0])
    monkeypatch.setattr(lp, "digest", lambda path: lp.front.hf.VAD)
    return cases, calls


def test_all_cohorts_every_control_and_no_individual_traces(bank):
    cases, calls = bank
    root = Path("/synthetic-only")
    report = lp.run(root)
    assert calls == list(cases)
    assert {k: g["waves"] for k, g in report["by_cohort"].items()} == lp.COHORTS
    assert sum(g["waves"] for g in report["by_control"].values()) == 982
    total = report["all"]
    assert total["windows"] == 3 * 1204
    assert total["excluded"] == 24 * 1204
    assert total["either"]["waves"]["eligible"] == 1204
    assert total["either"]["windows"]["eligible"] == 2 * 1204
    assert total["either"]["windows"]["idle_recoverable"] == 1204
    raw = encode(report)
    assert all(
        k not in raw for k in (b"synthetic-row", b"unreported", b"/synthetic-only")
    )
    assert raw == encode(lp.run(root))


def test_inventory_rate_track_and_model_drift_fail_closed(bank, monkeypatch):
    cases, calls = bank
    root = Path("/synthetic-only")
    key, case = cases.popitem()
    with pytest.raises(Invalid, match="lp5_inventory"):
        lp.run(root)
    assert not calls
    cases[key] = case
    with monkeypatch.context() as m:
        m.setattr(lp.journey_crops, "HZ", 8000)
        with pytest.raises(Invalid, match="lp5_format"):
            lp.run(root)
    assert not calls
    next(iter(cases.values()))["samples"] += 1
    with pytest.raises(Invalid, match="lp5_track"):
        lp.run(root)
    next(iter(cases.values()))["samples"] -= 1
    monkeypatch.setattr(lp, "digest", lambda path: "0" * 64)
    with pytest.raises(Invalid, match="lp5_silero"):
        lp.run(root)
