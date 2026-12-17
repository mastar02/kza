"""HF13. Fabricated aggregate deltas and in-memory, dimensionless readings."""

from copy import deepcopy
from math import inf, nan, nextafter

import pytest

from xvf_contrast import BASE_FIELDS, RAW_FIELDS, summarize

ZERO = (0.0, 0.0, 0.0, 0.0)
A = (0.0, 0.0, 0.0, 1234.56789)
B = (1234.56789, 0.0, 0.0, 0.0)
GAIN = 23.45678


def delta(low=0):
    # One contiguous run, possibly continuing across a block boundary.
    sustained = max(0, low - 74)
    return dict(
        measured_frames=750,
        paired_frames=750,
        low_frames=low,
        sustained=sustained,
        runs=int(sustained > 0),
        peer_quiet=0,
        peer_raised=0,
        peer_strong=0,
        opportunities=(sustained + 24) // 25,
        assessed=0,
        speech_like=0,
        early_opportunities=min(2, low // 25),
        early_assessed=0,
        early_speech_like=0,
        soft_frames=0,
        soft_peer_raised=0,
        soft_peer_strong=0,
    )


def raw_delta(low=0, *, live=(0, 0), peer=(0, 0), both=0, varying=0, raised=0):
    return dict(
        **delta(low),
        soft_opportunities=0,
        soft_assessed=0,
        soft_speech_like=0,
        raw_live_zero=live[0],
        raw_live_unit=live[1],
        raw_peer_zero=peer[0],
        raw_peer_unit=peer[1],
        raw_both_floor=both,
        raw_mismatch=abs(sum(live) - low),
        raw_live_varying=varying,
        raw_live_raised=0,
        raw_live_strong=0,
        raw_peer_varying=raised,
        raw_peer_raised=raised,
        raw_peer_strong=0,
        raw_during_floor_varying=raised,
        raw_during_floor_raised=raised,
        raw_during_floor_strong=0,
        raw_during_zero_varying=raised,
    )


def block(count=24):
    return delta(750), [(ZERO, 1.0)] * count


def test_never_compare_across_windows_or_emit_raw_fields_in_hf9(capsys):
    windows = [block(), (delta(749), [(A, GAIN)] * 32)]
    before = deepcopy(windows)
    result = summarize(windows, raw=False)
    assert windows == before
    assert tuple(result) == BASE_FIELDS and not set(RAW_FIELDS) & result.keys()
    assert result == dict(
        windows=2,
        samples=56,
        adjacent_pairs=54,
        positive_samples=32,
        energy_changes=0,
        gain_changes=0,
        windows_with_energy=1,
        windows_with_energy_change=0,
        windows_with_gain_change=0,
        measured_frames=1500,
        paired_frames=1500,
        low_frames=1499,
        low_full_windows=1,
        low_full_with_energy=0,
        low_full_with_energy_change=0,
        low_full_with_gain_change=0,
        low_full_with_both_changes=0,
        low_full_with_energy_and_both_changes=0,
    )
    assert capsys.readouterr() == ("", "")


def test_two_floor_definitions_cross_changes_and_window_local_lower_bound(capsys):
    windows = [
        (
            raw_delta(750, live=(750, 0), peer=(0, 750), both=750),
            [(ZERO, 1.0)] * 23 + [(ZERO, GAIN)],
        ),
        (
            raw_delta(749, live=(0, 750), peer=(750, 0), both=750, varying=2997),
            [(A, GAIN)] * 16 + [(B, GAIN)] * 15 + [(B, 1.0)],
        ),
        (
            raw_delta(
                750, live=(748, 1), peer=(730, 0), both=730, varying=6, raised=76
            ),
            [(ZERO, 1.0)] * 23 + [(A, 1.0)],
        ),
        (raw_delta(), [(A, 1.0)] * 24),
    ]
    before = deepcopy(windows)
    result = summarize(windows, raw=True)
    assert windows == before and tuple(result) == BASE_FIELDS + RAW_FIELDS
    assert all(type(v) is int and v >= 0 for v in result.values())
    assert result == dict(
        windows=4,
        samples=104,
        adjacent_pairs=100,
        positive_samples=57,
        energy_changes=2,
        gain_changes=2,
        windows_with_energy=3,
        windows_with_energy_change=2,
        windows_with_gain_change=2,
        measured_frames=3000,
        paired_frames=3000,
        low_frames=2249,
        low_full_windows=2,
        low_full_with_energy=1,
        low_full_with_energy_change=1,
        low_full_with_gain_change=1,
        low_full_with_both_changes=0,
        low_full_with_energy_and_both_changes=0,
        raw_live_zero=1498,
        raw_live_unit=751,
        raw_peer_zero=1480,
        raw_peer_unit=750,
        raw_live_floor=2249,
        raw_peer_floor=2230,
        raw_both_floor=2230,
        raw_live_only_floor=19,
        raw_mismatch=2,
        raw_live_floor_subblocks=8996,
        raw_live_only_floor_subblocks=76,
        raw_during_floor_raised=76,
        raw_live_varying=3003,
        raw_live_varying_floor_min=2997 + 2,
        raw_subblocks=12000,
        # The beam swap and gain change in the second block are separate pairs.
        raw_both_full_windows=2,
        raw_both_full_with_energy=1,
        raw_both_full_with_energy_change=1,
        raw_both_full_with_gain_change=2,
        raw_both_full_with_both_changes=1,
        raw_both_full_with_energy_and_both_changes=1,
    )
    assert str(GAIN) not in repr(result) and str(A[-1]) not in repr(result)
    assert capsys.readouterr() == ("", "")


def test_maximum_grid_counts_one_positive_vote_per_reading_without_thresholds():
    a = (nextafter(0.0, 1.0),) * 4
    b = (1e308,) * 4
    series = [(a, GAIN), (b, nextafter(GAIN, inf))] * 16
    result = summarize([(raw_delta(), series)] * 20, raw=True)
    assert result["positive_samples"] == result["samples"] == 640
    assert (
        result["energy_changes"]
        == result["gain_changes"]
        == result["adjacent_pairs"]
        == 620
    )
    assert result["paired_frames"] == 15000 and result["raw_subblocks"] == 60000
    assert result["low_full_windows"] == result["raw_both_full_windows"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        None,
        ("private-marker", 1.0),
        [ZERO, 1.0],
        (ZERO,),
        (ZERO, 1.0, 2.0),
        (list(A), GAIN),
        (A[:3], GAIN),
        (A + (0.0,), GAIN),
        *(
            (A[:3] + (v,), GAIN)
            for v in (True, 1, -0.1, nan, inf, -inf, "private-marker")
        ),
        *((A, v) for v in (True, 1, -1.0, 0.0, nan, inf, -inf, "private-marker")),
    ],
)
def test_last_invalid_sample_fails_neutrally(bad, capsys):
    windows = [block(), block(32)]
    windows[-1][1][-1] = bad
    with pytest.raises(ValueError) as exc:
        summarize(windows, raw=False)
    assert exc.value.args == () and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "windows,raw",
    [
        (None, False),
        ((block(), block()), False),
        ([block()], False),
        ([block()] * 21, False),
        ([block(), None], False),
        ([block(), (None, [])], False),
        ([block(), block(23)], False),
        ([block(), block(33)], False),
        ([block(), (delta(), tuple(block()[1]))], False),
        ([block(), block()], 0),
        ([block(), block()], True),
    ],
)
def test_shape_coverage_and_mode_are_required(windows, raw):
    with pytest.raises(ValueError, match="^$"):
        summarize(windows, raw=raw)


@pytest.mark.parametrize(
    "update",
    [
        dict(measured_frames=750.0),
        dict(paired_frames=749),
        dict(measured_frames=751),
        dict(low_frames=-1),
        dict(low_frames=751),
        dict(low_frames=True),
        dict(raw_live_unit=751),
        dict(raw_peer_unit=1, raw_peer_zero=750),
        dict(raw_live_zero=True),
        dict(raw_both_floor=1),
        dict(raw_mismatch=1),
        dict(raw_live_unit=2, low_frames=1, raw_mismatch=2),
        dict(raw_during_floor_raised=1),
        dict(raw_live_varying=3001),
        dict(raw_live_zero=750, raw_mismatch=750, raw_live_varying=1),
    ],
)
def test_bad_denominator_or_impossible_aggregate_has_no_partial_result(update):
    windows = [(raw_delta(), block()[1]), (raw_delta() | update, block()[1])]
    with pytest.raises(ValueError, match="^$"):
        summarize(windows, raw=True)
