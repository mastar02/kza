"""FT57-A2. In-memory votes, PCM markers and mirrored synthetic fixtures."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

import ambient_gap as gap
from causal_voice import FRAME as F
from experiment import Invalid
from hybrid_run import encode
import test_causal_sweep as source

fixture = source.fixture


def _pcm(levels):
    samples = np.repeat(np.array(levels, "<f4") / np.float32(32768), F)
    return np.frombuffer(samples.tobytes(), "<f4")


def _pair(votes):
    return tuple(gap._first(votes, shadow=arm) for arm in (False, True))


def _compare(votes, left, right):
    old, new = _pair(votes)
    return gap._group({0}, {0: (votes, left, right)}, {0: old}, {0: new})


def test_ft57a_rust_matrix_with_unique_s16_markers_and_eight_final_negatives():
    counts = {7: [0, 0], 8: [0, 0]}
    waves, before, after = {}, {}, {}
    for n, body, quiet in product(range(1, 10), range(1, 11), (7, 8)):
        base = [32] * 6 + [2048] * n + [32] * quiet + [4096] * body + [32] * 8
        peaks = [float(level >= 2048) for level in base]
        samples = _pcm([level + i for i, level in enumerate(base)])
        votes = gap._votes(samples, peaks)
        assert votes == peaks
        a, b = _pair(votes)
        end = 6 + n + quiet + body
        whole = (0, end, end + 8) if n + body >= 10 else None
        body_only = (6 + n + 2, end, end + 8) if body == 10 else None
        assert a.clip == (whole if quiet == 7 else body_only)
        assert b.clip == whole
        assert a.discarded == (int(n + body < 10) if quiet == 7 else 1 + int(body < 10))
        assert b.bridges == int(quiet == 8)
        assert b.eof_hits == (0 if whole else n + body)
        if quiet == 8:
            i = len(waves)
            waves[i] = (peaks, 6 * F, end * F)
            before[i], after[i] = a, b
        counts[quiet][0] += a.clip is not None
        counts[quiet][1] += b.clip is not None
    assert counts == {7: [54, 54], 8: [9, 54]}
    row = gap._group(set(waves), waves, before, after)
    assert row["paired"]["first_complete"]["gained"] == 54
    assert row["paired"]["published"]["gained"] == 45
    assert row["extension"]["joined"] == 90
    assert row["extension"]["joined_published"] == 54
    assert row["extension"]["joined_uncertain"] == 36
    assert row["extension"]["joined_outside_active"] == 0


def test_only_the_first_opening_can_wait_and_ten_votes_restore_eight_immediately():
    for n in range(10, 26):
        a, b = _pair([1] * n + [0] * 8 + [1] * 13 + [0] * 8)
        assert a == b and a.clip == (0, n, n + 8)
    for pause in (7, 8, 13, 14):
        a, b = _pair([1] * 9 + [0] * pause + [1] + [0] * 8)
        expected = (0, 10 + pause, 18 + pause)
        assert a.clip == (expected if pause < 8 else None)
        assert b.clip == (expected if pause < 14 else None)
        assert b.bridges == int(8 <= pause < 14)
    # The first attempt expires. Neither later nine-hit run can borrow it.
    a, b = _pair([1] + [0] * 14 + ([1] * 9 + [0] * 8) * 2)
    assert (a.first_decision, b.first_decision) == (9, 15)
    assert a.discarded == b.discarded == 3
    assert a.clip is b.clip is None
    assert b.bridges == 0


def test_cap_includes_prefix_trims_quiet_and_keeps_the_first_even_at_eof():
    for quiet in (0, 7, 8):
        signal = [0] * 6 + [1] * (144 - quiet) + [0] * quiet
        for out in _pair(signal):
            assert out.clip == (0, 150 - quiet, 150)
            assert out.capped is (quiet < 8)
        assert _pair(signal + [1] * 20 + [0] * 8) == _pair(signal)
    for out in _pair([1] * 10 + [0] * 7):
        assert out.clip is None and out.eof_hits == 10
    # The 150th frame can force a much earlier shadow publication.
    # No later primary geometry may be borrowed to repair it.
    row = _compare([1] * 9 + [0] * 8 + [1] * 133 + [0] * 8, 17 * F, 150 * F)
    assert row["baseline"]["first_confirmed_complete"] == 1
    assert row["shadow"]["first_capped"] == row["shadow"]["first_complete"] == 1
    assert row["paired"]["first_confirmed_complete"]["lost"] == 1
    assert row["paired"]["first_publication_delta_ms"]["p50"] == -640


def test_eof_is_uncertain_and_does_not_supply_the_missing_silence():
    for quiet in range(8, 14):
        row = _compare([1] * 9 + [0] * quiet, 0, 9 * F)
        assert row["baseline"]["only_discards"] == 1
        assert row["shadow"]["discarded_segments"] == 0
        assert row["shadow"]["eof_below_minimum"] == 1
        assert row["paired"]["eof_uncertain"]["gained"] == 1
        e = row["extension"]
        assert e["opportunities"] == 1 and e["joined"] == 0
        assert e["added_wait_ms"]["n"] == e["first_decision_delta_ms"]["n"] == 0
        assert e["wait_censored_ms"]["p50"] == (quiet - 8) * 80
    row = _compare([1] * 9 + [0] * 14, 0, 9 * F)
    assert row["shadow"]["only_discards"] == 1
    assert row["extension"]["added_wait_ms"]["p95"] == 480
    row = _compare([1] * 9 + [0] * 8 + [1] + [0] * 7, 0, 18 * F)
    assert row["shadow"]["eof_waiting_for_quiet"] == 1
    assert row["extension"]["joined_uncertain"] == 1
    assert row["extension"]["decision_censored_ms"]["p50"] == 640


def test_joined_publication_can_lose_a_later_complete_first_reference():
    votes = [1] * 9 + [0] * 8 + [1] + [0] * 8 + [1] * 10 + [0] * 8
    row = _compare(votes, 26 * F, 36 * F)
    assert row["paired"]["published"]["both"] == 1
    assert row["paired"]["first_complete"]["lost"] == 1
    assert row["paired"]["less_covered"] == 1
    assert row["shadow"]["first_disjoint"] == 1
    assert row["shadow"]["first_delay_ms"]["p50"] == -800
    assert row["baseline"]["published_after_discard"] == 1
    assert row["extension"]["joined_outside_active"] == 1
    assert row["extension"]["added_wait_ms"]["p50"] == 80
    assert row["extension"]["first_decision_delta_ms"]["p50"] == 720
    # Move only the reference. It cannot change either publication clock.
    saved = _compare(votes, 0, 18 * F)
    assert saved["paired"]["first_complete"]["gained"] == 1
    assert saved["extension"]["joined_complete"] == 1
    assert saved["extension"]["joined_outside_active"] == 0
    assert (
        saved["paired"]["first_publication_delta_ms"]
        == row["paired"]["first_publication_delta_ms"]
    )


def test_count_multiple_bridges_but_do_not_credit_a_discarded_join():
    votes = [1] * 2 + [0] * 8 + [1] * 2 + [0] * 13 + [1] * 6 + [0] * 8
    for a, b, exposed in (
        (2 * F - 1, 25 * F + 1, 0),
        (2 * F, 25 * F + 1, 1),
        (2 * F - 1, 25 * F, 1),
    ):
        row = _compare(votes, a, b)
        e = row["extension"]
        assert e["joined"] == e["joined_published"] == 1
        assert e["bridges"] == 2 and e["joined_outside_active"] == exposed
        assert row["paired"]["published"]["gained"] == 1
    row = _compare(
        [1] * 3 + [0] * 8 + [1] * 2 + [0] * 14 + [1] * 10 + [0] * 8, 27 * F, 37 * F
    )
    assert row["extension"]["joined_discarded"] == 1
    assert row["extension"]["joined_published"] == 0
    assert row["paired"]["same_time"] == row["paired"]["first_complete"]["both"] == 1


def test_exact_dsp_energy_voice_and_noise_floor_boundaries():
    def last(background, probe, quiet=0.0):
        return gap._votes(
            _pcm(background + [probe]), [quiet] * len(background) + [0.5]
        )[-1]

    levels = [40] * 13
    assert not last(levels[:-1], 72)
    assert not last(levels, 71) and last(levels, 72)
    assert not last(levels, 72, np.float32(0.2))
    assert last(levels, 72, np.nextafter(np.float32(0.2), np.float32(0)))
    assert not last([0] * 13, 35) and last([0] * 13, 36)
    assert not last([32767] * 13, 2949) and last([32767] * 13, 2950)
    # The interpolated 20th percentile moves from 88 to 100 S16 units.
    window = [40] * 25 + [100] * 100
    assert not last(window, 158) and last(window, 159)
    assert not last(window + [100], 159)
    assert gap._votes(_pcm([118, 118]), [np.nextafter(0.5, 0), 0.5]) == [False, True]
    # Test a real sum of squares, with the only impulse at the last sample.
    samples = np.zeros((2, F), dtype="<f4")
    samples[:, -1] = np.array([-4220, -4221], dtype="<f4") / 32768
    frozen = np.frombuffer(samples.tobytes(), "<f4")
    assert gap._votes(frozen, [1.0, 1.0]) == [False, True]


def test_all_denominators_and_mirrored_reference_edges_without_text_or_scores(fixture):
    inv, original = fixture
    values = original.copy()
    values[162] = values[402] = (1.0,) * 9 + (0.0,) * 8 + (1.0,) * 10 + (0.0,) * 13
    result = gap.report(inv, values)
    assert result["slots"] == 480 and result["readable_slots"] == 472
    assert result["all"]["scheduled"] == 240 and result["all"]["failed"] == 4
    assert result["request"]["scheduled"] == result["control"]["scheduled"] == 120
    assert result["design"]["all"]["scheduled"] == 80
    assert result["evaluation"]["all"]["scheduled"] == 160
    assert result["off_local"]["scheduled"] == 24
    assert result["design"]["off_literal"]["scheduled"] == 0
    literal = result["evaluation"]["off_literal"]
    assert (
        literal["scheduled"] == 4 and literal["paired"]["first_complete"]["gained"] == 1
    )
    assert literal["baseline"]["first_lost_start_ms"]["p50"] == 40
    assert literal["shadow"]["first_lost_start_ms"]["p50"] == 0
    assert literal["paired"]["more_covered"] == 1
    for split in (result, result["design"], result["evaluation"]):
        for group in ("all", "control", "request", "off_literal", "off_local"):
            row = split[group]
            for arm in ("baseline", "shadow"):
                r = row[arm]
                assert (
                    r["no_vote"] + r["only_discards"] + r["eof_uncertain"] == r["none"]
                )
                assert r["published"] + r["none"] == row["readable"]
            assert sum(row["paired"]["first_complete"].values()) == row["readable"]
    assert result["synthetic_only"] is True
    assert (
        result["production_authorized_by_report"]
        is result["independent_validation"]
        is result["physical_actions_measured"]
        is False
    )
    assert not any(
        tag in encode(result)
        for tag in (
            b"forward-",
            b"Nexa",
            b"active_end",
            b"reference",
            b"scores",
            b"pcm_f32le",
        )
    )


def test_invalid_last_mirror_cannot_trigger_partial_scoring(fixture, monkeypatch):
    inv, values = fixture
    monkeypatch.setattr(gap, "_votes", lambda *a: pytest.fail("unvalidated input"))
    for i, bad in (
        (479, [False] * 40),
        (479, [0.125] * 40),
        (0, None),
        (90, []),
        (0, values[0][:-1]),
    ):
        changed = values.copy()
        changed[i] = bad
        with pytest.raises(Invalid):
            gap.report(inv, changed)
    for bad in (
        replace(inv, proof=dict(inv.proof, synthetic_only=False)),
        replace(inv, slots=inv.slots[:-1]),
    ):
        with pytest.raises(Invalid):
            gap.report(bad, values)
