"""FT56-VA. Synthetic frame streams and the mirrored FT56-V2 test grid."""

from dataclasses import replace
from itertools import pairwise, product

import numpy as np
import pytest

import causal_budget as budget
import causal_sweep as sweep
import causal_voice as voice
from experiment import Invalid
from hybrid_run import encode
import test_causal_sweep as source

fixture = source.fixture
F = voice.FRAME
HITS = (12, 16, 20, 24, 80)
QUIET = (6, 8, 10, 14)


def run(scores, hits, quiet):
    return budget.intervals(scores, minimum_hits=hits, fast_quiet=quiet)


def test_closed_prefixes_and_cap_boundaries_are_final_for_every_preset():
    scores = (
        [0, 1, 0, 0, 0, 0.5, 0, 0.5]
        + [1] * 14
        + [0] * 8
        + [1] * 24
        + [0] * 14
        + [1] * 83
        + [0] * 14
        + [1] * 12
        + [0] * 10
    )
    for hits, quiet in product(HITS, QUIET):
        full = run(iter(scores), hits, quiet)
        assert len(full) >= 3
        for n in range(len(scores) + 1):
            prefix = run(scores[:n], hits, quiet)
            # Only a short, uncertain fragment at this EOF can still change.
            known = tuple(s for s in prefix if s[2] or s[1] - s[0] == 80 * F)
            assert known == tuple(
                s for s in full if s[3] <= n * F and (s[2] or s[1] - s[0] == 80 * F)
            )
        for i, (lo, hi, closed, observed) in enumerate(full):
            assert 0 <= lo < hi <= observed <= len(scores) * F
            assert hi - lo <= 80 * F and lo >= (full[i - 1][1] if i else 0)
            assert observed - hi in ({(quiet - 4) * F, 10 * F} if closed else {0})


def test_first_stop_and_observation_are_monotone_in_both_thresholds():
    # Later intervals can split or re-open. Only the first has a common
    # opening across policies. Check both axes around interior pauses.
    for count, pause in product((11, 12, 15, 16, 19, 20, 23, 24, 66, 72), range(5, 16)):
        scores = [1] * count + [0] * pause + [1] * 5 + [0] * 14
        spans = {(h, q): run(scores, h, q) for h, q in product(HITS, QUIET)}
        for h in HITS:
            _monotone(spans[h, q][0] for q in QUIET)
        for q in QUIET:
            _monotone(spans[h, q][0] for h in HITS)
        fixed = voice.intervals(scores, lead=6, quiet_frames=14, keep=4)
        for (h, q), clips in spans.items():
            if q == 14 or h == 80:
                assert tuple(s[:3] for s in clips) == fixed
                assert all(s[3] == s[1] + (10 * F if s[2] else 0) for s in clips)


def _monotone(first):
    for (lo, hi, closed, seen), later in pairwise(first):
        assert lo == later[0] and hi <= later[1] and seen <= later[3]
        assert closed or not later[2]


def test_count_opening_votes_not_prefix_and_restart_on_every_new_clip():
    # The stale first hit remains in the retained prefix. It cannot count.
    head = [1, 0, 0, 0, 0.5, 0, 0.5] + [1] * 13
    assert budget.intervals(head + [0] * 8) == ((0, 28 * F, False, 28 * F),)
    exact = head + [1] + [0] * 8
    first = (0, 25 * F, True, 29 * F)
    assert budget.intervals(exact) == (first,)
    # Both hits separated by a quiet frame count. The next 15-hit clip
    # still needs all 14 negatives and cannot reuse any retained samples.
    assert budget.intervals(exact + [1] * 15 + [0] * 14) == (
        first,
        (25 * F, 48 * F, True, 58 * F),
    )
    # A nonconsecutive positive also counts after an internal pause.
    assert budget.intervals(head + [0] * 7 + [1] + [0] * 8) == (
        (0, 32 * F, True, 36 * F),
    )


def test_closure_beats_cap_and_eof_but_partial_quiet_is_uncertain():
    assert budget.intervals([]) == budget.intervals([1, 0, 0] * 45) == ()
    assert budget.intervals([1] * 72 + [0] * 8) == ((0, 76 * F, True, 80 * F),)
    assert budget.intervals([1] * 73 + [0] * 8) == ((0, 80 * F, False, 80 * F),)
    assert budget.intervals([0] * 9 + [1] * 67 + [0] * 8) == (
        (3 * F, 83 * F, False, 83 * F),
    )
    assert budget.intervals([1] * 16 + [0] * 7) == ((0, 23 * F, False, 23 * F),)
    assert budget.intervals([1] * 80 + [1] + [0] * 14) == ((0, 80 * F, False, 80 * F),)


def test_invalid_policy_or_suffix_invalidates_the_whole_input():
    for key, values in (
        ("minimum_hits", (0, 11, 13, 81, 16.0, True, np.int64(16), None)),
        ("fast_quiet", (0, 5, 7, 13, 15, 8.0, False, np.int64(8), "8")),
    ):
        for bad in values:
            with pytest.raises(ValueError, match="policy"):
                budget.intervals([], **{key: bad})
    for bad in (False, np.bool_(False), np.nan, np.inf, -0.1, 1.1, "0", None):
        with pytest.raises(ValueError, match="score"):
            budget.intervals([1] * 16 + [0] * 8 + [bad])
    with pytest.raises(TypeError):
        budget.intervals([], 16, 8)


def _synthetic(scores):
    changed = scores.copy()
    for i, hits in (
        (2, range(4, 16)),  # 12 hits, faster
        (3, range(5, 16)),  # 11 hits, same
        (24, (*range(14), 22, 23)),  # loss after an interior pause
        (25, range(6, 29)),  # now confirmed before EOF
    ):
        changed[i] = changed[i + 240] = tuple(float(j in hits) for j in range(40))
    return changed


def test_first_pairs_keep_the_same_denominator_even_when_totals_tie(fixture):
    inv, scores = fixture
    out = budget.report(inv, _synthetic(scores))
    assert out["split"] == "design" and out["slots"] == out["readable_slots"] == 160
    assert out["synthetic_only"] is True
    assert (
        out["production_authorized_by_report"]
        is out["physical_actions_measured"]
        is out["independent_validation"]
        is False
    )
    assert [(r["minimum_hits"], r["fast_quiet"]) for r in out["presets"]] == list(
        product(HITS, QUIET)
    )
    for row in out["presets"]:
        assert row["all"]["scheduled"] == 80
        assert row["request"]["scheduled"] == row["control"]["scheduled"] == 40
        assert row["off_local"]["scheduled"] == 8
        assert row["off_literal"]["scheduled"] == 0
        assert row["off_literal"]["paired"][
            "first_confirmed_complete_saved_ms"
        ] == dict(n=0, p50=None, p95=None, p99=None)
        if row["fast_quiet"] == 14 or row["minimum_hits"] == 80:
            assert all(row[k] == v for k, v in out["baseline"].items())
    baseline = out["baseline"]["off_local"]
    actual = out["presets"][1]["off_local"]
    assert (
        baseline["first_confirmed_complete"] == actual["first_confirmed_complete"] == 3
    )
    assert baseline["first_uncertain"] == 1 and actual["first_uncertain"] == 0
    assert actual["first_delay_ms"] == dict(n=4, p50=440, p95=1480, p99=1480)
    assert actual["first_confirmed_complete_delay_ms"] == dict(
        n=3, p50=920, p95=1480, p99=1480
    )
    p = actual["paired"]
    assert p["first_complete"] == dict(both=3, lost=1, gained=0, neither=4)
    assert p["first_confirmed_complete"] == dict(both=2, lost=1, gained=1, neither=4)
    assert p["first_uncertain"] == dict(both=0, lost=1, gained=0, neither=7)
    assert p["first_confirmed_complete_saved_ms"] == dict(n=2, p50=0, p95=480, p99=480)
    assert (
        p["first_confirmed_complete_faster"] == p["first_confirmed_complete_same"] == 1
    )
    assert p["first_confirmed_complete_slower"] == 0


def test_early_split_retains_signed_delay_and_never_counts_as_a_saving(fixture):
    inv, original = fixture
    scores = original.copy()
    scores[2] = scores[242] = (0.5,) * 12 + (0.0,) * 28
    row = budget.report(inv, scores)["presets"][0]["off_local"]
    # Observed at 18 frames, before the marked end at 18.5. Retained to 16.
    expected = dict(n=1, p50=-40, p95=-40, p99=-40)
    assert row["first_delay_ms"] == row["first_confirmed_delay_ms"] == expected
    assert row["first_confirmed_complete_delay_ms"]["n"] == 0
    assert row["paired"]["first_confirmed_complete_saved_ms"]["n"] == 0


def test_split_is_explicit_and_reference_agrees_with_fixed_sweep(fixture):
    inv, scores = fixture
    design = budget.report(inv, scores)
    evaluation = budget.report(inv, scores, split="evaluation")
    assert evaluation["slots"] == 320 and evaluation["readable_slots"] == 312
    row = evaluation["baseline"]
    assert row["request"]["failed"] == row["control"]["failed"] == 2
    assert row["off_local"]["scheduled"] == 16 and row["off_literal"]["scheduled"] == 4
    assert (
        row["all"]["paired"]["first_complete"]["neither"]
        == 156 - row["all"]["first_complete"]
    )
    ref = sweep.report(inv, scores)["presets"][5]["off_literal"]
    assert all(row["off_literal"][k] == v for k, v in ref.items())
    changed = scores.copy()
    for i in range(80, 240):
        if scores[i] is not None:
            changed[i] = changed[i + 240] = (1.0,) * len(scores[i])
    assert budget.report(inv, changed) == design
    assert budget.report(inv, changed, split="evaluation") != evaluation
    assert not any(
        k in encode(design)
        for k in (b"evaluation", b"forward-", b"Nexa", b"active_end")
    )
    for bad in ("all", None, True, ["evaluation"]):
        with pytest.raises(Invalid):
            budget.report(inv, scores, split=bad)


def test_validate_even_the_last_mirror_before_any_calculation(fixture, monkeypatch):
    inv, scores = fixture

    def forbidden(*args, **kwargs):
        pytest.fail("interval calculation before complete validation")

    monkeypatch.setattr(budget, "_reference", forbidden)
    monkeypatch.setattr(budget, "intervals", forbidden)
    for index, bad in (
        (479, [False] * 40),
        (479, [0.125] * 40),
        (90, []),
        (0, None),
        (0, scores[0][:-1]),
    ):
        changed = scores.copy()
        changed[index] = bad
        with pytest.raises(Invalid):
            budget.report(inv, changed)
    for bad in (
        replace(inv, proof=dict(inv.proof, synthetic_only=False)),
        replace(inv, slots=inv.slots[:-1]),
    ):
        with pytest.raises(Invalid):
            budget.report(bad, scores)
