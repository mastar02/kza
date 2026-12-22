"""HF522. Invented public counters and two sampled block positions only."""

from bisect import bisect_right
from copy import deepcopy
from itertools import combinations, pairwise

import pytest

from coverage_overlap import summarize


COUNTERS = ("frames", "selected", "published", "recovered", "playback_frames")
SLOTS = ("matching", "different", "pc_only", "hf_only", "neither")
TAGS = ("untagged", "recent", "outside")
GROUPS = ("brief", "middle", "long", "censored")
PER_RUN = (
    "runs unknown unknown_after selected published recovered playback "
    "selected_published selected_rescue playback_span return_both return_both_known "
    "returned returned_known"
).split()


def sequence(n=33, spacing=1000):
    return [
        (
            800_000 + i * spacing,
            {
                "frames": 9000 + 12 * i,
                "selected": 80,
                "published": 32,
                "recovered": 12,
                "playback_frames": 360,
                "age_ms": 40,
            },
            1500,
            1500,
        )
        for i in range(n)
    ]


def position(seq, i, pc, hf):
    seq[i] = (*seq[i][:2], pc, hf)


def gap(seq, start, end):
    for i in range(start, end):
        position(seq, i, None, None)


def rise(seq, i, *names):
    for _, v, _, _ in seq[i:]:
        for k in names:
            v[k] += 2


def shift(seq, i, ms):
    for j in range(i, len(seq)):
        seq[j] = (seq[j][0] + ms, *seq[j][1:])


def check_runs(out, group, **values):
    assert {k: out[f"{group}_{k}"] for k in PER_RUN} == {
        k: values.get(k, 0) for k in PER_RUN
    }
    assert values.keys() <= set(PER_RUN)


def test_exact_output_and_nonzero_initial_totals_without_assuming_prior_selection(
    capsys,
):
    seq = sequence()
    for i, (_, v, _, _) in enumerate(seq):
        v["frames"] = (1 << 64) - len(seq) + i
    seq[7][1]["age_ms"] = 2000
    seq[9][1]["age_ms"] = 0
    rise(seq, 3, "published", "recovered")
    rise(seq, 32, "playback_frames")
    before = deepcopy(seq)
    out = summarize(seq)
    assert out == {
        "polls": 33,
        "frames": 32,
        "selected": 0,
        "published": 2,
        "recovered": 2,
        "playback_frames": 2,
        "age_max_ms": 2000,
        "matching": 33,
        "different": 0,
        "pc_only": 0,
        "hf_only": 0,
        "neither": 0,
        "untagged": 32,
        "outside": 1,
        "recent": 0,
        **{f"{tag}_missing": 0 for tag in TAGS},
        **{f"{group}_{key}": 0 for group in GROUPS for key in PER_RUN},
    }
    assert all(type(n) is int and n >= 0 for n in out.values())
    assert seq == before and summarize(seq) == out
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("n,spacing", [(33, 750), (1800, 1800)])
def test_slots_are_disjoint_and_positions_can_reset(n, spacing):
    seq = sequence(n, spacing)
    cycle = [(750, 750), (1500, 750), (2250, None), (None, 750), (None, None)]
    for i in range(n):
        position(seq, i, *cycle[i % 5])
    out = summarize(seq)
    assert [out[k] for k in SLOTS] == [len(range(i, n, 5)) for i in range(5)]
    assert sum(out[k] for k in TAGS) == out["polls"] == n
    assert sum(out[f"{k}_missing"] for k in TAGS) == out["neither"]
    assert out["brief_runs"] + out["censored_runs"] == out["neither"]
    assert out["brief_return_both"] == out["brief_runs"]


def test_repeated_selection_includes_its_poll_and_expires_at_32_seconds():
    seq = sequence(67)
    rise(seq, 1, "selected")
    rise(seq, 34, "selected")
    for i in (0, 1, 32, 33, 34, 65, 66):
        position(seq, i, None, None)
    out = summarize(seq)
    assert out["selected"] == 4
    assert [out[k] for k in TAGS] == [1, 64, 2]
    assert [out[f"{k}_missing"] for k in TAGS] == [1, 4, 2]
    shift(seq, 33, -1)
    assert [summarize(seq)[k] for k in TAGS] == [1, 65, 1]
    rise(seq, 65, "selected")
    assert summarize(seq)["recent"] == 66


@pytest.mark.parametrize(
    "length,extra,expected",
    [(3, 499, "brief"), (3, 500, "middle"), (12, -1, "middle"), (12, 0, "long")],
)
def test_elapsed_includes_the_first_return(length, extra, expected):
    seq = sequence()
    end = 10 + length
    gap(seq, 10, end)
    shift(seq, end, extra)
    position(seq, end, 750, 1500)
    out = summarize(seq)
    for group in GROUPS:
        found = int(group == expected)
        check_runs(
            out,
            group,
            runs=found,
            return_both=found,
            return_both_known=found,
            returned=found,
            returned_known=found,
        )


@pytest.mark.parametrize("tick", [4, 5, 10, 11, 12, 15, 16])
def test_anchor_and_three_distinct_event_windows(tick):
    seq = sequence()
    gap(seq, 10, 15)
    rise(seq, tick, "selected", "published", "recovered", "playback_frames")
    to_first = int(4 < tick <= 10)
    to_next = int(4 < tick <= 11)
    check_runs(
        summarize(seq),
        "middle",
        runs=1,
        selected=to_first,
        recovered=to_next,
        published=to_next,
        playback=to_next,
        selected_published=to_first,
        selected_rescue=to_first,
        playback_span=int(4 < tick <= 15),
        returned=1,
        returned_known=1,
        return_both=1,
        return_both_known=1,
    )


def test_anchor_uses_elapsed_time_and_near_selection_alone_cannot_imply_an_outcome():
    seq = sequence()
    gap(seq, 10, 12)
    position(seq, 12, None, 750)
    rise(seq, 4, "selected")
    rise(seq, 11, "published", "recovered")
    check_runs(
        summarize(seq),
        "brief",
        runs=1,
        returned=1,
        returned_known=1,
        published=1,
        recovered=1,
    )
    # Tick 4 now precedes the gap by 5999ms. Use tick 3 as the anchor.
    seq[4] = (seq[4][0] + 1, *seq[4][1:])
    check_runs(
        summarize(seq),
        "brief",
        runs=1,
        returned=1,
        returned_known=1,
        selected=1,
        selected_published=1,
        published=1,
        recovered=1,
    )
    rise(seq, 10, "recovered")
    assert summarize(seq)["brief_selected_rescue"] == 1


def test_event_counters_use_independent_evidence_and_each_run_only_once():
    seq = sequence(48)
    for start in (8, 18, 28, 38):
        gap(seq, start, start + 1)
        position(seq, start + 1, 750, None)
    rise(seq, 8, "published")
    rise(seq, 18, "recovered")
    rise(seq, 19, "recovered")
    rise(seq, 28, "selected")
    rise(seq, 38, "selected", "playback_frames")
    # Four events in different windows cannot form a joint observation.
    check_runs(
        summarize(seq),
        "brief",
        runs=4,
        returned=4,
        returned_known=4,
        published=1,
        recovered=1,
        selected=2,
        playback=1,
        playback_span=1,
    )


def test_censored_runs_keep_available_endpoints_and_denominators():
    seq = sequence()
    gap(seq, 0, 13)
    gap(seq, 20, 33)
    rise(seq, 18, "selected", "published", "recovered", "playback_frames")
    out = summarize(seq)
    assert (out["neither"], out["long_runs"]) == (26, 0)
    check_runs(
        out,
        "censored",
        runs=2,
        unknown=1,
        unknown_after=1,
        returned=1,
        return_both=1,
        selected=1,
        selected_published=1,
        selected_rescue=1,
        published=1,
        recovered=1,
        playback=1,
    )
    gap(seq, 0, len(seq))
    check_runs(summarize(seq), "censored", runs=1, unknown=1, unknown_after=1)


def test_missing_anchor_and_missing_next_are_independent():
    seq = sequence()
    gap(seq, 5, 6)
    gap(seq, 7, 8)
    gap(seq, 32, 33)
    rise(seq, 32, "selected", "published", "playback_frames", "recovered")
    out = summarize(seq)
    check_runs(
        out,
        "brief",
        runs=2,
        unknown=1,
        unknown_after=1,
        returned=2,
        returned_known=1,
        return_both=2,
        return_both_known=1,
    )
    check_runs(out, "censored", runs=1, unknown_after=1, selected=1, selected_rescue=1)


def test_one_sided_return_disambiguates_otherwise_identical_censored_totals():
    # Both series are shorter than 32s, with 30 misses, two full polls,
    # one partial poll and <6s of history at the onset of the missing run.
    left, right = sequence(spacing=750), sequence(spacing=750)
    gap(left, 0, 30)
    position(left, 30, 750, None)
    gap(right, 3, 33)
    position(right, 2, 750, None)
    a, b = summarize(left), summarize(right)
    assert a.pop("censored_returned") == 1
    assert b.pop("censored_returned") == 0
    assert a == b


def check_returns(seq):
    # Independent oracle. Consecutive visible indices, with two sentinels,
    # delimit the missing intervals. Use the first timestamp to decide
    # whether an anchor exists and bisect to find the playback baseline.
    times = [row[0] for row in seq]
    visible = [i for i, row in enumerate(seq) if any(row[2:])]
    expect = {key: [] for key in GROUPS}
    for before, stop in pairwise([-1, *visible, len(seq)]):
        start = before + 1
        if start == stop:
            continue
        returned = stop in visible
        anchored = times[start] - times[0] >= 6000
        both = returned and all(seq[stop][2:])
        group = "censored"
        if returned and before != -1:
            elapsed = times[stop] - times[start]
            group = ("brief", "middle", "long")[bisect_right((3500, 12000), elapsed)]
        span = False
        if returned and anchored:
            anchor = bisect_right(times, times[start] - 6000) - 1
            span = seq[stop][1]["playback_frames"] != seq[anchor][1]["playback_frames"]
        expect[group].append(
            dict(
                runs=1,
                unknown=not anchored,
                returned=returned,
                returned_known=returned and anchored,
                return_both=both,
                return_both_known=both and anchored,
                playback_span=span,
            )
        )
    out = summarize(seq)
    for group, runs in expect.items():
        counts = {key: out[f"{group}_{key}"] for key in PER_RUN}
        for key in (
            "runs",
            "unknown",
            "returned",
            "returned_known",
            "return_both",
            "return_both_known",
            "playback_span",
        ):
            assert counts[key] == sum(run[key] for run in runs), (group, key)
        assert (
            counts["return_both_known"] <= counts["return_both"] <= counts["returned"]
        )
        assert (
            counts["return_both_known"]
            <= counts["returned_known"]
            <= counts["returned"]
        )
        assert counts["playback_span"] <= counts["returned_known"]
        anchored = counts["runs"] - counts["unknown"]
        if group == "censored":
            assert counts["returned_known"] == 0
            assert counts["returned"] <= counts["unknown"]
        else:
            assert counts["returned"] == counts["runs"]
            assert counts["returned_known"] == anchored


@pytest.mark.parametrize("spacing", [750, 1000, 1800])
def test_all_single_missing_intervals_and_first_return_shapes(spacing):
    n = 33
    shapes = [(750, None), (None, 750), (1500, 1500), (750, 1500)]
    for start, stop in combinations(range(n + 1), 2):
        seq = sequence(n, spacing)
        gap(seq, start, stop)
        if stop == n:
            # Includes the completely missing series as well as right censoring.
            check_returns(seq)
            continue
        rise(seq, stop, "playback_frames")
        for pc, hf in shapes:
            position(seq, stop, pc, hf)
            check_returns(seq)


def test_several_gaps_count_only_their_first_return_even_at_anchor_boundary():
    seq = sequence(60)
    for start, stop, pair in [
        (0, 1, (None, 750)),
        (2, 5, (1500, 1500)),
        (6, 7, (750, None)),
        (8, 10, (1500, 750)),
        (12, 16, (750, 750)),
        (18, 30, (None, 1500)),
        (32, 49, (750, 1500)),
    ]:
        gap(seq, start, stop)
        position(seq, stop, *pair)
    gap(seq, 50, 60)
    rise(seq, 7, "playback_frames")
    check_returns(seq)
    # The first sample is now 5999ms before the third onset, one ms short.
    shift(seq, 6, -1)
    check_returns(seq)


def invalid(seq):
    with pytest.raises(ValueError, match="^coverage_overlap_invalid$"):
        summarize(seq)


def test_boundaries_and_structure():
    seq = sequence()
    for wrong in (None, tuple(seq), iter(seq), seq[:-1], sequence(1801)):
        invalid(wrong)
    for poll in (
        None,
        list(seq[0]),
        seq[0][:3],
        (*seq[0], "extra"),
        (0, None, 750, 750),
    ):
        invalid([poll, *seq[1:]])
    for spacing in (-1, 0, 749, 1801):
        invalid(sequence(spacing=spacing))
    shift(seq, 0, -800_000)
    for stamp in (True, 0.0, "0", None):
        invalid([(stamp, *seq[0][1:]), *seq[1:]])


def test_unknown_fields_and_malformed_projection_are_not_missing(capsys):
    seq = sequence()
    for bad in (False, True, -750, 0, 749, 751, 750.0, "750", [], 750 << 64):
        for pair in ((bad, None), (None, bad)):
            position(seq, 20, *pair)
            invalid(seq)
    seq = sequence()
    seq[-1][1]["untrusted-text"] = 0
    invalid(seq)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("key", [*COUNTERS, "age_ms"])
def test_counter_types_and_decrease(key):
    for bad in (True, False, None, "1", -1, 1 << 64):
        seq = sequence()
        seq[0][1][key] = bad
        invalid(seq)
    seq = sequence()
    seq[0][1][key] = float(seq[0][1][key])
    invalid(seq)
    del seq[0][1][key]
    invalid(seq)
    seq = sequence()
    seq[-1][1][key] = 2001 if key == "age_ms" else seq[-2][1][key] - 1
    invalid(seq)


def test_healthy_projections_cannot_mask_a_frozen_public_counter_or_a_restart():
    seq = sequence()
    seq[14][1]["frames"] = seq[13][1]["frames"]
    invalid(seq)
    seq = sequence()
    seq[14][1]["frames"] = 0
    gap(seq, 12, 26)
    invalid(seq)
