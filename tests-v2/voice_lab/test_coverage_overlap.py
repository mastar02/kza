"""HF522. Invented public counters and two sampled block positions only."""

from copy import deepcopy

import pytest

from coverage_overlap import summarize


COUNTERS = ("frames", "selected", "published", "recovered", "playback_frames")
SLOTS = ("matching", "different", "pc_only", "hf_only", "neither")
TAGS = ("untagged", "recent", "outside")
GROUPS = ("brief", "middle", "long", "censored")
PER_RUN = (
    "runs unknown unknown_after selected published recovered playback "
    "selected_published selected_rescue playback_span return_both return_both_known"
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
        check_runs(out, group, runs=found, return_both=found, return_both_known=found)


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
        return_both=1,
        return_both_known=1,
    )


def test_anchor_uses_elapsed_time_and_near_selection_alone_cannot_imply_an_outcome():
    seq = sequence()
    gap(seq, 10, 12)
    position(seq, 12, None, 750)
    rise(seq, 4, "selected")
    rise(seq, 11, "published", "recovered")
    check_runs(summarize(seq), "brief", runs=1, published=1, recovered=1)
    # Tick 4 now precedes the gap by 5999ms. Use tick 3 as the anchor.
    seq[4] = (seq[4][0] + 1, *seq[4][1:])
    check_runs(
        summarize(seq),
        "brief",
        runs=1,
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
        return_both=2,
        return_both_known=1,
    )
    check_runs(out, "censored", runs=1, unknown_after=1, selected=1, selected_rescue=1)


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
