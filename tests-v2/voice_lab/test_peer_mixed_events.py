"""HF15. Frame and sample oracles with synthetic checks only."""

from collections import Counter
from itertools import groupby, pairwise, product

import pytest

from experiment import Invalid
import peer_mixed_events as ev
from peer_phase_events import Check

F = 1280
N = 25 * F
GAP = "f" * 23 + "ss" + "f" * 25
SHIFT = "ff" + "s" * 50


def _oracle(bands, arm):
    # Offline set packing: reserve the entire current schedule first, then
    # greedily fit the rightmost 25 before each change into uncovered holes.
    slots, used = [], set()
    start = 0
    for _, group in groupby(bands, key=lambda c: c != "x" if arm == "joint" else c):
        end = start + len(list(group))
        if bands[start] != "x":
            for k in range(start + 25, end + 1, 25):
                segment = set(bands[k - 25 : k])
                kind = (
                    "floor"
                    if segment == {"f"}
                    else "soft"
                    if segment == {"s"}
                    else "mixed"
                )
                slots.append((k, k, kind))
                used.update(range(k - 25, k))
        start = end
    if arm == "edge":
        for k in range(25, len(bands)):
            if set(bands[k - 1 : k + 1]) != {"s", "f"} or set(bands[k - 25 : k]) != {
                "s",
                "f",
            }:
                continue
            cells = set(range(k - 25, k))
            if used.isdisjoint(cells):
                slots.append((k, k + 1, "mixed"))
                used.update(cells)
    return tuple(sorted(slots))


def _check_all(bands):
    plans = {}
    for arm in ev.ARMS:
        slots = ev.schedule(bands, arm)
        assert slots == _oracle(bands, arm)
        plans[arm] = set(slots)
        for end, ready, kind in slots:
            assert 25 <= end <= ready <= len(bands)
            assert ready - end == int(kind == "mixed" and arm == "edge")
            assert "x" not in bands[end - 25 : end]
        for a, b in pairwise(slots):
            assert b[0] - a[0] >= 25 and b[1] - a[1] >= 24
    assert plans["current"] <= plans["edge"]
    assert len(plans["edge"]) <= len(plans["joint"])


def test_all_remainder_pairs_and_both_directions():
    assert ev.ARMS == ("current", "edge", "joint")
    assert (ev.FRAME, ev.FRAMES, ev.N, ev.TAIL) == (F, 25, N, 256)
    for (a, b), left, right in product(
        (("f", "s"), ("s", "f")), range(25), range(1, 26)
    ):
        bands = a * (25 + left) + b * right + a * 25
        _check_all(bands)
        extra = set(ev.schedule(bands, "edge")) - set(ev.schedule(bands, "current"))
        k = 25 + left + right
        assert extra == (
            {(k, k + 1, "mixed")} if left + right >= 25 and right < 25 else set()
        )
    assert 0 < ev.schedule.cache_info().maxsize < 10000


def test_causal_prefixes_valid_from_ready_including_cuts_and_long_homogeneous_runs():
    for bands in (
        GAP,
        SHIFT,
        "fs" * 50,
        "sf" * 12 + "xf" * 4 + "s" * 24 + "fs",
        "x" + GAP + "xx" + SHIFT + "x",
        "s" * 750,
    ):
        _check_all(bands)
        for arm in ev.ARMS:
            full = ev.schedule(bands, arm)
            for n in range(len(bands) + 1):
                assert ev.schedule(bands[:n], arm) == tuple(
                    s for s in full if s[1] <= n
                )
    assert ev.schedule("fs" * 25, "edge") == ((25, 26, "mixed"),)
    assert ev.schedule(GAP, "edge") == ((25, 26, "mixed"), (50, 50, "floor"))
    assert ev.schedule(GAP, "joint") == ((25, 25, "mixed"), (50, 50, "floor"))
    assert ev.schedule("s" * 75, "current") == tuple(
        (i, i, "soft") for i in (25, 50, 75)
    )


def test_a_cut_never_triggers_completion_or_reuses_an_earlier_remainder():
    for n in range(25):
        bands = "f" * n + "s" * (25 - n) + "x" + "f" * 24
        _check_all(bands)
        assert len(ev.schedule(bands, "edge")) == int(n == 0)
        for a in ev.ARMS:
            split = "s" * n + "x" + "s" * 24
            assert ev.schedule(split, a) == ()
            assert ev.schedule(split + "s", a) == ((n + 26, n + 26, "soft"),)
    for n in range(1, 25):
        # A switch after 24 current frames remains ineligible across the cut.
        _check_all("sf" * n + "x" + "s" * 24 + "fs" * 17)


def test_one_check_per_distinct_end_and_no_use_of_the_transition_frame():
    calls = []

    def lookup(delta):
        calls.append(delta)
        return Check(True)

    t = ev.classify(GAP, 0, 50 * F, lookup)
    assert calls == [N, 2 * N]
    assert t["current_first_ready_frame_sum"] == 50
    assert t["edge_first_ready_frame_sum"] == 26
    assert t["joint_first_ready_frame_sum"] == 25
    assert t["edge_advance_frames"] == 24 and t["joint_advance_frames"] == 25
    for a in ("edge", "joint"):
        assert t[a + "_earlier"] == t[a + "_both_hit"] == t[a + "_mixed"] == 1
        assert t[a + "_positive"] == 2 and t[a + "_hit"] == 1
    t = ev.classify(GAP[:26], N, F, lambda d: Check(True))
    assert t["edge_no_contact"] == t["edge_positive_outside"] == 1
    assert t["current_no_opportunity"] == 1 and not t["edge_hit"]


@pytest.mark.parametrize(
    "start,length,hit,tail",
    [
        (-2, 2, 0, 0),
        (-2, 3, 1, 0),
        (N - 257, 1, 1, 0),
        (N - 256, 257, 0, 1),
        (N - 1, 1, 0, 1),
        (N, 1, 0, 0),
        (N + 1, 1, 0, 0),
    ],
)
def test_half_open_mark_and_sixteen_unscored_milliseconds(start, length, hit, tail):
    t = ev.classify("f" * 25, start, length, lambda _: Check(True, True, True))
    for a in ev.ARMS:
        k = a + "_"
        assert (
            t[k + "observed"]
            == t[k + "padded"]
            == t[k + "all_zero"]
            == t[k + "any_hit"]
            == 1
        )
        assert t[k + "hit"] == t[k + "touching"] == hit
        assert t[k + "tail_only"] == tail
        assert (
            t[k + "no_contact"]
            == t[k + "outside_hit"]
            == t[k + "positive_outside"]
            == 1 - hit
        )
        assert t[k + "first_ready_frame_sum"] == 25 * hit


def test_gains_losses_and_order_are_not_masked_by_the_same_number_of_hits():
    gained = ev.classify(SHIFT, 0, F, lambda _: Check(True))
    lost = ev.classify(SHIFT, 51 * F, F, lambda _: Check(True))
    tally = Counter(gained)
    tally.update(lost)
    assert tally["joint_gained"] == tally["joint_lost"] == 1
    assert tally["current_hit"] == tally["joint_hit"] == 1
    assert not tally["edge_gained"] and not tally["edge_lost"]
    later = ev.classify(SHIFT, 25 * F, F, lambda _: Check(True))
    assert later["joint_later"] == 1 and later["joint_advance_frames"] == -23
    assert (
        later["joint_positive_outside"] == 1
        and later["joint_first_ready_frame_sum"] == 50
    )
    assert later["current_first_ready_frame_sum"] == 27


def test_outside_only_and_unmarked_controls_are_distinct():
    for positive_at, change in ((25, "new"), (27, "lost")):

        def lookup(delta):
            return Check(delta == positive_at * F)

        control = ev.classify(SHIFT, 0, 0, lookup)
        assert control["controls"] == control[f"joint_{change}_control_hit"] == 1
        assert not control["marked"]
        # Place a one-sample mark outside the run, leaving all positives unmarked.
        outside = ev.classify(
            SHIFT, -F, 1, lookup=lambda d: Check(d - F == positive_at * F)
        )
        assert outside["marked"] == outside[f"joint_{change}_outside_hit"] == 1
        for a in ev.ARMS:
            assert (
                not control[a + "_positive_outside"] and not outside[a + "_control_hit"]
            )
            assert not control[a + "_hit"] and not outside[a + "_hit"]
            assert not control[a + "_first_ready_frame_sum"]
            assert not control[a + "_gained"] and not control[a + "_lost"]


def test_unavailable_remains_missing_and_a_subsequent_hit_keeps_its_own_time():
    t = ev.classify(GAP, 0, 2 * N, lambda d: Check(True if d == N else None))
    assert (
        t["current_incomplete"] == t["edge_gained_incomplete"] == t["edge_gained"] == 1
    )
    assert not t["current_negative"] and not t["edge_incomplete"]
    assert t["edge_opportunities"] == 2 and t["edge_unavailable"] == 1
    t = ev.classify(GAP, 0, 2 * N, lambda d: Check(None if d == N else True))
    assert t["edge_hit"] == 1 and t["edge_first_ready_frame_sum"] == 50
    t = ev.classify(SHIFT, 0, 3 * N, lambda d: Check(None if d % N == 0 else True))
    assert t["joint_incomplete"] == t["joint_lost_incomplete"] == t["joint_lost"] == 1
    assert t["joint_unavailable"] == 2 and not t["joint_observed"]
    assert not t["joint_negative"] and not t["joint_no_contact"]


def test_exhaustive_denominators_and_no_phantom_exposure():
    total = Counter()
    for bands, start, length in product(
        ("", "x" * 75, GAP, SHIFT, "fs" * 50, "f" * 25 + "x" + "s" * 50),
        (-F, 0, N, 2 * N),
        (0, 1, 4 * N),
    ):
        for answers in product((None, False, True), repeat=3):
            t = ev.classify(
                bands, start, length, lambda d: Check(answers[(d // F) % 3])
            )
            total.update(t)
    assert total["events"] == total["marked"] + total["controls"] == 1944
    fields = {"events", "marked", "controls"}
    for arm in ev.ARMS:
        k = arm + "_"
        fields.update(k + f for f in ev.COUNTS)
        assert (
            total[k + "opportunities"]
            == total[k + "unavailable"] + total[k + "observed"]
        )
        assert total[k + "opportunities"] == sum(
            total[k + f] for f in ("floor", "soft", "mixed")
        )
        assert total["events"] == sum(
            total[k + f]
            for f in (
                "hit",
                "control_hit",
                "no_opportunity",
                "incomplete",
                "no_contact",
                "negative",
            )
        )
        if arm != "current":
            fields.update(k + f for f in ev.PAIR)
            assert (
                total[k + "hit"] + total[k + "lost"]
                == total["current_hit"] + total[k + "gained"]
            )
            for label in ("outside_hit", "control_hit"):
                assert (
                    total[k + label] + total[k + "lost_" + label]
                    == total["current_" + label] + total[k + "new_" + label]
                )
    assert (
        total["edge_lost"]
        == total["edge_later"]
        == total["edge_lost_control_hit"]
        == total["edge_lost_outside_hit"]
        == 0
    )
    assert set(total) <= fields


@pytest.mark.parametrize("bad", ["F", "X", "x\n", "?", "f" * 75 + " ", None, True, 42])
def test_invalid_band_or_arm_is_not_a_cut(bad):
    with pytest.raises(Invalid):
        ev.schedule(bad, "edge")
    with pytest.raises(Invalid):
        ev.schedule("", bad)


def test_invalid_marks_and_observations_fail_closed():
    for s, n in ((1.0, F), (True, 2), (0, False), (0, -1), (0, 1.0)):
        with pytest.raises(Invalid, match="hf15_case"):
            ev.classify("f" * 25, s, n, lambda _: Check(True))
    for value in (
        None,
        1,
        True,
        Check(1),
        Check(False, padded=1),
        Check(True, silent=None),
    ):
        with pytest.raises(Invalid, match="hf15_check"):
            ev.classify("f" * 25, 0, F, lambda _: value)


def test_peer_phase_lookup_reuses_an_identical_window_without_discarding_logical_counts():
    import numpy as np
    import peer_phase as phase

    # One all-zero waveform and one synthetic VAD series, no model.
    pool = phase.Pool(prior=bytes(phase.STRIDE))
    src = np.zeros(N, dtype="<f4")
    voice = phase._voice(pool, 0, src, 0, 1)
    control = phase._control(pool, 1, src.astype("<i2"))
    a = ev.classify("fs" * 25, 0, 1, voice)
    b = ev.classify("fs" * 25, 0, 0, control)
    assert a["joint_padded"] == 1 and not b["joint_padded"]
    for t in (a, b):
        assert t["current_no_opportunity"] == 1
        assert t["edge_negative"] == t["edge_all_zero"] == 1
        assert t["joint_observed"] == t["joint_all_zero"] == 2
        assert not t["joint_unavailable"] and t["joint_negative"] == 1
    logical = sum(t[arm + "_opportunities"] for arm in ev.ARMS for t in (a, b))
    report = pool.receipt(logical)
    assert logical == 6 and report["unique_windows"] == 1 and report["reused"] == 5
