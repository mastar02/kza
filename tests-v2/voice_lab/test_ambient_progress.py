"""AM552. Synthetic AM1 totals and invented public brackets only."""

import pytest

import ambient_cross as cross
from ambient_progress import delta

_ERROR = "^ambient_progress_invalid$"


def _row(n=750, **counts):
    ambient = cross._fill(n, cross._Ambient(**counts))
    return {"measured_frames": n, **ambient._asdict()}


def _plus(left, step):
    return {k: left[k] + step[k] for k in left}


def _rejected(left, right, start=5000, end=5012):
    with pytest.raises(ValueError, match=_ERROR):
        delta(left, right, start, end)


def test_actual_wire_decoder_repeated_and_adjacent_blocks(capsys):
    reader, _ = cross._sources()

    def decode(row):
        pack = cross.mixed._scalars
        wire = pack((row["measured_frames"],)) + cross.mixed._message(
            13, pack(tuple(row[k] for k in reader["_AMBIENT"]))
        )
        return reader["coverage_block"](wire, ambient=True)

    initial = _row(unknown=1, opened=1, ongoing=16)
    step = _row(
        opened=5,
        ongoing=44,
        published=1,
        unsent=1,
        too_short=2,
        near_minimum=1,
        bridgeable_pairs=1,
        cooldown=6,
        cooldown_voice=3,
        level_rejected=5,
        excluded=2,
        interrupted=1,
    )
    latest = _plus(initial, step)
    a, b = decode(initial), decode(latest)
    assert delta(a, decode(initial), 5010, 5022) is None
    result = delta(a, dict(reversed(b.items())), 5020, 5031)
    assert result == dict(step, open_before=1, open_after=1)
    assert all(type(n) is int for n in result.values())
    assert a == initial and b == latest
    assert capsys.readouterr() == ("", "")


def test_endpoint_checks_follow_the_am1_synthetic_oracle():
    # An invalid endpoint cannot be accepted as a repeat. Exercise the AM1
    # subsets, exact cost boundaries, initial unknown and opening balance.
    for examples in (cross._blocks(750), cross._limits()):
        for label, counts, valid in examples:
            row = _row(**counts._asdict())
            if valid:
                assert delta(row, row.copy(), 5000, 5012) is None, label
            else:
                _rejected(row, row.copy())


@pytest.mark.parametrize(
    "cost,terminal",
    [
        (16, dict(published=1)),
        (16, dict(unsent=1)),
        (7, dict(too_short=1)),
        (13, dict(too_short=1, near_minimum=1)),
    ],
)
def test_a_pending_segment_can_spend_only_its_closing_frame(cost, terminal):
    left = _row(unknown=1, opened=1, ongoing=cost)
    step = _row(ongoing=1, **terminal)
    assert delta(left, _plus(left, step), 5000, 5012) == dict(
        step, open_before=1, open_after=0
    )


def test_pair_can_cross_a_boundary_and_cannot_spend_a_prior_short_twice():
    # Nine votes then eight quiet frames. The next short can need just one
    # vote and eight quiet frames. Count only the new closure and one pair.
    left = _row(unknown=1, opened=1, ongoing=16, too_short=1, near_minimum=1)
    step = _row(opened=1, ongoing=8, too_short=1, bridgeable_pairs=1)
    right = _plus(left, step)
    assert delta(left, right, 5000, 5012) == dict(step, open_before=0, open_after=0)
    # Carry both a possible unmatched short and a pending second opening.
    pending = _row(unknown=1, opened=2, ongoing=23, too_short=1, near_minimum=1)
    last = _row(ongoing=1, too_short=1, bridgeable_pairs=1)
    assert delta(pending, _plus(pending, last), 5000, 5012) == dict(
        last, open_before=1, open_after=0
    )
    _rejected(right, _plus(right, step))


def test_gap_can_censor_the_prior_opening_without_observing_a_new_one():
    left = _row(unknown=1, opened=1)
    gap = _row(unknown=1, censored=1, ongoing=6)
    right = _plus(left, gap)
    assert delta(left, right, 5000, 5012) == dict(gap, open_before=1, open_after=0)
    restart = _row(opened=1)
    assert delta(right, _plus(right, restart), 5012, 5800) == dict(
        restart, open_before=0, open_after=1
    )


@pytest.mark.parametrize(
    "step",
    [
        dict(cooldown_voice=1),
        dict(near_minimum=1),
        dict(interrupted=1),
        dict(censored=1),
        dict(opened=1, too_short=1, ongoing=24, bridgeable_pairs=2),
        dict(opened=1, too_short=2, ongoing=8),
        dict(opened=1, published=1, unsent=1, ongoing=17),
        dict(too_short=1),
    ],
)
def test_valid_totals_cannot_lend_a_prior_budget_to_an_impossible_step(step):
    left = _row(unknown=2, cooldown=1, excluded=1, opened=4, ongoing=100, too_short=3)
    right = _plus(left, _row(**step))
    assert delta(left, left.copy(), 5000, 5012) is None
    assert delta(right, right.copy(), 5000, 5012) is None
    _rejected(left, right)


def test_hidden_partial_and_one_frame_in_flight_bound_the_difference():
    a = _row(unknown=1)
    b = _row(2250, unknown=1)
    # At most 749 already measured plus the frame captured before inference.
    assert delta(a, b, 5000, 5750) == dict(_row(1500), open_before=0, open_after=0)
    _rejected(a, b, 5000, 5749)
    # Quicker polls can still straddle a block boundary.
    c = _row(1500, unknown=1)
    assert delta(a, c, 5000, 5001)["measured_frames"] == 750
    _rejected(b, c)


def test_rebuilt_counter_cannot_be_ruled_out_at_the_budget_boundary():
    a = _row(unknown=1)
    b = _row(1500, unknown=1)
    assert delta(a, a.copy(), 5000, 5748) is None
    _rejected(a, a.copy(), 5000, 5749)
    assert delta(a, b, 5000, 6498)["measured_frames"] == 750
    _rejected(a, b, 5000, 6499)
    _rejected(a, b, 900, 1499)


def test_missing_blocks_same_position_drift_and_counter_resets_end_a_series():
    a = _row(unknown=1, opened=1, ongoing=17, published=1)
    _rejected(None, a)
    _rejected(a, None)
    _rejected(None, None)
    # Extra class counts can move without changing the frame partition.
    _rejected(_row(unknown=1, opened=1, ongoing=17), a)
    _rejected(a, _row(1500, unknown=1))
    _rejected(a, _row(1499, unknown=1))
    _rejected(_row(), _row(1500, unknown=1))


@pytest.mark.parametrize("bad", [True, 1.0, -1, 1 << 64, None, "1"])
def test_strict_numbers_and_closed_fields_on_both_sides(bad):
    good = _row(unknown=1)
    for key in good:
        altered = {**good, key: bad}
        _rejected(altered, good)
        _rejected(good, altered)
    _rejected(good, good, bad, 5000)
    _rejected(good, good, 5000, bad)


def test_closed_input_schema_and_progress_required():
    good = _row(unknown=1)
    for bad in (
        [],
        {**good, "other": 0},
        {k: v for k, v in good.items() if k != "cooldown_voice"},
        {**good, "measured_frames": 0},
    ):
        _rejected(bad, good)
        _rejected(good, bad)
    for start, stop in ((5000, 5000), (5000, 4999), ((1 << 64) - 2, (1 << 64) - 1)):
        _rejected(good, good, start, stop)


@pytest.mark.parametrize("ongoing", [0, 1, 149, 750])
def test_a_witnessed_opening_cannot_remain_pending_for_a_whole_block(ongoing):
    left = _row(unknown=6, opened=1)
    right = _plus(left, _row(ongoing=ongoing))
    assert delta(right, right.copy(), 5000, 5012) is None
    _rejected(left, right)


def test_interruption_can_resolve_a_pending_opening_without_any_more_ongoing():
    left = _row(unknown=1, opened=1)
    step = _row(excluded=1, interrupted=1)
    assert delta(left, _plus(left, step), 5000, 5012) == dict(
        step, open_before=1, open_after=0
    )


@pytest.mark.parametrize("unknown", [0, 1])
def test_ongoing_can_include_a_missed_start_but_each_segment_is_bounded(unknown):
    # The last unknown on the left can conceal a segment already in progress.
    # One more unknown inside the delta can hide one more opening.
    left = _row(unknown=2)
    limit = 149 * (1 + unknown)
    step = _row(unknown=unknown, ongoing=limit)
    assert delta(left, _plus(left, step), 5000, 5012) == dict(
        step, open_before=0, open_after=0
    )
    _rejected(left, _plus(left, _row(unknown=unknown, ongoing=limit + 1)))
    _rejected(left, _plus(left, _row(ongoing=750)))


@pytest.mark.parametrize(
    "prior,pending,short,near,pairs,published,minimum",
    [
        # Pending closes against the prior short. Both members of the
        # second pair must pay for their votes in this interval.
        (1, 1, 3, 0, 2, 0, 25),
        # A published terminal instead of that short cannot inherit the pair.
        (1, 1, 1, 0, 1, 1, 18),
        # No prior short. A non-near pending segment has at most six votes.
        (0, 1, 2, 0, 1, 0, 12),
        (0, 1, 2, 1, 1, 0, 9),
        (0, 1, 2, 2, 1, 0, 15),
        # A non-near completed carry also needs a mate with at least four votes.
        (1, 0, 1, 0, 1, 0, 11),
        (1, 0, 1, 1, 1, 0, 14),
    ],
)
def test_only_one_pair_can_cross_an_edge(
    prior, pending, short, near, pairs, published, minimum
):
    left = _row(unknown=2, opened=prior + pending, too_short=prior, ongoing=100)
    values = dict(
        opened=short + published - pending,
        too_short=short,
        near_minimum=near,
        bridgeable_pairs=pairs,
        published=published,
    )
    step = _row(**values, ongoing=minimum)
    assert delta(left, _plus(left, step), 5000, 5012) == dict(
        step, open_before=pending, open_after=0
    )
    for insufficient in range(minimum):
        right = _plus(left, _row(**values, ongoing=insufficient))
        assert delta(right, right.copy(), 5000, 5012) is None
        _rejected(left, right)


def test_public_pre_overrun_needs_a_new_baseline_and_guarded_count():
    first = _row(unknown=1)
    next_block = _row(1500, unknown=1)
    # A delayed call could have crossed the first boundary after PRE=749.
    _rejected(first, next_block, 749, 1600)
    _rejected(first, first.copy(), 749, 800)
    assert delta(first, first.copy(), 750, 800) is None
    assert delta(first, next_block, 750, 1600) == dict(
        _row(), open_before=0, open_after=0
    )
    # A separate fresh bracket that already fits the block can start anew.
    assert delta(first.copy(), next_block, 790, 1600)["measured_frames"] == 750
    _rejected(first, first, 0, 800)
    top = (1 << 64) - 2
    assert delta(first, first.copy(), top - 1, top) is None


def test_decoded_types_exclude_mapping_number_and_key_subclasses():
    class Counts(dict):
        pass

    class Counter(int):
        pass

    class Key(str):
        pass

    row = _row(unknown=1)
    for value in (
        Counts(row),
        row | {"unknown": Counter(1)},
        {Key(k): v for k, v in row.items()},
    ):
        _rejected(row, value)
        _rejected(value, row)
    _rejected(row, row, Counter(5000), 5012)
    _rejected(row, row, 5000, Counter(5012))


def test_bad_endpoint_cannot_hide_in_a_balanced_difference():
    # The first ever unknown cannot censor a witnessed opening.
    invalid = _row(unknown=1, opened=1, censored=1)
    valid = _row(1500, unknown=2, opened=1, censored=1)
    _rejected(invalid, valid)
    # Only the right block claims two pending openings.
    _rejected(_row(unknown=1), _row(1500, unknown=1, opened=2))


@pytest.mark.parametrize("ongoing", [1, 141])
def test_startup_unknown_cannot_supply_an_unseen_segment_a_block_later(ongoing):
    # Both endpoints pass the wire budget. The first predecessor is always
    # unknown. That opportunity predates the left edge by at least 749 frames.
    left = _row(unknown=1, opened=1, too_short=1, ongoing=8)
    right = _plus(left, _row(ongoing=ongoing))
    assert delta(right, right.copy(), 5000, 5012) is None
    _rejected(left, right, 5000, 5800)


@pytest.mark.parametrize(
    "ongoing,terminal",
    [(7, "too_short"), (16, "published"), (16, "unsent")],
)
def test_hidden_close_adds_ongoing_but_never_a_terminal(ongoing, terminal):
    # A later unknown can hide a start. Only a witnessed opening can
    # contribute a counted terminal, even when the last frame is observed.
    left = _row(unknown=2, ongoing=ongoing)
    observed = _row(ongoing=1)
    assert delta(left, _plus(left, observed), 5000, 5800) == dict(
        observed, open_before=0, open_after=0
    )
    _rejected(left, _plus(left, observed | {terminal: 1}))
    # Adding an unrelated opening makes the cumulative totals balance but
    # cannot give a new closure the earlier hidden segment's frames.
    forged = _plus(left, _row(opened=1, ongoing=1, **{terminal: 1}))
    assert delta(forged, forged.copy(), 5000, 5012) is None
    _rejected(left, forged)


def test_many_hidden_starts_can_produce_750_ongoing_in_the_total():
    # Five starts behind gaps each add 125 ongoing, including an uncounted
    # unsent closure. The last, witnessed start adds 125 and stays open.
    # The first hidden segment already contributed five before the edge.
    left = _row(unknown=2, ongoing=5)
    right = _row(1500, unknown=6, opened=1, ongoing=750)
    step = _row(unknown=4, opened=1, ongoing=745)
    assert delta(left, right, 5000, 5800) == dict(step, open_before=0, open_after=1)


def test_gap_censors_at_once_then_a_later_pending_opening_can_close_unsent():
    # One gap between measured observations, then an uninterrupted next
    # block. The first unresolved opening never receives a terminal twice.
    first = _row(unknown=1, opened=1)
    gap = _row(unknown=1, censored=1)
    second = _plus(first, gap)
    assert delta(first, second, 5000, 5800) == dict(gap, open_before=1, open_after=0)
    opening = _row(opened=1, ongoing=16)
    third = _plus(second, opening)
    assert delta(second, third, 5790, 6550) == dict(
        opening, open_before=0, open_after=1
    )
    terminal = _row(ongoing=1, unsent=1)
    fourth = _plus(third, terminal)
    assert delta(third, fourth, 6540, 7300) == dict(
        terminal, open_before=1, open_after=0
    )


def test_missing_initial_unknown_cannot_explain_later_ongoing():
    missing = _row(opened=1, too_short=1, ongoing=8)
    _rejected(missing, _plus(missing, _row(ongoing=141)))


@pytest.mark.parametrize("start", [dict(unknown=1), dict(opened=1, published=1)])
def test_one_new_start_can_supply_exactly_149_ongoing_without_carry(start):
    left = _row(unknown=1)
    step = _row(ongoing=149, **start)
    assert delta(left, _plus(left, step), 5000, 5800) == dict(
        step, open_before=0, open_after=0
    )
    _rejected(left, _plus(left, _row(ongoing=150, **start)))
