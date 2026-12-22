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
    _rejected(a, b, 749, 1600)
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
