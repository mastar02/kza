"""Synthetic probes of the CV163-T decision at the exact native end."""

import pytest

from causal_attachment import attach
from causal_leading import choose
from causal_voice import intervals
from experiment import Invalid

F = 1280
HALF = F // 2
HIT = 0.5
LOW = 0.5 - 2**-25
FIRST = [LOW] * 10 + [HIT] * 2 + [LOW] * 14


def _clip(start=10 * F, end=26 * F, **changes):
    return (
        dict(
            start=start,
            end=end,
            matches=1,
            score=0.5,
            rms=0.125,
            kind=1,
            solo=True,
            ambiguous=False,
            leading_speech_cut=False,
            parent=None,
        )
        | changes
    )


def test_missing_publication_gives_no_choice_even_with_a_closed_interval():
    result = choose(FIRST, None)
    assert tuple(result.items()) == (
        ("native", None),
        ("early", None),
        ("bounded", None),
    )


@pytest.mark.parametrize("end", [12 * F, 12 * F + HALF])
def test_only_complete_frames_can_supply_the_second_opening_vote(end):
    prefix = [LOW] * 11 + [HIT]
    native = _clip(end=end)
    expected = dict(native=10 * F, early=10 * F, bounded=10 * F)
    for suffix in ([], [HIT], [HIT] * 90, [LOW] * 14, [float("nan"), None]):
        assert choose(prefix + suffix, native) == expected
    # Give the second vote its entire frame. The same two votes now qualify.
    assert choose(prefix + [HIT], _clip(end=13 * F)) == dict(
        native=10 * F, early=5 * F, bounded=5 * F
    )


@pytest.mark.parametrize("extra,route", [(0, "attached"), (1, "late")])
def test_do_not_wait_for_a_close_at_or_beyond_the_previous_deadline(extra, route):
    scores = [LOW] * 10 + [HIT] * (2 + extra) + [LOW] * 14
    clip = _clip(end=12 * F)
    assert attach(scores, clip)["route"] == route
    assert attach(scores[:12], clip)["route"] == "open"
    result = choose(scores, clip)
    assert tuple(result.items()) == (
        ("native", 10 * F),
        ("early", 4 * F),
        ("bounded", 4 * F),
    )
    assert result == choose(scores[:12], clip)


def test_last_half_frame_cannot_retroactively_remove_positive_overlap():
    # Until frame 26 the interval is open. Its retained end at 16 touches
    # the native start only after the last quiet vote actually arrives.
    half = _clip(16 * F, 25 * F + HALF)
    assert choose(FIRST, half) == dict(native=16 * F, early=4 * F, bounded=16 * F)
    assert choose(FIRST, _clip(16 * F, 26 * F)) == dict(
        native=16 * F, early=16 * F, bounded=16 * F
    )


@pytest.mark.parametrize(
    "start,end,early",
    [
        (1, 26, 1),  # first interval starts later
        (10, 26, 4),  # closes at the last complete native frame
        (15, 26, 4),  # one retained frame overlaps
        (16, 26, 16),  # closed interval only touches
        (79, 90, 0),  # open interval reaches the 80-frame cap
        (80, 90, 80),  # open cap only touches
    ],
)
def test_overlap_is_strict_for_both_open_and_closed_first_spans(start, end, early):
    scores = FIRST if end == 26 else [HIT] * end
    assert choose(scores, _clip(start * F, end * F))["early"] == early * F


def test_half_frame_alone_cannot_overlap_the_available_open_interval():
    clip = _clip(12 * F, 12 * F + HALF)
    assert attach(FIRST[:12], clip)["end"] == clip["start"]
    assert choose(FIRST, clip) == dict(native=12 * F, early=12 * F, bounded=12 * F)


def test_never_pick_a_more_favorable_second_interval():
    scores = FIRST + [LOW] * 4 + [HIT] * 2 + [LOW] * 14
    clip = _clip(27 * F, len(scores) * F)
    assert intervals(scores, lead=6, quiet_frames=14, keep=4) == (
        (4 * F, 16 * F, True),
        (24 * F, 36 * F, True),
    )
    assert choose(scores, clip) == dict.fromkeys(("native", "early", "bounded"), 27 * F)


@pytest.mark.parametrize(
    "change",
    [
        {"kind": 5},
        {"solo": False},
        {"ambiguous": True},
        {"leading_speech_cut": True},
        # Defensive only. A validated first clip cannot have a parent.
        {"parent": 0},
    ],
)
def test_veto_or_nonprimary_never_receives_the_bounded_extension(change):
    clip = _clip(**change)
    scores = FIRST.copy()
    before = clip.copy()
    assert choose(scores, clip) == dict(native=10 * F, early=4 * F, bounded=10 * F)
    assert clip == before and scores == FIRST


@pytest.mark.parametrize(
    "hit,early,bounded", [(9, 3, 10), (10, 4, 4), (11, 5, 5), (15, 9, 9), (16, 10, 10)]
)
def test_all_or_nothing_lead_no_rounding_or_clamping(hit, early, bounded):
    scores = [LOW] * hit + [HIT] * (26 - hit)
    assert choose(scores, _clip()) == dict(
        native=10 * F, early=early * F, bounded=bounded * F
    )


@pytest.mark.parametrize(
    "original,allowed",
    [
        (64000 - 6 * F, True),
        (64000 - 6 * F + HALF, False),
        (64000, False),
        (64000 + HALF, True),
        (112000 - 6 * F, True),
        (112000 - 6 * F + HALF, False),
        (112000, False),
    ],
)
def test_exact_length_limits_preserve_the_native_tail(original, allowed):
    clip = _clip(end=10 * F + original)
    before = clip.copy()
    result = choose(FIRST + [LOW] * 100, clip)
    assert result == dict(
        native=10 * F, early=4 * F, bounded=(4 if allowed else 10) * F
    )
    assert clip == before
    assert clip["end"] - result["bounded"] == original + int(allowed) * 6 * F


@pytest.mark.parametrize("limit", [64_000, 112_000])
def test_budget_charges_only_the_actual_extension(limit):
    scores = [LOW] * 15 + [HIT] * 100
    clip = _clip(end=10 * F + limit - F)
    assert choose(scores, clip) == dict(native=10 * F, early=9 * F, bounded=9 * F)


def test_clipped_lead_at_zero_is_a_real_start_not_missing():
    assert choose([HIT, HIT], _clip(F, 2 * F)) == dict(native=F, early=0, bounded=0)


@pytest.mark.parametrize(
    "bad",
    [
        {"start": HALF},
        {"end": 25 * F + 1},
        {"end": True},
        {"kind": True},
        {"kind": 3},
        {"solo": 1},
        {"ambiguous": 0},
        {"leading_speech_cut": 0},
        {"parent": False},
    ],
)
def test_invalid_local_wire_shape_fails_closed(bad):
    with pytest.raises(Invalid):
        choose(FIRST, _clip(**bad))


def test_missing_or_corrupt_consumed_vote_is_never_filled_in():
    with pytest.raises(Invalid, match="cv163_short"):
        choose(FIRST[:-1], _clip())
    with pytest.raises(Invalid, match="cv162_score"):
        choose(FIRST[:-1] + [float("nan")], _clip())
    with pytest.raises(Invalid, match="cv163_scores"):
        choose(tuple(FIRST), _clip())
