"""AR378. Generated levels on four aligned synthetic frame clocks."""

from itertools import permutations

import numpy as np
import pytest

import array_challenge
from array_rivals import assess
from experiment import Invalid
from test_array_objection import F, _inputs, _next, _scene, _voice


ZERO = dict(
    eligible=False, relative=False, joint=False, one=False, two=False, short=False
)
CLEAR = dict(ZERO, eligible=True)
ONE = dict(CLEAR, relative=True, joint=True, one=True)
TWO = dict(ONE, two=True)


def _data(scene=None, at=28):
    if scene is None:
        scene = _scene()
        for r, level in enumerate((0.02, 0.04, -0.04)):
            _voice(scene, r, 20, level)
    mixes, vads, active, winner, at = _inputs(scene, at)
    event = dict(
        winner=winner,
        start=0,
        samples=len(mixes[0]),
        solo=False,
        clipped=False,
        ambiguous=False,
        recovered=False,
    )
    return dict(detected=active, events=[event]), mixes, [[at], [], [], []], vads


def _check(data, expected):
    slot, mixes, hits, vads = data
    # AR228 uses profile only to name its reporting stratum. The candidate
    # receives neither that stratum nor any ground truth.
    stamp = array_challenge._observe(dict(slot, profile="tie"), mixes, hits, vads)[1]
    result = assess(*data)
    assert result == expected
    assert all(type(bit) is bool for bit in result.values())
    assert {k: result[k] for k in ("eligible", "relative", "joint")} == (
        stamp or dict(eligible=False, relative=False, joint=False)
    )
    assert (
        assess(dict(slot, clock_ok=True, objection=stamp), mixes, hits, vads) == result
    )


@pytest.mark.parametrize(
    ("start", "expected"), [(17, ONE), (18, TWO), (20, TWO), (22, ONE)]
)
def test_every_role_must_share_one_frame(start, expected):
    scene = _scene()
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 18, 0.04)
    _voice(scene, 2, start, -0.04)
    _check(_data(scene), expected)


@pytest.mark.parametrize(
    ("start", "expected"), [(12, ONE), (13, TWO), (29, TWO), (30, ONE)]
)
def test_second_rival_cannot_borrow_before_w_minus_15_or_after_w_plus_3(
    start, expected
):
    scene = _scene()
    anchor = 13 if start < 20 else 29
    _voice(scene, 0, anchor, 0.02)
    _voice(scene, 1, anchor, 0.04)
    _voice(scene, 2, start, 0.04)
    _check(_data(scene), expected)


def test_two_rivals_meeting_only_outside_the_winners_triples_do_not_corroborate():
    scene = _scene()
    for start in (18, 24):
        _voice(scene, 0, start, 0.02)
    _voice(scene, 1, 20, 0.04)
    _voice(scene, 2, 22, 0.04)
    _check(_data(scene), ONE)


def test_long_run_cannot_corroborate_itself_but_a_later_role_can():
    scene = _scene()
    _voice(scene, 0, 18, 0.02, length=8)
    _voice(scene, 1, 18, 0.04, length=8)
    _voice(scene, 3, 25, 0.04)
    _check(_data(scene), TWO)
    scene[1][3][26] = 0.0
    _check(_data(scene), ONE)


def test_do_not_combine_relative_and_absolute_across_roles_or_triples():
    scene = _scene((0.002, 0.02, 0.006, 0.002))
    # For role 1 the low samples still set p20 at 13, but no longer at W.
    scene[0][1][: 4 * F] = 0.001
    for start in (13, 28):
        _voice(scene, 0, start, 0.02)
    _voice(scene, 1, 13, 0.018)  # relative only
    _voice(scene, 1, 28, 0.04)  # absolute only
    _voice(scene, 2, 13, 0.04)  # absolute only
    _check(_data(scene), dict(CLEAR, relative=True))


def test_unshared_peak_of_winner_still_sets_the_bound():
    scene = _scene()
    _voice(scene, 0, 14, 0.05)
    _voice(scene, 0, 25, 0.01)
    for r in (1, 2):
        _voice(scene, r, 25, 0.04)
    _check(_data(scene), CLEAR)


@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("step", [-1, 0, 1])
def test_both_rivals_must_reach_each_f32_bound(raw, step):
    # Exact binary denominators isolate one bound at a time.
    den = 2 ** (-9 if raw else -7)
    scene = _scene((2**-8 / 1.8, 2**-8 / 1.8, den / 1.8, 0.002))
    bound = float(np.sqrt(np.float32(2))) * (2**-5 if raw else 2**-4)
    _voice(scene, 0, 20, 2**-5)
    _voice(scene, 1, 20, 0.5)
    _voice(scene, 2, 20, _next(bound, step) if step else bound)
    _check(_data(scene), ONE if step < 0 else TWO)


@pytest.mark.parametrize("score", [_next(0.5, 0), 0.5, _next(0.5, 1)])
def test_vad_half_inclusive_in_winner_and_rival(score):
    data = _data()
    data[3][2][21] = score
    _check(data, TWO if score >= 0.5 else ONE)
    data[3][0][21] = score
    _check(data, TWO if score >= 0.5 else ZERO)


@pytest.mark.parametrize("first", [0, 31, 32, 35])
def test_only_preexisting_rule_excludes_hits_after_three(first):
    slot, mixes, hits, vads = _data()
    hits[0].append(33)  # W is the first crossing, even when one arrives later.
    for role in (1, 2):
        hits[role] = [first]
        slot["detected"][role] = True
    expected = dict(CLEAR, one=first > 31, two=first > 31)
    _check((slot, mixes, hits, vads), expected)


def test_permutations_of_roles_preserve_a_single_causal_objection():
    slot, mixes, hits, vads = _data()
    hits[1], hits[2] = [31, 33], [32]
    for perm in permutations(range(4)):
        times = tuple(hits[r] for r in perm)
        event = dict(slot["events"][0], winner=perm.index(0))
        projected = dict(detected=list(map(bool, times)), events=[event])
        data = projected, [mixes[r] for r in perm], times, tuple(vads[r] for r in perm)
        _check(data, dict(CLEAR, one=True))


@pytest.mark.parametrize("delta", [-640, 0, 640])
def test_publication_must_include_last_frame_in_full_for_new_bits_only(delta):
    slot, mixes, hits, vads = _data()
    # The publication can start after W-15. The window belongs to the mix.
    slot["events"][0].update(start=15 * F, samples=17 * F + delta, solo=True)
    expected = dict(ONE, one=False, short=True) if delta < 0 else TWO
    _check((slot, mixes, hits, vads), expected)


@pytest.mark.parametrize(
    ("at", "expected"), [(14, ZERO), (15, TWO), (16, dict(ZERO, short=True))]
)
def test_missing_context_and_exact_19_frame_window(at, expected):
    scene = _scene(n=19)
    for r, level in enumerate((0.02, 0.04, 0.04)):
        _voice(scene, r, 10, level)
    _check(_data(scene, at), expected)


@pytest.mark.parametrize(
    "reason", ["unpublished", "multiple", "ambiguous", "recovered", "clipped"]
)
def test_no_fallback_to_another_event_or_vote(reason):
    data = _data()
    events = data[0]["events"]
    events[0]["samples"] = 29 * F
    if reason == "unpublished":
        events.clear()
    elif reason == "multiple":
        events.append(dict(events[0]))
    else:
        events[0][reason] = True
    _check(data, ZERO)


def test_rejected_clock_abstains_even_with_empty_winner_trace_or_short_interval():
    slot, mixes, hits, vads = _data()
    slot.update(clock_ok=False, objection=None)
    assert assess(slot, mixes, hits, vads) == ZERO
    hits[0].clear()
    slot["events"][0]["samples"] = 29 * F
    assert assess(slot, mixes, hits, vads) == ZERO
    slot["objection"] = dict(eligible=False, relative=False, joint=False)
    with pytest.raises(Invalid, match="ar378_previous"):
        assess(slot, mixes, hits, vads)


@pytest.mark.parametrize(
    "field", ["eligible", "relative", "joint", "missing", "extra", "alias", "none"]
)
def test_supplied_historical_stamp_must_match_exactly(field):
    slot, mixes, hits, vads = _data()
    stamp = dict(eligible=True, relative=True, joint=True)
    if field == "missing":
        del stamp["joint"]
    elif field == "extra":
        stamp["one"] = True
    elif field == "alias":
        stamp["joint"] = 1
    elif field == "none":
        stamp = None
    else:
        stamp[field] = False
    with pytest.raises(Invalid, match="ar378_previous"):
        assess(dict(slot, objection=stamp), mixes, hits, vads)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (dict(winner=1), "winner"),
        (dict(winner=False), "winner"),
        (dict(winner=4), "winner"),
        (dict(start=1, samples=32 * F), "interval"),
        (dict(start=29 * F, samples=F), "interval"),
        (dict(samples=28 * F), "interval"),
        (dict(samples=37 * F), "interval"),
        (dict(samples=30 * F + 1), "interval"),
        (dict(start=False), "interval"),
        (dict(clipped=0), "event"),
        (dict(recovered=None), "event"),
    ],
)
def test_invalid_publication(change, reason):
    data = _data()
    data[0]["events"][0].update(change)
    with pytest.raises(Invalid, match="ar378_" + reason):
        assess(*data)


@pytest.mark.parametrize(
    "track", [[28, 28], [29, 28], [36], [-1], [True], [28.0], (28,)]
)
def test_invalid_crossings(track):
    data = _data()
    data[2][0] = track
    with pytest.raises(Invalid, match="ar378_crossings"):
        assess(*data)


def test_bad_detection_clock_or_acoustic_inputs():
    slot, mixes, hits, vads = _data()
    with pytest.raises(Invalid, match="ar378_slot"):
        assess(dict(slot, clock_ok=1), mixes, hits, vads)
    with pytest.raises(Invalid, match="ar378_detected"):
        assess(slot, mixes, [[28], [32], [], []], vads)
    with pytest.raises(Invalid, match="ar378_tracks"):
        assess(slot, mixes, hits[:-1], vads)
    with pytest.raises(Invalid, match="ar228_pcm"):
        assess(slot, [mixes[0].copy(), *mixes[1:]], hits, vads)
    vads[1][0] = float("nan")
    with pytest.raises(Invalid, match="ar228_vad"):
        assess(slot, mixes, hits, vads)
