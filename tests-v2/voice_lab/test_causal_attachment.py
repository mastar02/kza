"""CV162-A. Synthetic votes only, no models or wave metadata."""

from itertools import product

import pytest

import causal_attachment as lab
import causal_stream as bridge
import causal_voice as voice
from experiment import Invalid
import sealed_wire

F = 1280
LOW = 0.5 - 2**-25  # f32 immediately below the opening threshold.
CLOSED = [0.0] * 10 + [0.5, LOW, 0.5] + [LOW] * 14


def _oracle(scores):
    spans = voice.intervals(scores, lead=6, quiet_frames=14, keep=4)
    if not spans:
        return dict(start=None, end=None, observed=None, closed=False, route="none")
    start, end, closed = spans[0]
    return dict(
        start=start,
        end=end,
        observed=end + 10 * F if closed else end,
        closed=closed,
        route="shadow" if closed else "open",
    )


def test_every_prefix_matches_batch_and_a_snapshot_does_not_finish_the_stream():
    for pattern in product((LOW, 0.5), repeat=7):
        scores = [*pattern, *([0.0] * 14), *CLOSED]
        stream = lab._First()
        assert stream.result(None) == lab.attach([], None) == _oracle([])
        for n, score in enumerate(scores, 1):
            stream.push(score)
            expected = _oracle(scores[:n])
            assert stream.result(None) == lab.attach(scores[:n], None) == expected


@pytest.mark.parametrize(
    ("hits", "closed", "stop"),
    [(60, True, 70), (61, False, 80), (82, False, 80)],
)
def test_cap_includes_lead_closure_wins_tie_and_suffix_cannot_reopen(
    hits, closed, stop
):
    # First hit at frame 16, prefix starts at 10. The cap is observed at 90.
    scores = [0.0] * 16 + [1.0] * hits + [0.0] * 14 + CLOSED
    expected = dict(
        start=10 * F,
        end=(10 + stop) * F,
        observed=90 * F,
        closed=closed,
        route="shadow" if closed else "open",
    )
    assert lab.attach(scores[:89], None)["observed"] == 89 * F
    assert lab.attach(scores[:90], None) == lab.attach(scores, None) == expected
    assert expected == _oracle(scores)
    # The FT57-S digest sent to the Rust observer counts whole frames.
    assert bridge.PRESETS[5] == (6, 14, 4)
    assert bridge._trace(scores)[5][0] == [10, 10 + stop, closed, 90]


@pytest.mark.parametrize(
    ("start", "end", "route"),
    [
        (0, 4, "disjoint"),  # touching before, even if also too late
        (17, 20, "disjoint"),  # touching after, inside the observed silence
        (0, 4.5, "late"),
        (5, 12, "late"),  # 27 > 12 + 14
        (5, 12.5, "attached"),  # 27 == ceil(12.5) + 14
        (5, 13, "attached"),
        (16, 17.5, "attached"),
        (0, 20, "attached"),
    ],
)
def test_positive_overlap_and_native_deadline_including_half_frames(start, end, route):
    clip = dict(start=start * F, end=int(end * F))
    assert lab.attach(CLOSED, clip) == dict(
        start=4 * F, end=17 * F, observed=27 * F, closed=True, route=route
    )


def test_no_second_choice_even_when_a_later_interval_would_fit():
    clip = dict(start=32 * F, end=40 * F)
    scores = CLOSED + CLOSED
    _, (lo, hi, closed) = voice.intervals(scores, lead=6, quiet_frames=14, keep=4)
    assert closed and lo < clip["end"] and clip["start"] < hi
    assert lab.attach(scores, clip) == lab.attach(CLOSED, clip)
    assert lab.attach(scores, clip)["route"] == "disjoint"


def test_uncertain_prefix_and_no_interval_precede_native_geometry():
    clip = dict(start=0, end=F)
    assert lab.attach([0.5, 0.0, 0.0, 0.5], clip) == _oracle([])
    assert lab.attach(CLOSED[:-1], clip) == dict(
        start=4 * F, end=26 * F, observed=26 * F, closed=False, route="open"
    )
    assert lab.attach(CLOSED, None)["route"] == "shadow"


def test_interleaved_rooms_keep_their_own_votes_and_only_clip_bounds_matter():
    left, right = lab._First(), lab._First()
    for n, score in enumerate(CLOSED):
        left.push(score)
        right.push(1.0 if n == 11 else 0.0)
    assert right.result(None) == _oracle([])
    for kind, cut, ambiguous in product((1, 5), (False, True), (False, True)):
        clip = dict(
            start=5 * F,
            end=13 * F,
            kind=kind,
            score=0.5,
            rms=0.125,
            matches=1,
            solo=not ambiguous,
            parent=None,
            ambiguous=ambiguous,
            leading_speech_cut=cut,
        )
        sealed_wire._clip(clip, 27)
        before = clip.copy()
        expected = dict(_oracle(CLOSED), route="attached")
        assert lab.attach(CLOSED.copy(), clip) == left.result(clip) == expected
        assert clip == before


@pytest.mark.parametrize("bad", [None, True, {}, (), "0.5", 0.5])
def test_scores_must_be_a_list(bad):
    with pytest.raises(Invalid, match="^cv162_scores$"):
        lab.attach(bad, None)


@pytest.mark.parametrize(
    "bad",
    [None, True, False, 1, "0.5", -0.0, -1.0, 1.25, float("nan"), float("inf"), 0.1],
)
def test_noncanonical_vote_invalidates_even_a_closed_or_capped_stream(bad):
    for prefix in ([], CLOSED, [1.0] * 80):
        with pytest.raises(Invalid, match="^cv162_score$"):
            lab.attach(prefix + [bad], None)


@pytest.mark.parametrize(
    "clip",
    [
        False,
        [],
        {},
        {"start": 0},
        {"end": F},
        {"start": False, "end": F},
        {"start": 0, "end": True},
        {"start": 0.0, "end": F},
        {"start": 0, "end": float("nan")},
        {"start": -F, "end": F},
        {"start": F, "end": F},
        {"start": 2 * F, "end": F},
        {"start": 640, "end": F},
        {"start": 0, "end": F + 1},
    ],
)
def test_invalid_native_geometry_rejected_even_without_votes(clip):
    with pytest.raises(Invalid, match="^cv162_clip$"):
        lab.attach([], clip)
