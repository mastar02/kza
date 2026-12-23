"""Synthetic S16LE only. The expected boundary values are literal IEEE-754 bits."""

from collections import OrderedDict
from copy import deepcopy
from struct import pack, unpack

import pytest

from background_frames import measure
from bridge_proof_inputs import FRAME as F
from experiment import Invalid
from transfer_acoustics import Frame


def pcm(*levels, size=F):
    return b"".join(pack("<h", level) * size for level in levels)


def frames(*votes):
    return tuple(Frame(p, 0.875, 0.625, 0.25) for p in votes)


def interval(start, end, kind=1):
    return dict(
        start=start,
        end=end,
        kind=kind,
        score=0.875 if kind == 1 else 0.625,
        rms=0.125,
        solo=True,
        leading_speech_cut=False,
        shadow="" if kind == 1 else "synthetic",
        shadow_ms=21,
        command_tail="quiet",
    )


def result(voice, middle, background, *, silent=False, partial=False, ambiguous=False):
    return dict(
        partial=partial,
        ambiguous=ambiguous,
        silent=silent,
        voice=voice,
        middle=middle,
        background=background,
    )


@pytest.mark.parametrize(
    "bits,expected",
    [
        (0x3E4CCCCC, (0, 0, 1)),
        (0x3E4CCCCD, (0, 1, 0)),
        (0x3E4CCCCE, (0, 1, 0)),
        (0x3EFFFFFF, (0, 1, 0)),
        (0x3F000000, (1, 0, 0)),
        (0x3F000001, (1, 0, 0)),
    ],
)
def test_adjacent_vad_on_either_side_of_each_native_boundary(bits, expected):
    vote = unpack("<f", pack("<I", bits))[0]
    assert measure(pcm(1), frames(vote), interval(0, F)) == result(*expected)


@pytest.mark.parametrize("kind", [1, 5])
def test_count_whole_interval_without_choosing_a_wake_or_mutating_inputs(kind):
    raw = pcm(2, -32768, 0, 32767, -1, 9, 3)
    ticks = frames(0.5, 0.5, -0.0, 0.25, 0.125, 1.0, 0.375)
    clip = interval(F, 6 * F, kind) | {
        "leading_speech_cut": True,
        "command_tail": "continued",
    }
    inputs = raw, ticks, clip
    before = deepcopy(inputs)
    for _ in range(2):
        assert measure(*inputs) == result(2, 1, 2)
        assert inputs == before


def test_digital_zero_has_no_implication_for_the_vad_counts():
    raw = pcm(1, 0, -1)
    ticks = frames(0.0, 1.0, 0.25)
    assert measure(raw, ticks, interval(F, 2 * F)) == result(1, 0, 0, silent=True)
    assert measure(raw, ticks, interval(0, F)) == result(0, 0, 1)
    assert measure(raw, ticks, interval(2 * F, 3 * F)) == result(0, 1, 0)


@pytest.mark.parametrize(
    "halves,start,expected",
    [
        ((1, -2, 3, 4, -2, 3), 2 * F, (0, 0, 1)),
        ((-2, 3, 4, -2, 3, 1), 0, (1, 0, 0)),
    ],
)
def test_half_frame_match_is_not_a_native_placement(halves, start, expected):
    raw = pcm(*halves, size=F // 2)
    assert measure(raw, frames(0.5, 0.25, 0.0), interval(start, start + F)) == result(
        *expected
    )


def test_distant_aligned_repeat_depends_on_the_last_sample():
    ticks = frames(0.5, 0.25, 0.0, 1.0)
    raw = pcm(-2, 1, 8, -2)
    clip = interval(0, F)
    assert measure(raw, ticks, clip) == result(None, None, None, ambiguous=True)
    assert measure(raw[:-2] + pack("<h", -1), ticks, clip) == result(1, 0, 0)


@pytest.mark.parametrize("partial", [False, True])
def test_overlapping_aligned_placements_must_name_first_and_keep_both_flags(partial):
    raw, ticks = pcm(0, 0, 0), frames(0.0, 0.25, 0.5)
    length = 2 * F - (F // 2 if partial else 0)
    assert measure(raw, ticks, interval(0, length)) == result(
        None, None, None, silent=True, partial=partial, ambiguous=True
    )
    with pytest.raises(Invalid, match="^ac992_first$"):
        measure(raw, ticks, interval(F, F + length))


def test_exact_half_frame_tail_matters_for_ambiguity_and_silence():
    # The first complete frame repeats. Only the captured half of the next frame differs.
    ticks = frames(0.0, 0.25, 1.0, 0.5)
    raw = pcm(0, 0, 0, 8, 0, 0, -1, 8, size=F // 2)
    unknown = result(None, None, None, partial=True)
    assert measure(raw, ticks, interval(0, F + F // 2)) == unknown | {"silent": True}
    assert measure(raw, ticks, interval(2 * F, 3 * F + F // 2)) == unknown
    assert measure(raw, ticks, interval(0, F)) == result(
        None, None, None, ambiguous=True, silent=True
    )


@pytest.mark.parametrize("start,expected", [(0, (1, 86, 0)), (F, (0, 87, 0))])
def test_native_bound_depends_on_duration_and_counts_only_whole_frames(start, expected):
    assert F == 1280
    raw = pcm(*range(89))
    ticks = frames(1.0, *([0.25] * 87), 0.0)
    assert measure(raw, ticks, interval(start, start + 111_360)) == result(*expected)
    assert measure(raw, ticks, interval(start, start + 112_000)) == result(
        None, None, None, partial=True
    )
    with pytest.raises(Invalid, match="^ac992_interval$"):
        measure(raw, ticks, interval(start, start + 112_640))


def test_native_wave_requires_whole_frames_even_at_the_sample_cap():
    raw = pcm(*range(312))
    ticks = frames(*([0.0] * 312))
    assert measure(raw, ticks, interval(311 * F, 312 * F)) == result(0, 0, 1)
    with pytest.raises(Invalid, match="^ac992_wave$"):
        measure(raw + pcm(312, size=F // 2), ticks, interval(0, F))
    with pytest.raises(Invalid, match="^ac992_wave$"):
        measure(raw + pcm(312), ticks + frames(0.0), interval(0, F))


@pytest.mark.parametrize(
    "raw,ticks",
    [
        (b"", ()),
        (bytearray(pcm(2)), frames(0.25)),
        (memoryview(pcm(2)), frames(0.25)),
        (pcm(2)[:-1], frames(0.25)),
        (pcm(2, 3), frames(0.25)),
        (pcm(2), frames(0.25, 0.0)),
        (pcm(2), list(frames(0.25))),
    ],
)
def test_wave_grid_is_complete_and_immutable(raw, ticks):
    with pytest.raises(Invalid, match="^ac992_wave$"):
        measure(raw, ticks, interval(0, F))


@pytest.mark.parametrize(
    "bad", [False, 0, None, "0", -0.125, 1.125, float("nan"), float("inf"), 0.20]
)
def test_bad_or_non_native_vad_even_outside_an_indeterminate_interval(bad):
    with pytest.raises(Invalid, match="^ac992_vad$"):
        measure(pcm(1, 1, 3), frames(0.5, 0.25, bad), interval(0, F // 2))


def test_plain_tuple_cannot_replace_a_frame():
    with pytest.raises(Invalid, match="^ac992_vad$"):
        measure(pcm(1), ((0.25, 0.875, 0.625, 0.25),), interval(0, F))


@pytest.mark.parametrize(
    "start,end",
    [(-F, F), (F // 2, F), (0, 0), (F, F), (2 * F, F), (0, F - 1), (0, 2 * F + F // 2)],
)
def test_invalid_interval_has_a_distinct_error(start, end):
    with pytest.raises(Invalid, match="^ac992_interval$"):
        measure(pcm(1, 2), frames(0.0, 0.5), interval(start, end))


@pytest.mark.parametrize(
    "change",
    [
        {"start": False},
        {"end": F * 1.0},
        {"kind": True},
        {"kind": 4},
        {"shadow_ms": True},
        {"shadow_ms": -1},
        {"shadow_ms": 2**32},
        {"solo": 1},
        {"leading_speech_cut": 0},
        {"command_tail": "missing"},
        {"command_tail": []},
        {"score": True},
        {"score": float("inf")},
        {"score": float("nan")},
        {"score": -0.01},
        {"rms": -0.01},
        {"rms": 1.01},
        {"rms": True},
        {"rms": float("nan")},
        {"shadow": []},
        {"extra": 1},
    ],
)
def test_invalid_capture_contract_does_not_return_counts(change):
    with pytest.raises(Invalid, match="^ac992_clip$"):
        measure(pcm(1, 2), frames(0.0, 0.5), interval(0, F) | change)


@pytest.mark.parametrize("clip", [None, OrderedDict(interval(0, F))])
def test_clip_requires_a_plain_dict(clip):
    with pytest.raises(Invalid, match="^ac992_clip$"):
        measure(pcm(1), frames(0.5), clip)


def test_missing_field_is_not_supplied_by_default():
    clip = interval(0, F)
    del clip["command_tail"]
    with pytest.raises(Invalid, match="^ac992_clip$"):
        measure(pcm(1), frames(0.5), clip)
