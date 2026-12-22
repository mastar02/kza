"""WA591. Independent exact synthetic checks without WAVs, clocks or models."""

from hashlib import sha256
from math import isqrt
from random import Random
from struct import Struct

import pytest
from experiment import Invalid
from wake_emphasis_pcm import reference

_FRAME = Struct("<1280h")


def _block(*values):
    return _FRAME.pack(*values, *([0] * (1280 - len(values))))


def _oracle(pcm):
    """Use unbounded integers and the exact square root of a quotient."""
    prev = 0
    quiet, clipped = [], []
    digest = sha256()
    for index, src in enumerate(_FRAME.iter_unpack(pcm)):
        digest.update(_FRAME.pack(*src))
        d = [2 * x - p for x, p in zip(src, (prev, *src[:-1]), strict=True)]
        prev = src[-1]
        energy = sum(x * x for x in src)
        power = sum(v * v for v in d)
        if not energy:
            quiet.append(index)
            dst = src
        else:
            dst = []
            for v in d:
                target = v * v * energy
                lo = isqrt(target // power)
                delta = 4 * target - (2 * lo + 1) ** 2 * power
                value = lo + int(delta > 0 or (delta == 0 and lo % 2))
                dst.append(-value if v < 0 else value)
            if min(dst) < -32768 or max(dst) > 32767:
                clipped.append(index)
                dst = src
        digest.update(_FRAME.pack(*dst))
    return quiet, clipped, digest.hexdigest()


@pytest.mark.parametrize("sign", [1, -1])
def test_non_binary_ratio_rounds_exact_halves_even_when_float_rounds_down(sign):
    # Raw energy 2916, pre-emphasized energy 4356. The second sample is
    # -sign * 33/2 * 9/11 = -sign * 13.5. Direct binary64 can give 13.49999...
    values = [33, 0]
    for k in (24, 11, 3, 2, 1):
        values.extend([k, -k, 0])
    values.extend([20, 0, 2, 0, 1, 0])
    pcm = _block(*(x * sign for x in values))
    assert reference(pcm) == _oracle(pcm)


def test_exact_hash_interleaves_each_source_and_view_before_the_next_frame():
    first = _block(-1, -1, -1, 1)
    second = _block(1, 1, 1, -1)
    expected = first + _block(-1, 0, 0, 2) + second + _block(1, 0, 0, -2)
    assert reference(first + second) == ([], [], sha256(expected).hexdigest())


def test_discriminate_adjacent_sides_of_half_with_large_integer_energies():
    # Add tiny isolated changes on top of an exact half, preserving the
    # first samples. Neither roughly equal energy nor a tie heuristic suffices.
    pattern = [-21843, -21843, -21843, 21843, 0] * 250
    versions = [_block(-1, -1, -1, 1, 0, *pattern, *tail) for tail in ([], [1], [1, 1])]
    for pcm in versions:
        assert reference(pcm) == _oracle(pcm)


def test_silent_and_bypass_history_signed_rails_and_reset():
    def rail(t, peak):
        return _FRAME.pack(0, peak, *([0] * 1272), -t, -t, -t, t, 0, 4096)

    impulse = _FRAME.pack(*([0] * 1279), 237)
    pcm = b"".join(
        [
            rail(21845, 0),
            impulse,
            _block(),
            impulse,
            _block(),
            rail(-21845, 0),
            _block(),
            rail(-21846, 0),
            _block(),
            rail(21845, 1),
            _block(),
            rail(-21846, 600),
        ]
    )
    expected = _oracle(pcm)
    assert expected[:2] == ([2, 4, 6, 8, 10], [0, 7])
    for _ in range(2):
        actual = reference(pcm)
        assert actual == expected
        assert all(type(i) is int for group in actual[:2] for i in group)


def _negative_rail(tail):
    # Adjacent pairs set the lag-one correlation. Isolated pulses add
    # energy only. At tail=0 this gives E=4*65537² and 4F=16*65503².
    values = [1, -32751, 0]
    for level in [32751] * 4 + [4737, 37, 4, 1, 1]:
        values.extend([-level, -level, 0])
    for level in [32751] * 6 + [32343, 150, 14, 1, 1, 1]:
        values.extend([-level, 0])
    values[-1] = tail
    return _block(*values)


@pytest.mark.parametrize("tail", [1, 0, -1])
def test_negative_half_rail_and_single_lsb_neighbors(tail):
    pcm = _negative_rail(tail)
    src = _FRAME.unpack(pcm)
    energy = sum(v * v for v in src)
    power = sum((2 * v - p) ** 2 for v, p in zip(src, (0, *src[:-1]), strict=True))
    # At sample 1, compare squared magnitude against (65537/2)².
    delta = 4 * (2 * src[1] - src[0]) ** 2 * energy - 65537**2 * power
    assert (delta > 0) - (delta < 0) == -tail
    expected = _oracle(pcm)
    assert expected[:2] == ([], [0] if tail < 0 else [])
    if tail == 0:
        # -32768.5 rounds to -32768. Binary64 can overshoot by one ULP.
        # The low-limb subtraction borrows 20,054,033 units of 2**22.
        # Paired S16LE SHA from the isolated WA587 transform at 36508d51.
        assert (
            expected[2]
            == "a3eaba9ce67d144c190825ef5664e836c8b8315b02ed9fa08f277da512da911b"
        )
    assert reference(pcm) == expected


def test_alternating_full_scale_bypasses_the_entire_frame():
    pcm = _block(*([-32768, 32767] * 640))
    expected = ([], [0], sha256(pcm * 2).hexdigest())
    assert _oracle(pcm) == expected
    assert reference(pcm) == expected


def test_maximal_mixed_wave_and_all_s16_values_match_independent_oracle():
    rng = Random(591)
    raw = list(range(-32768, 32768)) + [0] * 1024
    for peak in [1, 127, 4095, 8191, 24576, 32767] * 43:
        raw.extend(rng.randint(-peak, peak) for _ in range(1280))
    raw.extend([0] * (399360 - len(raw)))
    pcm = Struct("<399360h").pack(*raw)
    assert reference(pcm) == _oracle(pcm)


def test_shortest_silent_body_keeps_two_distinct_hash_slots():
    quiet = bytes(_FRAME.size)
    assert reference(quiet) == ([0], [], sha256(quiet * 2).hexdigest())


@pytest.mark.parametrize(
    "size", [0, 1, 2558, 2559, 2561, 2562, 800000, 312 * 2560 + 2560]
)
def test_invalid_size(size):
    with pytest.raises(Invalid, match="^wa591_pcm$"):
        reference(bytes(size))


def test_strict_body_type():
    class Other(bytes):
        pass

    for other in (
        None,
        2560,
        "x" * 2560,
        Other(2560),
        bytearray(2560),
        memoryview(bytes(2560)),
    ):
        with pytest.raises(Invalid, match="^wa591_pcm$"):
            reference(other)
