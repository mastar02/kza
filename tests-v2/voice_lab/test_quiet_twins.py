"""HF402: independent S16 oracles, without microphones or inference."""

import math
import struct

import numpy as np
import pytest

import quiet_twins as twins
from experiment import Invalid

# Second exact S16 zero and f32 frame_rms bits. The first zero is always at 0.
CASES = {
    1000: (8, 0x3AB45543),
    3000: (8, 0x3AB45543),
    7050: (160, 0x3AB53692),
    1037: (54, 0x3AB50DF2),
    3037: (108, 0x3AB510B9),
    7087: (184, 0x3AB5041F),
}


@pytest.fixture(scope="module")
def signals():
    return twins.bank()


def test_exact_inventory_and_fresh_immutable_results(signals):
    keys = [f"f{hz}-{mode}" for hz in CASES for mode in ("fixed", "moving")]
    assert list(signals) == keys
    again = twins.bank()
    assert list(again) == keys
    for key in keys:
        x = signals[key]
        assert x.dtype.str == "<f4" and x.shape == (160 * 1280,)
        assert not x.flags.writeable and x.flags.c_contiguous
        assert np.isfinite(x).all() and np.abs(x).max() == 64 / 32768
        assert not np.shares_memory(x, again[key])
        assert x.tobytes() == again[key].tobytes()


@pytest.mark.parametrize("hz", CASES)
def test_pcm_matches_scalar_oracle_for_all_160_frames(signals, hz):
    if hz == 1000:
        # Exact fixture in room_pipeline/watchdog/twins.rs::tone.
        period = [0, 24, 45, 59, 64, 59, 45, 24, 0, -24, -45, -59, -64, -59, -45, -24]
        raw = period * 80
    else:
        raw = [round(64 * math.sin(math.tau * hz * i / 16000)) for i in range(1280)]
    marker, rms_bits = CASES[hz]
    assert raw.index(0, 1) == marker
    expected = []
    for j in (0, marker):
        block = raw.copy()
        block[j] = 1
        rms = math.sqrt(sum(s * s for s in block) / 1280) / 32768
        assert struct.pack("<f", rms) == struct.pack("<I", rms_bits)
        expected.append(struct.pack("<1280f", *(s / 32768 for s in block)))
    fixed, moving = (signals[f"f{hz}-{kind}"] for kind in ("fixed", "moving"))
    assert fixed.tobytes() == expected[0] * 160
    assert moving.tobytes() == (expected[0] + expected[1]) * 80
    assert not np.shares_memory(fixed, moving)

    def mel(pcm):
        return np.trunc(pcm * np.float32(32767)).tobytes()

    assert mel(fixed) == mel(moving)


@pytest.mark.parametrize("hz", (1037, 3037, 7087))
def test_control_resets_phase_at_every_seam(signals, hz):
    assert (hz * 1280) % 16000 == 15360
    assert round(64 * math.sin(math.tau * hz * 1280 / 16000)) == -16
    moving = signals[f"f{hz}-moving"].reshape(160, 1280)
    np.testing.assert_array_equal(moving[1:, 0] * 32768, [0, 1] * 79 + [0])


def test_two_lsb_mutation_changes_mel_even_at_equal_energy():
    pair = np.tile(np.array([0, 45, 0, -45] * 320, "<i2"), (2, 1))
    pair[0, 0] = pair[1, 2] = 2
    with pytest.raises(Invalid, match="^hf402_mel$"):
        twins._checked(pair)


@pytest.mark.parametrize(
    ("bad", "code"),
    (
        ("short", "s16"),
        ("flat", "s16"),
        ("dtype", "s16"),
        ("constant", "constant"),
        ("identical", "marker"),
        ("energy", "energy"),
        ("negative_zero", "mel"),
        ("loud", "rms"),
    ),
)
def test_corrupt_twins_are_rejected(bad, code):
    pair = np.tile(np.array([0, 45, 0, -45] * 320, "<i2"), (2, 1))
    pair[0, 0] = pair[1, 2] = 1
    if bad == "short":
        pair = pair[:, :-1].copy()
    elif bad == "flat":
        pair = pair.ravel()
    elif bad == "dtype":
        pair = pair.astype("<f4")
    elif bad == "constant":
        pair.fill(1)
    elif bad == "identical":
        pair[1] = pair[0]
    elif bad == "energy":
        pair[1, 4] = 1  # Still truncates to zero at the mel boundary.
    elif bad == "negative_zero":
        pair[1, 2] = -1  # Same energy, but truncation produces -0.0.
    else:
        pair[:, 1] = 32767
    with pytest.raises(Invalid, match=f"^hf402_{code}$"):
        twins._checked(pair)
