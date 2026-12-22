"""Synthetic controls for the AR226 array reconstruction."""

import hashlib

import numpy as np
import pytest

import array_lab
import array_rebuild as ar
from experiment import Invalid

F = 1280
N = 86 * F
MODES = ("clear", "gain", "impact", "tie")


def sample():
    return dict(
        id="tune-1-456-0",
        sha256="1" * 64,
        onset=17 * F - 1,
        end=20 * F,
        samples=N,
    )


def frozen(x):
    return np.frombuffer(x.tobytes(), dtype="<f4")


def test_four_full_profiles_match_the_native_plan():
    assert set(ar._PROFILES) == set(MODES)
    assert ar._FRAME == array_lab.FRAME == F
    for name in MODES:
        signal, gain, delay, hit, shared = ar._PROFILES[name]
        assert array_lab.PROFILES[name] == dict(
            signal=list(signal),
            gain=list(gain),
            delay=list(delay),
            wake=[ar._WAKE] * 4,
            score=[740] * 4,
            hit=hit,
            loss=None,
            shared_noise=shared,
        )


def test_rust_synthesize_bytes_across_all_roles_and_wraps():
    # Oracle from the unmodified array_lab.rs::synthesize at 5c2f16c732f9.
    # Each position in this order contributes its complete f32le waveform.
    # The integer permutation covers every S16 code, including both extremes.
    units = (np.arange(N, dtype="<u4") * 40503 + 17).astype("<i2")
    x = frozen(units.astype("<f4") / np.float32(32768))
    s = sample()
    digest = hashlib.sha256()
    clipped = [0, 0]
    for name in MODES:
        for role in range(4):
            for seed in (0, 0x12345678, 0xFFFFFFFE, 0xFFFFFFFF):
                y = ar.synthesize(s, x, name, role, seed)
                assert y.dtype.str == "<f4" and y.shape == x.shape
                assert y.flags.c_contiguous and not y.flags.writeable
                assert not np.shares_memory(x, y)
                digest.update(y)
                clipped[0] += np.count_nonzero(y == -1)
                clipped[1] += np.count_nonzero(y == 1)
    assert (
        digest.hexdigest()
        == "56db8d473ac58f13fa21122df8ec1b4297cf0f1db1ff4ffff8cd5f36c0802909"
    )
    assert clipped == [1308, 1278]
    assert s == sample()
    assert np.array_equal(x * 32768, units)
    with pytest.raises(ValueError):
        y.setflags(write=True)


@pytest.mark.parametrize("role, delay", list(enumerate((0, F, 2 * F, F))))
def test_frame_delay_discards_the_tail_without_delaying_noise(role, delay):
    s = sample()
    x = np.zeros(N, dtype="<f4")
    silence = ar.synthesize(s, frozen(x), "clear", role, 42)
    x[0] = 0.5
    x[-1 - delay :] = -0.5
    output = ar.synthesize(s, frozen(x), "clear", role, 42)
    assert np.flatnonzero(output != silence).tolist() == [delay, N - 1]
    assert np.all(np.abs(silence) == np.float32(0.002))


def test_impact_replaces_two_complete_frames_and_preserves_the_noise_clock():
    s = sample()
    x = frozen(np.full(N, 0.5, dtype="<f4"))
    for role in range(4):
        base = ar.synthesize(s, x, "clear", role, 7)
        hit = ar.synthesize(s, x, "impact", role, 7)
        if role != 1:
            assert base.tobytes() == hit.tobytes()
            continue
        # floor(onset / F) + one frame of delay + five frames of wake
        span = slice(22 * F, 24 * F)
        assert np.array_equal(
            np.flatnonzero(hit != base), np.arange(span.start, span.stop)
        )
        assert np.all(np.abs(hit[span]) == np.float32(0.32))
        moved = ar.synthesize(dict(s, onset=17 * F), x, "impact", role, 7)
        assert np.all(np.abs(moved[23 * F : 25 * F]) == np.float32(0.32))
        assert np.array_equal(moved[span.start : 23 * F], base[span.start : 23 * F])


def test_shared_noise_and_seed_wrap_before_clamping_to_one():
    s = sample()
    x = frozen(np.zeros(N, dtype="<f4"))
    tied = [ar.synthesize(s, x, "tie", role, 0xFFFFFFFF) for role in range(4)]
    assert all(np.array_equal(y, tied[0]) for y in tied)
    reference = ar.synthesize(s, x, "clear", 0, 1)
    assert np.array_equal(ar.synthesize(s, x, "clear", 0, 0), reference)
    for role in (1, 2, 3):
        assert np.array_equal(
            ar.synthesize(s, x, "clear", role, 2**32 - role), reference
        )
    assert not np.array_equal(tied[0], reference)
    assert not np.array_equal(ar.synthesize(s, x, "clear", 1, 1), reference)


@pytest.mark.parametrize(
    "update",
    [
        dict(id="test-1-456-0"),
        dict(id="tune-3-456-0"),
        dict(id="tune-0-45６-0"),
        dict(id="tune-1-000-1"),
        dict(id=0),
        dict(sha256="a" * 63),
        dict(sha256="z" * 64),
        dict(sha256=None),
        dict(samples=N - 1),
        dict(samples=N + 1),
        dict(onset=16 * F - 1),
        dict(onset=20 * F),
        dict(end=20 * F + 1),
        dict(end=20.0 * F),
        dict(onset=True),
        dict(samples=np.int64(N)),
        dict(profile="near"),
    ],
)
def test_reject_malformed_plan(update):
    with pytest.raises(Invalid, match="^ar226_sample$"):
        ar.synthesize(dict(sample(), **update), frozen(np.zeros(N, "<f4")), "tie", 0, 0)


def test_require_complete_record_and_source():
    x = frozen(np.zeros(N, "<f4"))
    s = sample()
    for key in s:
        with pytest.raises(Invalid, match="^ar226_sample$"):
            ar.synthesize({k: v for k, v in s.items() if k != key}, x, "clear", 1, 1)
    assert ar.synthesize(dict(s, onset=16 * F), x, "tie", 2, 1).size == N
    with pytest.raises(Invalid, match="^ar226_source$"):
        ar.synthesize(dict(s, samples=N + F), x, "clear", 2, 1)


@pytest.mark.parametrize(
    "bad",
    [
        (None, 0, 0),
        ("disconnected", 0, 0),
        ("quiet", 0, 0),
        ("clear", 4, 0),
        ("clear", -1, 0),
        ("clear", True, 1),
        ("clear", 1.0, 0),
        ("gain", 0, -1),
        ("gain", 0, 2**32),
        ("gain", 0, np.uint32(3)),
        ("gain", 0, False),
    ],
)
def test_reject_invalid_trial(bad):
    with pytest.raises(Invalid, match="^ar226_trial$"):
        ar.synthesize(sample(), frozen(np.zeros(N, "<f4")), *bad)


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, 1.0, -1.01, -0.0, 0.5 / 32768]
)
def test_source_validation_includes_the_trimmed_end(value):
    x = np.zeros(N, "<f4")
    x[-1] = value
    with pytest.raises(Invalid, match="^ar226_source$"):
        ar.synthesize(sample(), frozen(x), "gain", 2, 1)


def test_invalid_source_shape_or_format():
    x = frozen(np.zeros(N, "<f4"))
    for bad in (
        None,
        x.tobytes(),
        x.reshape(-1, F),
        x[:-1],
        x.copy(),
        x.view(">f4"),
        x.view(np.dtype("<f4", metadata={"raw": True})),
        np.frombuffer(bytes(N * 8), dtype="<f8"),
    ):
        with pytest.raises(Invalid, match="^ar226_source$"):
            ar.synthesize(sample(), bad, "gain", 0, 1)
