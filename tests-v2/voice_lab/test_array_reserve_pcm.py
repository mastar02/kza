"""AR231. Invented S16 signals, with the original AR226, PR7 and PR8 oracles."""

from hashlib import sha256
from itertools import product

import numpy as np
import pytest

import array_arrival_signals as arrival
import array_noise
import array_rebuild
import array_reserve_pcm as lab
from experiment import Invalid

F = 1280
N = 186880
PROFILES = ("gain", "equal", "opposite", "echo", "skew")


def sample(n=N):
    return dict(
        id="holdout-1-034-3", sha256="AB" * 32, onset=16 * F, end=n - 66 * F, samples=n
    )


def freeze(x):
    return np.frombuffer(x.tobytes(), dtype="<f4")


def test_each_role_matches_the_registered_controls_at_maximum_length():
    assert lab.PROFILES == PROFILES
    units = (np.arange(N, dtype="<u4") * 40503 + 17).astype("<i2")
    x = freeze(units.astype("<f4") / np.float32(32768))
    s = sample()
    masks = np.fromiter(array_noise._masks(N), dtype=np.uint32)
    digest = sha256()
    for seed in (0, 0x12345678, 0xFFFFFFFE, 0xFFFFFFFF):
        keys = array_noise.channels(x, seed, masks)
        for profile, prior in zip(
            PROFILES, ("gain", "flat", "swap", "echo", "skew"), strict=True
        ):
            waves = lab.mixes(s, x, profile, seed)
            assert type(waves) is tuple and len(waves) == 4
            if prior in keys:
                assert [sha256(y).hexdigest() for y in waves] == keys[prior]
            else:
                expected = arrival.channels(x, s["end"], seed, masks, prior)
                assert all(
                    a.tobytes() == b.tobytes()
                    for a, b in zip(waves, expected, strict=True)
                )
            for role, y in enumerate(waves):
                assert y.shape == x.shape and y.dtype.str == "<f4"
                assert y.flags.c_contiguous and not y.flags.writeable
                assert not np.shares_memory(x, y)
                with pytest.raises(ValueError):
                    y.setflags(write=True)
                if profile == "gain":
                    # AR226 accepts only a tune ID, with the same invented PCM.
                    ref = array_rebuild.synthesize(
                        dict(s, id="tune-0-000-0"), x, "gain", role, seed
                    )
                    assert y.tobytes() == ref.tobytes()
                digest.update(sha256(y).digest())
    # Frozen from the 80 PR7/PR8 digests, in seed/profile/role order.
    assert (
        digest.hexdigest()
        == "20c017e12bea200861c29e8836231e475c9be3335b115321d7a79d354b2ea36a"
    )
    assert s == sample()
    assert np.array_equal(x * 32768, units)


def test_holdout_position_does_not_choose_the_noise_or_reorder_roles():
    s = sample(83 * F)
    x = freeze(np.full(s["samples"], 0.25, dtype="<f4"))
    expected = [sha256(y).digest() for y in lab.mixes(s, x, "opposite", 17)]
    for voice, line, take in product(range(2), range(35), range(4)):
        row = dict(s, id=f"holdout-{voice}-{line:03}-{take}")
        assert [
            sha256(y).digest() for y in lab.mixes(row, x, "opposite", 17)
        ] == expected


@pytest.mark.parametrize("profile", PROFILES)
def test_nominal_offsets_bound_both_impulses_and_the_last_reflection(profile):
    n = 83 * F
    s = dict(sample(n), id="holdout-0-000-0", onset=16 * F + 1, end=17 * F - 1)
    x = np.zeros(n, "<f4")
    noise = lab.mixes(s, freeze(x), profile, 3)
    x[s["onset"]] = 0.5
    x[s["end"] - 1] = -0.5
    waves = lab.mixes(s, freeze(x), profile, 3)
    for role, (y, base) in enumerate(zip(waves, noise, strict=True)):
        delay = (0, F, 2 * F, F)[role]
        taps = [0]
        if profile in ("echo", "skew"):
            delay = ((0, 112, 272, 432) if profile == "echo" else (224, 112, 352, 672))[
                role
            ]
            taps.extend([(113, 163, 229, 281)[role], (347, 461, 557, 631)[role]])
        assert lab.tail(profile, role) == (delay, delay + taps[-1])
        assert np.flatnonzero(y != base).tolist() == [
            i + delay + t for i in (s["onset"], s["end"] - 1) for t in taps
        ]


@pytest.mark.parametrize(
    "profile", [None, "clear", "frames", "swap", "flat", 0, np.str_("gain")]
)
def test_profile_is_closed(profile):
    with pytest.raises(Invalid, match="^ar231_role$"):
        lab.tail(profile, 0)
    with pytest.raises(Invalid, match="^ar231_trial$"):
        lab.mixes(sample(), freeze(np.zeros(N, "<f4")), profile, 0)


@pytest.mark.parametrize("role", [False, 1.0, np.int32(0), -1, 4])
def test_nominal_role_only(role):
    with pytest.raises(Invalid, match="^ar231_role$"):
        lab.tail("echo", role)


@pytest.mark.parametrize("seed", [True, -1, 2**32, 1.0, np.uint32(1)])
def test_seed_is_u32(seed):
    with pytest.raises(Invalid, match="^ar231_trial$"):
        lab.mixes(sample(), freeze(np.zeros(N, "<f4")), "opposite", seed)


@pytest.mark.parametrize(
    "update",
    [
        dict(id="tune-0-010-0"),
        dict(id="holdout-2-034-3"),
        dict(id="holdout-1-035-3"),
        dict(id="holdout-1-030-4"),
        dict(id="holdout-0-03４-0"),
        dict(id="holdout-1-000-0/"),
        dict(id=1),
        dict(sha256="f" * 63),
        dict(sha256="g" * 64),
        dict(onset=16 * F - 1),
        dict(onset=True),
        dict(end=16 * F),
        dict(end=N - 66 * F + 1),
        dict(samples=np.int64(N)),
        dict(samples=N + 1),
        dict(samples=N + F),
        dict(profile="gain"),
    ],
)
def test_reject_inconsistent_metadata(update):
    s = dict(sample(), **update)
    with pytest.raises(Invalid, match="^ar231_sample$"):
        lab.mixes(s, freeze(np.zeros(s["samples"], "<f4")), "gain", 1)


def test_require_every_field_and_exact_source_type():
    x = freeze(np.zeros(N, "<f4"))
    s = sample()
    for key in s:
        with pytest.raises(Invalid, match="^ar231_sample$"):
            lab.mixes({k: v for k, v in s.items() if k != key}, x, "gain", 1)
    for bad in (
        None,
        x.tobytes(),
        x.copy(),
        x[:-1],
        x.reshape(-1, F),
        x.view(">f4"),
        x.view(np.dtype("<f4", metadata={"raw": True})),
        np.frombuffer(bytes(N * 8), dtype="<f8"),
    ):
        with pytest.raises(Invalid, match="^ar231_source$"):
            lab.mixes(s, bad, "skew", 1)


@pytest.mark.parametrize(
    "bad", [np.inf, -np.inf, np.nan, -1.01, 1.0, -0.0, 0.5 / 32768]
)
def test_truncated_tail_still_requires_bit_exact_s16(bad):
    x = np.zeros(N, "<f4")
    x[-1] = bad
    with pytest.raises(Invalid, match="^ar231_source$"):
        lab.mixes(sample(), freeze(x), "skew", 0)
