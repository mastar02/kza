"""Synthetic AR420 clocks, without a detector, publication or elapsed time."""

from copy import deepcopy
from hashlib import sha256
from math import sqrt
from struct import pack, unpack
import wave

import numpy as np
import pytest

import array_clock_signal as signal
import array_meter_shift as shift
import array_objection as ar
import array_rebuild
from experiment import Invalid

F, N, W = 1280, 96, 22


def _bits(x):
    return unpack("<I", pack("<f", x))[0]


def _trial(bank, profile="clear"):
    units = np.zeros(N * F, dtype="<i2")
    # Include signal before the mark and at EOF. Eligibility must depend only
    # on the recorded tracks, not on the planned speech interval.
    units[12 * F : 28 * F] = 8191
    units[(N - 7) * F :] = -12139
    key = "tune-0-001-0"
    path = bank / (key + ".wav")
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(units.tobytes())
    sample = dict(
        id=key,
        sha256=sha256(path.read_bytes()).hexdigest(),
        onset=16 * F,
        end=28 * F,
        samples=N * F,
    )
    trial = dict(
        profile=profile, sample=1, order=[2, 0, 3, 1], rotation=0, seed=0xFFFFFFFF
    )
    source = units.astype("<f4") / np.float32(32768)
    source.flags.writeable = False
    hashes = [
        sha256(
            array_rebuild.synthesize(sample, source, profile, role, trial["seed"])
        ).hexdigest()
        for role in range(4)
    ]
    streams = {}
    for h in reversed(hashes):
        vad = [_bits(0.5) if 12 <= i < 28 or i >= N - 7 else 0 for i in range(N)]
        streams[h] = dict(pcm_sha256=h, primary=[0] * N, vad=vad)
    return sample, trial, hashes, streams


@pytest.mark.parametrize("profile", ["clear", "gain", "impact"])
def test_role_order_hashes_full_levels_and_inclusive_tracks(tmp_path, profile):
    sample, trial, hashes, streams = _trial(tmp_path, profile)
    # Some trajectories belong to other positions in the authenticated grid.
    streams["0" * 64] = dict(pcm_sha256="0" * 64, primary=[0], vad=[0])
    for role, h in enumerate(hashes):
        k = W + role
        streams[h]["primary"][k - 1 : k + 2] = [_bits(0.4) + j for j in (-1, 0, 1)]
        streams[h]["primary"][-1] = _bits(1.0)
    args = sample, trial, hashes, streams
    original = deepcopy(args)
    result = signal.expected(tmp_path, *args)
    assert args == original
    assert result.keys() == {"mixes", "levels", "tracks", "masks"}
    assert all(type(v) is list and len(v) == 4 for v in result.values())
    trial["order"].reverse()
    sample["sha256"] = sample["sha256"].upper()
    second = signal.expected(tmp_path, *args)
    for r, x in enumerate(result["mixes"]):
        assert x.dtype.str == "<f4" and x.shape == (N * F,) and x.flags.c_contiguous
        assert not x.flags.writeable
        with pytest.raises(ValueError):
            x.setflags(write=True)
        assert sha256(x).hexdigest() == hashes[r]
        assert x.tobytes() == second["mixes"][r].tobytes()
        for name in ("levels", "tracks", "masks"):
            values = result[name][r]
            assert type(values) is list and all(type(v) is int for v in values)
            assert values == second[name][r]
        assert result["tracks"][r] == [W + r, W + r + 1, N - 1]
        # All four have already crossed at each closing edge, so each
        # is eligible and none can be a non-triggered rival.
        masks = [0] * N
        masks[W + r + 3] = 1
        assert result["masks"][r] == masks
        assert result["levels"][r] == [
            _bits(sqrt(sum(float(q) * float(q) for q in frame) / F))
            for frame in x.reshape(N, F)
        ]


@pytest.mark.parametrize(
    "role,other,mask", [(0, None, 1), (1, None, 3), (2, None, 7), (2, 3, 3), (2, 4, 7)]
)
def test_only_the_first_w_and_evidence_through_w_plus_three(
    tmp_path, role, other, mask
):
    s, t, hashes, streams = _trial(tmp_path)
    primary = streams[hashes[role]]["primary"]
    primary[W] = primary[W + 2] = _bits(0.4)
    if other is not None:
        streams[hashes[0]]["primary"][W + other] = _bits(1.0)
    result = signal.expected(tmp_path, s, t, hashes, streams)
    expect = [0] * N
    expect[W + 3] = mask
    assert result["masks"][role] == expect

    # Independent counting against the zero-shift branch of AR380.
    def triples(r, offset, at):
        assert offset == 0
        vad = [unpack("<f", pack("<I", x))[0] for x in streams[hashes[r]]["vad"]]
        return list(ar._triples(result["mixes"][r], vad, at))

    assert shift._expected(role, [0] * 4, W, N, result["tracks"], triples) == mask


@pytest.mark.parametrize(
    "at,valid",
    [
        (0, False),
        (14, False),
        (15, True),
        (N - 4, True),
        (N - 3, False),
        (N - 1, False),
    ],
)
def test_boundaries_never_replace_an_unsupported_first_hit(tmp_path, at, valid):
    s, t, hashes, streams = _trial(tmp_path)
    p = streams[hashes[0]]["primary"]
    p[at] = _bits(0.4)
    if at < W:
        p[W] = _bits(0.4)
    expected = [[0] * N for _ in range(4)]
    if valid:
        expected[0][at + 3] = 1
    assert signal.expected(tmp_path, s, t, hashes, streams)["masks"] == expected


@pytest.mark.parametrize("start,mask", [(-16, 0), (-15, 1), (1, 1), (2, 0)])
def test_all_three_frames_must_fit_the_first_hit_window(tmp_path, start, mask):
    s, t, hashes, streams = _trial(tmp_path)
    row = streams[hashes[0]]
    w = 29 if start < 0 else W
    row["primary"][w] = row["primary"][w + 1] = _bits(0.4)
    row["vad"] = [0] * N
    row["vad"][w + start : w + start + 3] = [_bits(0.5)] * 3
    expected = [0] * N
    expected[w + 3] = mask
    assert signal.expected(tmp_path, s, t, hashes, streams)["masks"][0] == expected


def test_no_crossing_or_no_sustained_winner(tmp_path):
    s, t, hashes, streams = _trial(tmp_path)
    result = signal.expected(tmp_path, s, t, hashes, streams)
    assert result["tracks"] == [[]] * 4
    assert result["masks"] == [[0] * N] * 4
    row = streams[hashes[2]]
    row["primary"][W] = _bits(1.0)
    row["vad"] = [0] * N
    row["vad"][W + 1 : W + 4] = [_bits(0.5), _bits(0.5) - 1, _bits(0.5)]
    assert signal.expected(tmp_path, s, t, hashes, streams)["masks"] == [[0] * N] * 4
    row["vad"][W + 2] = _bits(0.5)
    assert signal.expected(tmp_path, s, t, hashes, streams)["masks"][2][W + 3] == 7


@pytest.mark.parametrize(
    "name,value",
    [
        ("primary", False),
        ("vad", 1.0),
        ("vad", -1),
        ("primary", 2**32),
        ("primary", _bits(float("nan"))),
        ("vad", _bits(float("inf"))),
        ("vad", _bits(-0.1)),
        ("primary", _bits(1.0) + 1),
    ],
)
def test_unpublished_last_role_and_frame_still_require_probability_bits(
    tmp_path, name, value
):
    args = _trial(tmp_path)
    args[3][args[2][-1]][name][-1] = value
    with pytest.raises(Invalid, match="^invalid_(bits|probability)$"):
        signal.expected(tmp_path, *args)


@pytest.mark.parametrize(
    "attack",
    [
        "missing",
        "swap",
        "stale",
        "extra",
        "missing_vad",
        "short",
        "long",
        "tuple",
        "pin_order",
        "pin_count",
        "pin_type",
        "other_trial",
    ],
)
def test_exact_binding_and_length_for_each_role(tmp_path, attack):
    s, t, hashes, streams = _trial(tmp_path)
    h = hashes[-1]
    row = streams[h]
    if attack == "missing":
        del streams[h]
    elif attack == "swap":
        streams[h] = streams[hashes[0]]
    elif attack == "stale":
        row["pcm_sha256"] = "0" * 64
    elif attack == "extra":
        row["probe"] = row["primary"]
    elif attack == "missing_vad":
        del row["vad"]
    elif attack == "short":
        row["vad"].pop()
    elif attack == "long":
        row["primary"].append(0)
    elif attack == "tuple":
        row["primary"] = tuple(row["primary"])
    elif attack == "pin_order":
        hashes.reverse()
    elif attack == "pin_count":
        hashes.pop()
    elif attack == "pin_type":
        hashes[-1] = False
    else:
        t["seed"] = 1
    with pytest.raises(Invalid, match="^ar420_(trace|hashes)$"):
        signal.expected(tmp_path, s, t, hashes, streams)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("order", [1, 2, 3, False]),
        ("order", [0, 1, 1, 3]),
        ("order", (0, 1, 2, 3)),
        ("rotation", False),
        ("rotation", 1),
        ("profile", "tie"),
        ("sample", True),
        ("sample", -1),
        ("seed", True),
        ("seed", -1),
        ("seed", 2**32),
        ("extra", 0),
    ],
)
def test_trial_shape_before_replay(tmp_path, key, bad):
    s, t, h, streams = _trial(tmp_path)
    t[key] = bad
    with pytest.raises(Invalid, match="^ar420_trial$"):
        signal.expected(tmp_path / "absent", s, t, h, streams)


@pytest.mark.parametrize(
    "attack,reason",
    [
        ("symlink", "sm1_location"),
        ("missing", "ar420_wave"),
        ("changed", "sm1_changed"),
        ("header", "fj_crop_wave"),
        ("truncated", "ar420_wave"),
        ("id", "ar420_sample"),
        ("pin", "ar420_sample"),
        ("size", "ar420_sample"),
        ("end", "ar226_sample"),
        ("lead", "ar226_sample"),
    ],
)
def test_authenticate_the_opened_wave_and_dimensions(tmp_path, attack, reason):
    s, t, h, streams = _trial(tmp_path)
    path = tmp_path / (s["id"] + ".wav")
    if attack == "symlink":
        path.symlink_to(path.rename(tmp_path / "same.wav"))
    elif attack == "missing":
        path.unlink()
    elif attack == "changed":
        path.write_bytes(path.read_bytes()[:-1] + b"\x01")
    elif attack in ("header", "truncated"):
        raw = bytearray(path.read_bytes())
        if attack == "header":
            raw[34] = 15
        else:
            del raw[-2:]
        path.write_bytes(raw)
        s["sha256"] = sha256(raw).hexdigest()
    elif attack == "id":
        s["id"] = "../outside"
    elif attack == "pin":
        s["sha256"] = 0
    elif attack == "size":
        s["samples"] = True
    elif attack == "end":
        s["end"] = (N - 66) * F + 1
    else:
        s["onset"] -= 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        signal.expected(tmp_path, s, t, h, streams)
