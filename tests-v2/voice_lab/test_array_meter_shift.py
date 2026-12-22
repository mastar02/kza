"""AR380. Rebuild the shifted trials directly from invented PCM and clocks."""

from copy import deepcopy
import struct

import numpy as np
import pytest

import array_causal_input as wire
from array_meter_shift import shifts
from experiment import Invalid
from test_array_objection import F, _scene, _voice
from test_array_rivals import _data


def _rebuild(slot, mixes, hits, vads, name):
    """Independent reference: cut the PCM first, then run the entire producer."""
    event = slot["events"][0]
    winner = event["winner"]
    n = len(vads[0])
    if name == "trim":
        remove_first = set(range(4))
    elif name.startswith("late"):
        remove_first = set(range(4)) - {int(name[-1])}
    else:
        remove_first = {int(name[-1])}
    if any(0 in hits[r] for r in remove_first):
        return None
    audio, crossings, scores = [], [], []
    for r in range(4):
        kept = range(1, n) if r in remove_first else range(n - 1)
        audio.append(mixes[r][kept.start * F : kept.stop * F])
        crossings.append([kept.index(i) for i in hits[r] if i in kept])
        scores.append([vads[r][i] for i in kept])
    if not crossings[winner] or crossings[winner][0] + 3 >= n - 1:
        return None
    origin = F if winner in remove_first else 0
    end = event["start"] + event["samples"] - origin
    start = max(0, event["start"] - origin)
    # Give build a contained interval. The winner's actual delivery clock
    # can outlast the common observations by one frame on an advance.
    change = dict(event, start=start, samples=min(end, (n - 1) * F) - start)
    adjusted = dict(detected=list(map(bool, crossings)), events=[change])
    result = wire.build(adjusted, audio, crossings, scores)
    return dict(result, delivery=end // F)


def _check(data):
    slot, mixes, hits, vads = data
    base = wire.build(*data)
    before = deepcopy((slot, hits, vads, base))
    waves = [x.tobytes() for x in mixes]
    actual = shifts(*data, base)
    peers = [r for r in range(4) if r != base["winner"]]
    assert list(actual) == [
        "trim",
        *(f"late{r}" for r in peers),
        *(f"early{r}" for r in peers),
    ]
    for name, row in actual.items():
        assert row == _rebuild(*data, name), name
        if row is not None:
            assert type(row["signal"]) is bytes
            assert len(row["signal"]) == (row["at"] + 4) * 33
            assert all(
                type(row[k]) is int for k in ("winner", "at", "delivery", "expected")
            )
    assert (slot, hits, vads, base) == before
    assert waves == [x.tobytes() for x in mixes]
    assert all(not x.flags.writeable for x in mixes)
    return actual


@pytest.mark.parametrize("winner", range(4))
def test_bytes_match_whole_pcm_replay_in_every_role(winner):
    scene = _scene(n=45)
    rng = np.random.default_rng(380 + winner)
    for r in range(4):
        signal = scene[0][r]
        signal[:] = rng.uniform(-0.02, 0.02, signal.size)
        scene[1][r][:] = rng.uniform(0, 0.4, 45).astype("<f4").tolist()
        _voice(scene, r, 19, (r + 1) * 0.03, 7)
    slot, mixes, _, vads = _data(scene)
    slot["events"][0].update(winner=winner, start=3 * F, samples=29 * F + 640)
    hits = ([], [32], [31, 33, 35], [5, 12])
    hits[winner][:] = [28, 30, 34]
    slot["detected"] = list(map(bool, hits))
    slot["clock_ok"] = True
    slot["objection"] = wire.levels.objection(mixes, vads, slot["detected"], winner, 28)
    result = _check((slot, tuple(mixes), hits, tuple(vads)))
    for name, row in result.items():
        trimmed = not name.startswith("early")
        assert row["at"] == 28 - trimmed
        assert row["delivery"] == 32 - trimmed


def test_last_shifted_rival_frame_may_gain_or_lose_a_crossing():
    slot, mixes, hits, vads = _data()
    hits[1], hits[2] = [31], [32]  # W+3 and W+4
    slot["detected"][1:3] = [True, True]
    variants = _check((slot, mixes, hits, vads))
    assert variants["trim"]["expected"] == 3
    assert variants["late1"]["expected"] == 7
    assert variants["early2"]["expected"] == 1
    assert variants["late1"]["signal"][-1] == 0
    assert variants["early2"]["signal"][-1] == 6


def test_advance_reads_exactly_the_rivals_w_plus_four_and_nothing_later():
    scene = _scene()
    for r in range(4):
        scene[0][r][32 * F : 33 * F] = (r + 1) / 8
        scene[1][r][32] = (r + 1) / 4
    data = _data(scene)
    before = _check(data)
    for r in (1, 2, 3):
        frame = struct.unpack("<8fB", before[f"early{r}"]["signal"][-33:])
        assert frame[r] == (r + 1) / 8 and frame[4 + r] == (r + 1) / 4
    slot, mixes, hits, vads = data
    for r in range(4):
        x = mixes[r].copy()
        x[33 * F :] = -1
        x.flags.writeable = False
        mixes[r] = x
        vads[r][33:] = [1.0] * 3
        hits[r].append(33)
        slot["detected"][r] = True
    assert _check(data) == before


def test_lost_first_crossing_is_specific_to_the_role_actually_trimmed():
    data = _data()
    data[2][1] = [0, 7]
    data[0]["detected"][1] = True
    result = _check(data)
    assert {k for k, v in result.items() if v is not None} == {
        "late1",
        "early2",
        "early3",
    }
    assert result["late1"]["signal"][32] == 2


@pytest.mark.parametrize(("n", "supported"), [(31, 0), (32, 4), (33, 7)])
def test_need_w_plus_three_in_all_four_tracks(n, supported):
    result = _check(_data(_scene(n=n), 28))
    assert sum(row is not None for row in result.values()) == supported
    if n == 32:
        assert all(
            (row is None) == key.startswith("early") for key, row in result.items()
        )


def test_trigger_at_frame_zero_and_no_complete_delivery_frame():
    data = _data(_scene(n=5), 0)
    data[0]["events"][0]["samples"] = 640
    for key, row in _check(data).items():
        if key.startswith("early"):
            assert row["delivery"] == row["at"] == row["expected"] == 0
        else:
            assert row is None


@pytest.mark.parametrize(("delta", "expected"), [(-640, 1), (0, 7), (640, 7)])
def test_delivery_does_not_truncate_the_retrospective_eligibility(delta, expected):
    data = _data()
    data[0]["events"][0].update(start=8 * F, samples=24 * F + delta)
    for row in _check(data).values():
        assert row["expected"] == expected
        assert (row["delivery"] < row["at"] + 4) == (delta < 0)


def test_w_minus_fifteen_is_required_for_a_nonzero_result_not_for_support():
    scene = _scene(n=20)
    for r in range(3):
        _voice(scene, r, 9, 0.02 if r == 0 else 0.04)
    for key, row in _check(_data(scene, 15)).items():
        assert row["expected"] == (7 if key.startswith("early") else 0)


def test_trim_alone_can_change_idle_floor_at_the_thirteenth_level():
    scene = _scene(floors=(0.02, 0.002, 0.002, 0.002))
    for r in range(3):
        _voice(scene, r, 13, 0.01 if r == 0 else 0.03)
    data = _data(scene, 23)
    assert wire.build(*data)["expected"] == 0
    for key, row in _check(data).items():
        assert row["expected"] == (0 if key.startswith("early") else 7)


def test_one_frame_can_create_a_three_way_intersection():
    scene = _scene()
    _voice(scene, 0, 20, 0.02)
    _voice(scene, 1, 18, 0.04)
    _voice(scene, 2, 21, 0.04)
    result = _check(_data(scene))
    assert {k for k, v in result.items() if v["expected"] == 7} == {"late1", "early2"}
    assert result["trim"]["expected"] == 3


@pytest.mark.parametrize(
    "patch",
    [
        dict(winner=False),
        dict(at=27),
        dict(delivery=35),
        dict(signal=b""),
        dict(expected=2),
    ],
)
def test_wrong_base_is_not_mistaken_for_missing_support(patch):
    data = _data()
    with pytest.raises(Invalid, match="^ar380_shift_base$"):
        shifts(*data, wire.build(*data) | patch)


@pytest.mark.parametrize(
    ("offset", "replacement"),
    [(0, struct.pack("<f", float("nan"))), (16, struct.pack("<f", 0.5)), (32, b"\x04")],
)
def test_same_sized_trace_with_invalid_level_or_misaligned_columns(offset, replacement):
    data = _data()
    base = wire.build(*data)
    trace = bytearray(base["signal"])
    trace[offset : offset + len(replacement)] = replacement
    with pytest.raises(Invalid, match="^ar380_shift_tracks$"):
        shifts(*data, dict(base, signal=bytes(trace)))
