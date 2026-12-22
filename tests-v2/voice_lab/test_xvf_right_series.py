"""HF473. Artificial v5 receipts only. No device, RPC or recorded signal."""

from copy import deepcopy
from itertools import pairwise
import json
from types import SimpleNamespace

import pytest

from test_xvf_monitor import _block, watch
import xvf_monitor as monitor
from xvf_right_series import summarize

ORDER = ("reference", "fast", "fast", "reference", "auto")


def series(room="escritorio"):
    # Project two complete HF12 deltas exactly as HF110 _observe does.
    blocks = [_block(i, True) for i in (1, 2, 3)]
    deltas = [monitor.delta(watch, a, b, True) for a, b in pairwise(blocks)]
    keys = ("measured_frames", "paired_frames", *("raw_" + k for k in watch._RAW_PAIRS))
    counts = {k: sum(d[k] for d in deltas) for k in keys}
    return [
        dict(
            start=i * 240,
            end=(i + 1) * 240,
            result=dict(
                schema="xvf-right-hf110-v5",
                room=room,
                profile=name,
                blocks=2,
                counts=counts.copy(),
                target_bracketed_polls=i,
                other_room_unavailable_polls=i * 2,
                reference_confirmed=True,
                trial_route_written=name != "reference",
                recognized_speech_measured=False,
            ),
        )
        for i, name in enumerate(ORDER)
    ]


@pytest.mark.parametrize("room", ["escritorio", "living", "hall", "cocina"])
def test_fixed_replicas_keep_signed_right_minus_left_and_only_totals(room):
    rows = series(room)
    for i, (raised, strong) in enumerate(
        [(1799, 400), (2100, 501), (1700, 600), (1801, 700), (1800, 1000)]
    ):
        rows[i]["result"]["counts"].update(
            raw_peer_raised=raised, raw_peer_strong=strong
        )
    saved = deepcopy(rows)
    summary = summarize(watch, rows)
    assert saved == rows
    profiles = {}
    for profile, indices, raised, strong in (
        ("reference", (0, 3), [-1, 1], [-200, 100]),
        ("fast", (1, 2), [300, -100], [-99, 0]),
        ("auto", (4,), [0], [400]),
    ):
        inputs = [saved[i]["result"]["counts"] for i in indices]
        profiles[profile] = dict(
            trials=len(indices),
            frames=1500 * len(indices),
            subblocks=6000 * len(indices),
            counts={k: sum(c[k] for c in inputs) for k in inputs[0]},
            right_minus_left=dict(raised=raised, strong=strong),
            target_bracketed_polls=sum(indices),
            other_room_unavailable_polls=2 * sum(indices),
        )
    assert json.loads(json.dumps(summary, allow_nan=False)) == dict(
        schema="xvf-right-series-hf473-v1",
        room=room,
        recognized_speech_measured=False,
        profiles=profiles,
    )
    rows[0]["result"]["counts"].clear()
    assert summary["profiles"] == profiles


def test_symmetric_full_scale_counts_equal_with_arbitrary_json_key_order():
    rows = series()
    for row in rows:
        c = row["result"]["counts"]
        for key in watch._RAW_PAIRS:
            c["raw_" + key] = (
                6000
                if key.endswith(("_varying", "_strong", "_raised"))
                and not key.startswith("during_")
                else 0
            )
    out = summarize(watch, json.loads(json.dumps(rows, sort_keys=True)))
    for v in out["profiles"].values():
        assert v["right_minus_left"] == dict(
            raised=[0] * v["trials"], strong=[0] * v["trials"]
        )
        assert (
            v["counts"]["raw_live_strong"]
            == v["counts"]["raw_peer_strong"]
            == v["subblocks"]
        )


def test_closed_poll_and_time_limits_and_no_imputed_low_count():
    rows = series()
    rows[0]["end"] = 120
    rows[-1]["end"] = rows[-1]["start"] + 305
    row = rows[-1]["result"]
    row.update(target_bracketed_polls=30, other_room_unavailable_polls=3 * (1 + 4 * 65))
    # Different nonzero symmetric differences need not imply missing pairs.
    row["counts"]["raw_mismatch"] = 1500
    rows[0]["result"]["counts"]["raw_mismatch"] = 1
    data = summarize(watch, rows)["profiles"]["auto"]
    assert data["counts"]["raw_mismatch"] == 1500
    assert data["target_bracketed_polls"] == 30
    assert data["other_room_unavailable_polls"] == 783
    assert "low_frames" not in data["counts"]


def reject(rows):
    with pytest.raises(ValueError, match="^hf473_invalid$"):
        summarize(watch, rows)


def test_complete_envelopes_must_be_chronological_even_with_repeated_profiles():
    rows = series()
    reject(tuple(rows))
    reject(rows[:-1])
    reject(rows + [rows[0]])
    for i, j in ((0, 1), (1, 2), (0, 3)):
        swapped = rows.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        reject(swapped)


@pytest.mark.parametrize("i,j", [(0, 1), (2, 4)])
def test_wrong_profile_order_with_unchanged_clocks(i, j):
    # Fast and auto even have the same route-written flag.
    rows = series()
    rows[i]["result"], rows[j]["result"] = rows[j]["result"], rows[i]["result"]
    reject(rows)


@pytest.mark.parametrize("i,j", [(0, 3), (1, 2)])
def test_same_profile_payload_swap_preserves_totals_and_reverses_contrasts(i, j):
    # Only the caller can bind a v5 result to a specific acquisition.
    rows = series()
    rows[i]["result"]["counts"].update(raw_peer_raised=1799, raw_peer_strong=599)
    rows[j]["result"]["counts"].update(raw_peer_raised=1810, raw_peer_strong=610)
    expected = summarize(watch, rows)
    contrast = expected["profiles"][ORDER[i]]["right_minus_left"]
    assert contrast == dict(raised=[-1, 10], strong=[-1, 10])
    rows[i]["result"], rows[j]["result"] = rows[j]["result"], rows[i]["result"]
    contrast.update(raised=[10, -1], strong=[10, -1])
    assert summarize(watch, rows) == expected


@pytest.mark.parametrize(
    "seconds,limit", [(120, 363), (259, 780), (260, 783), (261, 783), (305, 783)]
)
def test_other_room_poll_budget_is_dynamic_then_capped(seconds, limit):
    rows = series()
    last = rows[-1]
    last["end"] = last["start"] + seconds
    last["result"]["other_room_unavailable_polls"] = limit
    profile = summarize(watch, rows)["profiles"]["auto"]
    assert profile["other_room_unavailable_polls"] == limit
    last["result"]["other_room_unavailable_polls"] += 1
    reject(rows)


def test_end_has_its_own_exclusive_uint64_limit():
    rows = series()
    rows[-1].update(start=2**64 - 121, end=2**64 - 1)
    summarize(watch, rows)
    rows[-1]["end"] += 1
    reject(rows)


@pytest.mark.parametrize(
    "index,edits",
    [
        (0, dict(start=-1)),
        (0, dict(start=False)),
        # True would end after 1 s, so even the duration guard rejects it.
        # 120.0 has a valid duration and isolates the exact integer type.
        (0, dict(end=True)),
        (0, dict(end=120.0)),
        (0, dict(end=119)),
        (1, dict(start=239)),
        (4, dict(end=1266)),
        (4, dict(start=2**64, end=2**64 + 180)),
        (2, dict(result=None)),
        (2, dict(extra="sentinel")),
    ],
)
def test_invalid_envelope_overlap_and_clocks(index, edits):
    rows = series()
    rows[index].update(edits)
    reject(rows)


@pytest.mark.parametrize(
    "edits",
    [
        dict(schema="xvf-right-hf110-v4"),
        dict(profile="reference", trial_route_written=False),
        dict(room="living"),
        dict(profile=None),
        dict(blocks=10),
        dict(blocks=2.0),
        dict(reference_confirmed=1),
        dict(trial_route_written=1),
        dict(recognized_speech_measured=0),
        dict(target_bracketed_polls=-1),
        dict(target_bracketed_polls=True),
        dict(other_room_unavailable_polls=False),
        dict(other_room_unavailable_polls=-1),
        dict(counts=[]),
        dict(unrecognized="sentinel"),
    ],
)
def test_trial_rejects_substitution_bad_restore_and_out_of_budget(edits):
    rows = series()
    rows[-1]["result"].update(edits)
    reject(rows)


@pytest.mark.parametrize("index", range(len(ORDER)))
@pytest.mark.parametrize(
    "key,bad",
    [
        ("reference_confirmed", False),
        ("recognized_speech_measured", True),
        ("target_bracketed_polls", 31),
        ("other_room_unavailable_polls", 724),
    ],
)
def test_each_acquisition_must_meet_its_own_limits(index, key, bad):
    rows = series()
    rows[index]["result"][key] = bad
    reject(rows)


@pytest.mark.parametrize("index", range(len(ORDER)))
def test_only_non_reference_phases_must_write_a_route(index):
    rows = series()
    rows[index]["result"]["trial_route_written"] = ORDER[index] == "reference"
    reject(rows)


def test_same_unknown_room_is_not_a_valid_series():
    reject(series("sentinel"))
    rows = series()
    rows[0]["result"]["room"] = "sentinel"
    reject(rows)


def test_no_missing_keys_even_if_zero():
    for path in ((), ("result",), ("result", "counts")):
        rows = series()
        obj = rows[0]
        for key in path:
            obj = obj[key]
        for k, v in list(obj.items()):
            del obj[k]
            reject(rows)
            obj[k] = v


@pytest.mark.parametrize(
    "edits",
    [
        dict(measured_frames=1499),
        dict(paired_frames=750),
        dict(raw_mismatch=True),
        dict(raw_mismatch=1501),
        dict(raw_peer_strong=1000.0),
        dict(raw_live_strong=-1),
        dict(raw_peer_raised=6001),
        dict(raw_live_zero=1500),
        dict(raw_both_floor=61),
        dict(raw_peer_zero=1400),
        dict(raw_live_raised=2801),
        dict(raw_peer_strong=1801),
        dict(raw_during_floor_strong=409),
        dict(raw_during_zero_varying=400),
        dict(raw_during_floor_varying=1009),
        dict(raw_during_floor_raised=910, raw_peer_raised=910),
        dict(
            raw_during_floor_raised=1000,
            raw_during_floor_varying=1000,
            raw_during_zero_varying=800,
        ),
        dict(raw_derived="sentinel"),
    ],
)
def test_validate_each_replica_before_summing_even_when_totals_could_pass(edits):
    rows = series()
    rows[3]["result"]["counts"].update(edits)
    reject(rows)


def test_watch_requires_matching_tags_and_callable_parser():
    rows = series()
    for tags, parser in (
        (watch._RAW_PAIRS[::-1], watch._raw_pair_counts),
        (watch._RAW_PAIRS, None),
    ):
        incompatible = SimpleNamespace(_RAW_PAIRS=tags, _raw_pair_counts=parser)
        with pytest.raises(ValueError, match="^hf473_invalid$"):
            summarize(incompatible, rows)


def test_watch_must_round_trip_the_exact_counts():
    rows = series()

    calls = []
    delta = 0

    def shifted(*args, **kwargs):
        decoded = watch._raw_pair_counts(*args, **kwargs)
        result = dict(decoded, raw_peer_strong=decoded["raw_peer_strong"] + delta)
        calls.append((decoded, result))
        return result

    # The same wrapper and call signature must first pass all five trials.
    proxy = SimpleNamespace(_RAW_PAIRS=watch._RAW_PAIRS, _raw_pair_counts=shifted)
    assert summarize(proxy, rows) == summarize(watch, rows)
    assert len(calls) == len(rows)
    calls.clear()

    # Both values are feasible. Only equality with the first input fails.
    shifted_rows = deepcopy(rows)
    shifted_rows[0]["result"]["counts"]["raw_peer_strong"] += 1
    summarize(watch, shifted_rows)
    delta = 1
    with pytest.raises(ValueError, match="^hf473_invalid$"):
        summarize(proxy, rows)
    raw = {k: v for k, v in rows[0]["result"]["counts"].items() if k.startswith("raw_")}
    assert calls == [(raw, dict(raw, raw_peer_strong=raw["raw_peer_strong"] + 1))]


def test_subblocks_cannot_use_the_same_nonfloor_peer_frame_twice():
    # One live zero, one unit, one peer unit on this floor. The only
    # above-floor peer frame may raise in either partition, never both.
    rows = series()
    c = rows[0]["result"]["counts"]
    c.update(dict.fromkeys(("raw_" + k for k in watch._RAW_PAIRS), 0))
    c.update(
        raw_live_zero=1,
        raw_live_unit=1,
        raw_peer_unit=1,
        raw_both_floor=1,
        raw_peer_varying=2,
        raw_peer_raised=1,
        raw_during_floor_varying=2,
        raw_during_floor_raised=1,
        raw_during_zero_varying=1,
    )
    assert summarize(watch, rows)["profiles"]["reference"]["trials"] == 2
    c.update(raw_peer_raised=2, raw_during_floor_raised=2)
    reject(rows)
