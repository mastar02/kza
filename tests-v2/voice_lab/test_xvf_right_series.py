"""HF473. Artificial v5 receipts only. No device, RPC or recorded signal."""

from copy import deepcopy
from itertools import pairwise
import json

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
    assert "low_frames" not in data["counts"]


def reject(rows):
    with pytest.raises(ValueError, match="^hf473_invalid$"):
        summarize(watch, rows)


def test_fixed_order_required_even_if_the_same_profile_repeats():
    rows = series()
    reject(tuple(rows))
    reject(rows[:-1])
    reject(rows + [rows[0]])
    for i, j in ((0, 1), (1, 2), (0, 3)):
        swapped = rows.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        reject(swapped)
    # Perfectly ordered timestamps, valid flags, wrong profile sequence.
    rows[0]["result"], rows[1]["result"] = rows[1]["result"], rows[0]["result"]
    reject(rows)


@pytest.mark.parametrize(
    "index,edits",
    [
        (0, dict(start=-1)),
        (0, dict(start=False)),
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
        dict(room="sentinel"),
        dict(profile=None),
        dict(blocks=10),
        dict(blocks=2.0),
        dict(reference_confirmed=1),
        dict(reference_confirmed=False),
        dict(trial_route_written=1),
        dict(trial_route_written=False),
        dict(recognized_speech_measured=0),
        dict(recognized_speech_measured=True),
        dict(target_bracketed_polls=31),
        dict(target_bracketed_polls=-1),
        dict(target_bracketed_polls=True),
        dict(other_room_unavailable_polls=3 * 241 + 1),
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


def test_no_missing_keys_even_if_zero_and_no_writes_in_reference():
    for path in ((), ("result",), ("result", "counts")):
        rows = series()
        obj = rows[0]
        for key in path:
            obj = obj[key]
        for k, v in list(obj.items()):
            del obj[k]
            reject(rows)
            obj[k] = v
    rows[0]["result"]["trial_route_written"] = True
    reject(rows)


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


def test_wire_order_and_bracket_ceilings(monkeypatch):
    rows = series()
    rows[-1]["end"] += 65
    rows[-1]["result"]["other_room_unavailable_polls"] = 3 * (1 + 4 * 65) + 1
    reject(rows)
    rows[-1]["result"]["other_room_unavailable_polls"] = 0
    monkeypatch.setattr(watch, "_RAW_PAIRS", watch._RAW_PAIRS[::-1])
    reject(rows)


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
