"""HX867. Rebuild a synthetic HX856-v2 receipt from the exact in-memory bytes.

The caller checks the campaign seal and the native event semantics separately.
The receipt binds the capture to this split, arm, clock and traversal. Only the
effective one-based pulse per wave leaves this verifier, in manifest order.
"""

from itertools import product
from math import prod
import re

from bridge_proof_inputs import EVENT
from ctc_crops import BANKS as MANIFEST
from experiment import Invalid, require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from wake_address_front import MAX_FRAMES

SCHEMA = "nexa-synthetic-hx856-run-v2"
_SOURCE = "10202ed4300f6635f9275d8adcb4c8f058527b414b0c51eeaa276c108ab35f4b"
_PLANS = {
    "tune": "7b619849579a106e1f4562df8c2b99b495ad15c905ca368b859bff4b3bcebf2e",
    "guard": "dd7b564dd596e01d4ec290e3e4493dd56f697a8ae556f1ddf402088ecc9f8f3c",
    "holdout": "40c02552ad76f382049c3dd84b82e8f0896aad28490df86f73fd1b41f7fe6d64",
}
_CACHE = {
    "tune": "958d42f787414da4ffbe967e5040d96792f855f4635ec885022795e2f7901829",
    "guard": "7556360a12ba85cf1fa732f35f5ed54e80a8f204dfd53dab3417edb0ee966b53",
    "holdout": "0ef7747630107e31d4acb2d13abe657a69176f3cdd6e71cb83c1343e830b839d",
}
# BA1 manifest axes in order, without looking up any phrase or target.
_GRID = {"tune": (3, 58, 2), "guard": (3, 48, 4), "holdout": (2, 35, 4)}
_DELAY = {"silent": None, "geometry": 1, "instant": 0, "budget": 1, "delayed": 2}


def _object(raw):
    try:
        return parse(raw.decode("utf8"))
    except (ValueError, RecursionError, OverflowError):
        raise Invalid("hx867_json") from None


def _schedule(plan, split, arm):
    require(0 < len(plan) <= 256 * 1024 and sha(plan) == _PLANS[split], "hx867_pin")
    data = _object(plan)
    require(
        data.keys() == {"schema", "split", "rows"}
        and data["schema"] == "nexa-synthetic-hx856-v1"
        and data["split"] == split
        and type(data["rows"]) is list
        and len(data["rows"]) == prod(_GRID[split])
        and encode(data) == plan,
        "hx867_plan",
    )
    delay = _DELAY[arm]
    ticks, waves = {}, set()
    total = truncated = 0
    axes = product(*(range(n) for n in _GRID[split]))
    for row, (voice, index, profile) in zip(data["rows"], axes, strict=True):
        require(type(row) is list and len(row) == 5, "hx867_row")
        key, wav, frames, tick, eligible = row
        require(
            key == f"{split}-{voice}-{index:03}-{profile}"
            and type(wav) is str
            and re.fullmatch("[0-9a-f]{64}", wav)
            and wav not in waves
            and type(frames) is int
            and 1 <= frames <= MAX_FRAMES
            and (tick is None or type(tick) is int and 1 <= tick <= frames)
            and type(eligible) is bool
            and (not eligible or tick is not None),
            "hx867_row",
        )
        waves.add(wav)
        total += frames
        pulse = None
        if delay is not None and tick is not None and (eligible or arm == "geometry"):
            if tick + delay <= frames:
                pulse = tick + delay
            else:
                truncated += 1
        ticks[key] = pulse
    return data["rows"], ticks, total, truncated


def _capture(raw, rows, reverse):
    require(
        raw.endswith(b"\n") and raw.count(b"\n") == len(rows) and b"\r" not in raw,
        "hx867_lines",
    )
    sequence = reversed(rows) if reverse else rows
    for line, row in zip(raw.splitlines(), sequence, strict=True):
        event = _object(line)
        require(
            event.keys() == EVENT
            and event["id"] == row[0]
            and event["sha256"] == row[1]
            and type(event["frames"]) is int
            and event["frames"] == row[2]
            and type(event["trace"]) is list
            and len(event["trace"]) == row[2],
            "hx867_event",
        )


def verify(raw, receipt, plan, split, arm, count, reverse):
    """Return direct-order pulses even when the capture ran in inverse order."""
    require(
        type(raw) is type(receipt) is type(plan) is bytes
        and type(split) is str
        and split in _GRID
        and type(arm) is str
        and arm in _DELAY
        and type(count) is int
        and count in (0, 3, 9)
        and type(reverse) is bool,
        "hx867_input",
    )
    rows, ticks, frames, truncated = _schedule(plan, split, arm)
    sequence = reversed(ticks.values()) if reverse else ticks.values()
    packed = b"".join((tick or 0).to_bytes(4, "little") for tick in sequence)
    expected = dict(
        schema=SCHEMA,
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        source_sha256=_SOURCE,
        plan_sha256=_PLANS[split],
        split=split,
        arm=arm,
        inverse=reverse,
        guard_rejections=count,
        cases=len(rows),
        frames=frames,
        observed_frames=frames,
        pulses=sum(tick is not None for tick in ticks.values()),
        truncated=truncated,
        ticks_sha256=sha(packed),
        manifest_sha256=MANIFEST[split],
        cache_sha256=_CACHE[split],
        capture_sha256=sha(raw),
    )
    # serde_json::to_vec(json!(...)) uses sorted keys and no final LF.
    # Exact bytes also exclude duplicate fields and bool/int substitutions.
    require(receipt == encode(expected)[:-1], "hx867_receipt")
    _capture(raw, rows, reverse)
    return ticks
