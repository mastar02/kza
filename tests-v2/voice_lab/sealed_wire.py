"""LP157. Closed reader for the LP158 synthetic libtest transport."""

from dataclasses import dataclass
import math
import re
import struct

from bridge_proof_inputs import COUNTERS, FRAME
from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as store

TEST = "frozen_levels::frozen_bank"
_CLIP = set(
    "start end matches kind score rms solo ambiguous leading_speech_cut parent".split()
)
_COUNTS = (*COUNTERS, "published", "followups")
_GRIDS = {
    (1204, 1204): set(),
    (240, 236): {90, 91, 144, 145},
    (1536, 1528): {160, 161, 162, 163, 504, 505, 506, 507},
}


@dataclass(frozen=True)
class Record:
    position: int
    frames: int
    digest: str


def layout(stream):
    """Read the digest of each packet from the already authenticated byte string."""
    require(type(stream) is bytes and len(stream) >= 16, "lp157_header")
    magic, total, n = struct.unpack_from("<8sII", stream)
    require(magic == b"LP154v1\0" and (total, n) in _GRIDS, "lp157_header")
    plan = []
    cursor = 16
    view = memoryview(stream)
    for i in range(total):
        if i in _GRIDS[total, n]:
            plan.append(None)
            continue
        require(cursor + 8 <= len(stream), "lp157_packet")
        index, frames = struct.unpack_from("<II", view, cursor)
        end = cursor + 8 + frames * (16 + 2 * FRAME)
        require(
            i == index
            and 1 <= frames <= (312 if total == 1204 else 187)
            and end <= len(stream),
            "lp157_packet",
        )
        plan.append(Record(i, frames, sha(view[cursor:end])))
        cursor = end
    require(cursor == len(stream), "lp157_trailing")
    return plan


def _float(v):
    return (
        type(v) is float
        and 0 <= v <= 1
        and math.copysign(1.0, v) > 0
        and struct.unpack("<f", struct.pack("<f", v))[0] == v
    )


def _clip(c, frames, *, reply=False):
    require(
        type(c) is dict
        and c.keys() == _CLIP
        and all(type(c[k]) is int for k in ("start", "end", "matches", "kind"))
        and all(type(c[k]) is bool for k in ("solo", "ambiguous", "leading_speech_cut"))
        and all(_float(c[k]) for k in ("score", "rms"))
        and c["matches"] == 1
        and (c["kind"] == 3 if reply else c["kind"] in (1, 5))
        and (c["parent"] is None or type(c["parent"]) is int)
        and 0 <= c["start"] < c["end"] <= frames * FRAME
        and c["start"] % FRAME == 0
        and c["end"] % (FRAME // 2) == 0,
        "lp157_clip",
    )


def _arm(a, frames, enabled):
    require(
        type(a) is dict
        and a.keys() == set(_COUNTS) | {"enabled", "clips", "replies"}
        and a["enabled"] is enabled
        and all(type(a[k]) is int and 0 <= a[k] <= frames for k in _COUNTS)
        and type(a["clips"]) is list
        and len(a["clips"]) == a["published"] <= a["selected"] <= a["detected"]
        and a["selected"] <= a["published"] + a["dropped"]
        and type(a["replies"]) is list
        and len(a["replies"]) == a["followups"] <= a["published"],
        "lp157_arm",
    )
    parents = set()
    for index, clip in enumerate(a["clips"] + a["replies"]):
        reply = index >= a["published"]
        _clip(clip, frames, reply=reply)
        k = clip["parent"]
        require(
            not reply
            or (
                k is not None
                and clip["score"] == 0.0
                and not clip["solo"]
                and not clip["ambiguous"]
            ),
            "lp157_followup",
        )
        if k is not None:
            require(
                0 <= k < min(index, a["published"])
                and k not in parents
                and clip["kind"] != 5,
                "lp157_parent",
            )
            first = a["clips"][k]
            require(
                first["kind"] == 1
                and not first["ambiguous"]
                and not first["leading_speech_cut"],
                "lp157_parent",
            )
            parents.add(k)


def validate(row, record, order):
    require(
        type(row) is dict
        and row.keys() == {"i", "bytes_sha256", "frames", "arms"}
        and type(row["i"]) is type(row["frames"]) is int
        and row["i"] == record.position
        and row["frames"] == record.frames
        and row["bytes_sha256"] == record.digest
        and type(row["arms"]) is list
        and len(row["arms"]) == 2
        and order in ("ab", "ba"),
        "lp157_row",
    )
    for arm, k in zip(row["arms"], order, strict=True):
        _arm(arm, record.frames, k == "b")
    if order == "ba":
        return dict(row, arms=row["arms"][::-1])
    return row


def _read(stdout, order, pin, plan):
    require(
        type(stdout) is bytes
        and 0 < len(stdout) <= store.LIMIT
        and stdout.endswith(b"\n")
        and order in ("ab", "ba")
        and type(pin) is str
        and re.fullmatch("[a-f0-9]{64}", pin),
        "lp157_stdout",
    )
    # libtest can interleave its test prefix and an initial newline.
    lines = [line for line in stdout.split(b"\n") if line]
    records = [v for v in plan if v is not None]
    require(
        len(lines) == len(records) + 6
        and lines[0] == b"running 1 test"
        and lines[1].rstrip() == f"test {TEST} ...".encode()
        and lines[2] == f"LP154 SOURCE {pin} {order}".encode()
        and lines[-3] == f"LP154 END {len(records)}".encode()
        and lines[-2] == b"ok"
        and re.fullmatch(
            rb"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out; finished in [0-9]+\.[0-9]+s",
            lines[-1],
        ),
        "lp157_transport",
    )
    rows = []
    for line, rec in zip(lines[3:-3], records, strict=True):
        require(line.startswith(b"LP154 {") and line.endswith(b"}"), "lp157_record")
        rows.append(validate(store.record(line[6:], "lp157_record"), rec, order))
    return rows


def normalized(outputs, pin, plan):
    """Fail on order drift, including counter or following-turn differences."""
    require(type(outputs) is dict and outputs.keys() == {"ab", "ba"}, "lp157_orders")
    try:
        a, b = (_read(outputs[k], k, pin, plan) for k in ("ab", "ba"))
        require(encode(a) == encode(b), "lp157_order_drift")
        return encode(dict(rows=a))
    except (
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        RecursionError,
        struct.error,
    ):
        raise Invalid("lp157_record") from None


def dense(raw, plan):
    require(type(raw) is bytes and 0 < len(raw) <= store.LIMIT, "lp157_rows")
    envelope = store.record(raw, "lp157_rows")
    rows = envelope.get("rows")
    require(
        type(rows) is list
        and len(rows) == sum(rec is not None for rec in plan)
        and encode(dict(rows=rows)) == raw,
        "lp157_rows",
    )
    stream = iter(rows)
    return [None if rec is None else validate(next(stream), rec, "ab") for rec in plan]
