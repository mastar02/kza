"""VD54-K. Bind an explicit simulated household schedule to VD54-J receipts."""

from pathlib import Path
import subprocess

from experiment import Invalid, require
import journey_inputs as fj
import profile_stage as storage
from voice_design_adapter import label

TEST = "journey::live_synthetic_voice_design"
SCHEMA = "nexa-synthetic-journey-vd54-r1"
SCENES = fj.SCENES
INITIALS = ("off_off", "on_off", "off_on", "on_on")
MODELS = fj.MODELS
FAULTS = fj.FAULTS
_OPTIONS = dict(scene=SCENES, initial=INITIALS, model=MODELS, fault=FAULTS)

# VD54-D uses two canonical passes of 120 cases, each with near then far.
# VD54-E leaves holes in place. The manifest's read order never renumbers them.
_IDS = frozenset(
    label(240 * replica + 2 * case + profile)
    for replica in range(2)
    for case in range(120)
    if case not in (45, 72)
    for profile in range(2)
)


def schedule(ids, options):
    """Preserve the caller's order, without deriving a room state from labels."""
    require(
        type(ids) is list
        and 1 <= len(ids) <= 80
        and all(type(key) is str and key in _IDS for key in ids)
        and len(set(ids)) == len(ids),
        "vd54k_batch",
    )
    require(
        type(options) is dict
        and options.keys() == _OPTIONS.keys()
        and all(
            type(options[k]) is str and options[k] in domain
            for k, domain in _OPTIONS.items()
        ),
        "vd54k_options",
    )
    return [dict(id=key, **options) for key in ids]


def target(wt: Path, binary: Path, revision: str, pin: str):
    """Reuse FJ1's checkout and release checks, then bind the actual ignored test."""
    try:
        info = fj.target(wt, binary, revision, pin)
        result = subprocess.run(
            [str(binary), "--ignored", "--exact", TEST, "--list", "--format", "terse"],
            cwd=wt,
            env=dict(PATH="/usr/bin:/bin", LC_ALL="C", CUDA_VISIBLE_DEVICES=""),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=30,
        )
        require(result.stdout == f"{TEST}: test\n".encode("ascii"), "vd54k_test")
        require(fj.target(wt, binary, revision, pin) == info, "vd54k_changed")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        raise Invalid("vd54k_list") from None
    return dict(info, test=TEST)


def _uint(n, bits=64):
    return type(n) is int and 0 <= n < 2**bits


def _event(e):
    return (
        type(e) is dict
        and e.keys() == {"event", "us", "body"}
        and type(e["event"]) is str
        and (e["us"] is None or _uint(e["us"]))
    )


def _chunk(c):
    return (
        type(c) is dict
        and c.keys() == {"id", "zone", "samples", "end", "rate"}
        and type(c["id"]) is type(c["zone"]) is str
        and _uint(c["samples"])
        and _uint(c["rate"], 32)
        and type(c["end"]) is bool
    )


_FIELDS = frozenset(
    "schema case origin_ms offset_ms end_ms consent_continuous drain_timeout "
    "audio events speech chunks history catalog house".split()
)


def _receipt(row, case):
    # Keep the VD54 schema on the original row. FJ1 and LP5 receipts are
    # different experiments even when their nested payloads have the same shape.
    return (
        row.keys() == _FIELDS
        and row["schema"] == SCHEMA
        and row["case"] == case
        and _uint(row["origin_ms"])
        and _uint(row["end_ms"])
        and 0 < row["origin_ms"] <= row["end_ms"]
        and type(row["offset_ms"]) is int
        and -(2**63) <= row["offset_ms"] < 2**63
        and type(row["consent_continuous"]) is type(row["drain_timeout"]) is bool
        and type(row["events"]) is list
        and len(row["events"]) <= 2048
        and all(map(_event, row["events"]))
        and type(row["chunks"]) is list
        and all(map(_chunk, row["chunks"]))
        and type(row["speech"]) is list
        and all(type(x) is str for x in row["speech"])
        and all(type(row[k]) is dict for k in ("house", "history", "audio", "catalog"))
    )


def rows(raw, order):
    """Check a whole batch against a legal five-field schedule, without relabelling."""
    require(
        type(raw) is bytes
        and 0 < len(raw) <= storage.LIMIT
        and raw.endswith(b"\n")
        and type(order) is list
        and 1 <= len(order) <= 80
        and raw.count(b"\n") == len(order)
        and all(
            type(case) is dict and case.keys() == _OPTIONS.keys() | {"id"}
            for case in order
        ),
        "vd54k_alignment",
    )
    fixed = schedule([case["id"] for case in order], {k: order[0][k] for k in _OPTIONS})
    require(order == fixed, "vd54k_alignment")
    result = [storage.record(line, "vd54k_receipt") for line in raw[:-1].split(b"\n")]
    require(
        all(_receipt(row, case) for row, case in zip(result, fixed, strict=True)),
        "vd54k_alignment",
    )
    return result
