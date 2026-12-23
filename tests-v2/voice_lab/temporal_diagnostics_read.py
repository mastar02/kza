"""HX908. Follow the lab permit to the subscriber, never to a device.

Only the sealed synthetic HX894 geometry trial is accepted. Probe telemetry
observes one opportunity. A publisher return and a subscriber receipt are
independent facts. A room closing before either is an unresolved handoff.
"""

from pathlib import Path

import bridge_courtesy as words
from experiment import Invalid, require
from hybrid_run import encode
import temporal_diagnostics_probe as stages
import temporal_endpoint_compare as endpoint
import temporal_endpoint_events as events

SCHEMA = "nexa-synthetic-hx894-run-v1"
_FIXED = {
    "commit": "8585cb8123919c04e660f24119e497ace74e5c4b2a86c0e3948327bd7207df2b",
    "build": "5b53799f827829182bb906443903f64edb7aa4d40b418f5439712da2d11d49af",
    "inputs.sha": "7bb1f51450f18ba4b892d59dad23d81589ff57cbe024725f3294b05fa4c25651",
}
_PREFIXES = tuple(
    f"geometry-{s}-g{n}" for s in endpoint.SPLITS for n in endpoint.MODES.values()
)

# Only the closed outcomes observable in the single pulse, observe-only mode.
_BEFORE = {
    "capture_closed",
    "next_turn",
    "verification_queue_closed",
    "verifier_disabled",
    "empty_text",
    "model_error",
    "missing_quiet_proof",
    "permit_closed",
    "permit_timeout",
    "worker_timeout",
    "worker_join_error",
    "model_lock_error",
    "permit_expired",
    "invalid_proof",
    "playback_active",
    "playback_state_error",
}
_AFTER = {
    "secondary_yield",
    "not_published",
    "publication_error",
    "room_closed",
    "published",
}


def inventory(root: Path, campaign: str, pin: str):
    return endpoint.files._inventory(root, campaign, pin, _FIXED, _PREFIXES)


def _handoff(row, event, tick):
    """Join using the actual one-based subscriber position. Never guess an ID."""
    require(
        type(row) is dict and row.keys() == {"probe", "literal", "receipt", "handoff"},
        "hx908_row",
    )
    p, counts, receipt, result = (
        row[k] for k in ("probe", "literal", "receipt", "handoff")
    )
    stages.validate(p, tick, event["frames"])
    require(
        type(counts) is list
        and len(counts) == 4
        and all(type(n) is int and n in (0, 1) for n in counts)
        and (result is None or type(result) is str)
        and (
            receipt is None
            or type(receipt) is int
            and 1 <= receipt <= len(event["clips"])
        ),
        "hx908_fields",
    )
    checked, matched, published, both = counts
    require(
        matched <= checked
        and published <= checked
        and both == matched * published
        and published == int(result == "published")
        and (receipt is None or published == 1),
        "hx908_literal",
    )
    if p["submitted"] is None:
        require(result is None and checked == 0, "hx908_unsubmitted")
        return
    require(event["selected"] > 0 and event["detected"] > 0, "hx908_selection")
    if p["enqueued"] is None:
        require(result == "queue_rejected" and checked == 0, "hx908_queue")
        return
    # No terminal return is possible when a pending item is abandoned on
    # shutdown. Nothing about its verifier can then be reconstructed.
    require(
        result in (_AFTER if checked else _BEFORE | {None}),
        "hx908_outcome",
    )
    if receipt is None:
        return
    clip = event["clips"][receipt - 1]
    require(
        clip["kind"] == 5
        and clip["score"] == events.PROBE_MIN
        and clip["solo"]
        and not clip["leading_speech_cut"]
        and clip["command_tail"] == "quiet"
        and clip["start"] == (p["opened"] - events._HISTORY - 1) * events.FRAME
        and clip["end"] == p["decision_at"] * events.FRAME
        and bool(clip["shadow"].strip())
        and matched == int(words.literal(clip["shadow"]) is not None),
        "hx908_clip",
    )


def _decode(receipt):
    try:
        obj = endpoint.receipts._object(receipt)
        require(
            type(obj) is dict
            and obj.keys() == {"schema", "base", "stages"}
            and obj["schema"] == SCHEMA
            and type(obj["stages"]) is list
            and receipt == encode(obj)[:-1],
            "hx908_envelope",
        )
        return obj
    except (UnicodeError, ValueError, RecursionError, OverflowError):
        raise Invalid("hx908_document") from None


def read(raw, receipt, plan, split, count, reverse, cases, base):
    """The caller verifies file inventory, pressure, PCM identity and clocks."""
    require(type(receipt) is bytes, "hx908_input")
    obj = _decode(receipt)
    pulses = endpoint.receipts.verify(
        raw, encode(obj["base"])[:-1], plan, split, "geometry", count, reverse
    )
    run = events.read(raw, cases, base, pulses, count, reverse)
    pairs = obj["stages"]
    require(len(pairs) == len(run), "hx908_length")
    rows = {}
    for k, pair in zip(run, reversed(pairs) if reverse else pairs, strict=True):
        require(type(pair) is list and len(pair) == 2 and pair[0] == k, "hx908_order")
        _handoff(pair[1], run[k], pulses[k])
        rows[k] = pair[1]
    return run, pulses, rows


def capture(folder, inv, split, count, reverse, plan, cases, base):
    stem = f"geometry-{split}-g{count}"

    def get(path):
        return endpoint._read(path, inv[path])

    log = folder.parent / f"{folder.name}-{stem}.log"
    cost = endpoint._cost(get(log), get(folder / (stem + ".time")), diagnostic=True)
    run, pulses, rows = read(
        get(folder / (stem + ".jsonl")),
        get(folder / (stem + ".jsonl.cache.json")),
        plan,
        split,
        count,
        reverse,
        cases,
        base,
    )
    return run, pulses, rows, cost
