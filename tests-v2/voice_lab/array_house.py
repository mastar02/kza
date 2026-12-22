"""AR369. Script isolated synthetic houses from every AR226 publication.

The caller seals the detector metadata, recordings, CT2 tapes and simulator,
including cell identity when two batches are byte-identical. A witness only
replaces one scripted read. It cannot move a command to another room or grant
permission. The fake STT receives a length, never the reconstructed PCM.
"""

from itertools import product
import json

import array_alternate_score as score
import array_decisions_receipts as receipts
from experiment import Invalid, require
from hybrid_run import encode, sha
from profile_stage import record
from voice_design_capture import BAD

ARMS = ("base", "wla1", "wla2")
ORDERS = ("forward", "reverse")
ROLES = ("winner", "witness")
_CELLS = tuple(product(ORDERS, ARMS, ROLES))
RECEIPTS = tuple("-".join(cell) + ".jsonl" for cell in _CELLS)
_LIMIT = 64 * 1024 * 1024
_FIELDS = ("text", "avg_logprob", "no_speech_prob", "compression_ratio")


def _stamp(cases, slots, pcm, tapes, metadata):
    score._validate(cases, slots, pcm, tapes)
    require(type(metadata) is list and len(metadata) == len(slots), "ar369_slots")
    count = 0
    for slot, group in zip(slots, metadata, strict=True):
        events = slot["events"]
        require(type(group) is list and len(group) == len(events), "ar369_events")
        count += len(events)
        for e, m in zip(events, group, strict=True):
            require(
                type(m) is dict
                and m.keys() == {"kind", "score", "rms", "command_tail"}
                and type(m["kind"]) is int
                and m["kind"] == (4 if e["recovered"] else 1)
                and type(m["command_tail"]) is str
                and m["command_tail"] in ("quiet", "continued", "unknown")
                and all(
                    type(m[k]) is float and 0 <= m[k] <= 1 for k in ("score", "rms")
                ),
                "ar369_metadata",
            )
    require(1 <= count <= 65536, "ar369_count")
    # _validate authenticates the PCM bytes, lengths and first-occurrence order.
    return sha(encode([cases, slots, list(pcm), sorted(tapes.items()), metadata]))


def _request(i, j, case, event, meta, readings, role):
    winner, witness = event["winner"], event["witness"]
    source = witness if role == "witness" and witness is not None else winner
    return dict(
        schema="nexa-array-brain-v1",
        id=f"array-ar369-{i:04d}-{j:03d}",
        room=score.array_lab.ROOMS[winner],
        solo=event["solo"],
        ambiguous=event["ambiguous"],
        samples=event["samples"],
        shadow="",
        leading_speech_cut=event["clipped"],
        initial_on=case["expected"] not in ("on", "room_on", "yellow"),
        reads=[readings[event["peers"][source]]],
        **meta,
    )


def _batch(requests):
    # The same compact UTF-8 JSONL as array_decisions._write.
    body = bytearray()
    for _, row in requests:
        line = json.dumps(
            row,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        body.extend(line.encode("utf-8"))
        body.append(10)
        require(len(body) <= _LIMIT, "ar369_size")
    return bytes(body)


def _plan(cases, slots, tapes, metadata):
    batches = {}
    for order in ORDERS:
        reverse = order == "reverse"
        indices = range(len(slots))
        # CT2 traversal is independent of each slot's arbitration direction.
        # Reverse slots, preserving publication order within each slot.
        positions = [
            (i, j, cases[slots[i]["id"]], event, metadata[i][j])
            for i in (indices[::-1] if reverse else indices)
            for j, event in enumerate(slots[i]["events"])
        ]
        for arm in ARMS[::-1] if reverse else ARMS:
            readings = {
                r["key"]: {field: r[field] for field in _FIELDS}
                for r in tapes[arm, order]
            }
            for role in ROLES[::-1] if reverse else ROLES:
                requests = [
                    (i, _request(i, j, case, event, meta, readings, role))
                    for i, j, case, event, meta in positions
                ]
                body = _batch(requests)
                batches[order, arm, role] = requests, body, sha(body)
    return batches


def _collect(raw, requests, digest, size):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= _LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw
        and raw.count(b"\n") == len(requests),
        "ar369_frame",
    )
    wires = set()
    result = [[] for _ in range(size)]
    for (i, request), line in zip(requests, raw[:-1].split(b"\n"), strict=True):
        row = receipts.validate(record(line, "ar369_json"), request, digest)
        wire = row["wire_sha256"]
        require(wire not in wires, "ar369_wire")
        wires.add(wire)
        result[i].append(row)
    return result


def evaluate(cases, slots, pcm, tapes, metadata, execute, stored=None):
    """Preflight twelve batches, then run or verify. Return canonical positions."""
    try:
        before = _stamp(cases, slots, pcm, tapes, metadata)
        batches = _plan(cases, slots, tapes, metadata)
    except BAD:
        raise Invalid("ar369_input") from None
    require(
        callable(execute)
        if stored is None
        else type(stored) is dict and stored.keys() == set(RECEIPTS),
        "ar369_source",
    )
    size = len(slots)
    saved = stored.copy() if stored is not None else None
    files, inputs, results = (
        dict.fromkeys(RECEIPTS),
        dict.fromkeys(RECEIPTS),
        dict.fromkeys(_CELLS),
    )
    for cell, (requests, body, digest) in batches.items():
        name = "-".join(cell) + ".jsonl"
        raw = execute(body) if saved is None else saved[name]
        try:
            results[cell] = _collect(raw, requests, digest, size)
        except BAD:
            raise Invalid("ar369_receipt") from None
        files[name], inputs[name] = raw, digest
    try:
        require(
            saved == stored and before == _stamp(cases, slots, pcm, tapes, metadata),
            "ar369_changed",
        )
    except BAD:
        raise Invalid("ar369_changed") from None
    return files, inputs, results
