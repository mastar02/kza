"""QCS input binding after the caller authenticates files and cache provenance."""

from __future__ import annotations

import hashlib
import math
import re

import bridge_proof as proof
import bridge_proof_inputs as native
import measure
import pair_challenge as qc
import paired_brain_io as io
import rebind_reads as binder
from ablate_transcript import semantic
from experiment import Invalid, require
from paired_brain import PROFILES
from rebind_reads import same

MANIFEST = "9d7a376bf9e82b86b55bd4c3fd0dfa3c9a8e245e7b48fdea71b88ad1b0ef952a"
METHODS = native.METHODS
GATES = {
    None,
    "missing_verifier",
    "tokens_disagree",
    "missing_name",
    "insufficient_evidence",
    "outside_pattern",
    "matched",
}
PLAYBACK = {"completed", "cancelled", "silent", "timeout", "unconfirmed"}


def _order(rows, slots):
    require(
        type(rows) is dict
        and list(rows) == slots
        and all(
            type(i) is int
            and row["id"] == k
            and type(row["clip"]) is int
            and row["clip"] == i
            for (k, i), row in rows.items()
        ),
        "misbound_slots",
    )


def _read(event, i, row):
    clip = event["clips"][i]
    metadata = {k: v for k, v in clip.items() if k not in ("start", "end")}
    require(
        row.keys() == binder.ROW_KEYS | metadata.keys()
        and row["schema"] == "nexa-synthetic-v1"
        and row["sha256"] == event["sha256"]
        and same({k: row[k] for k in metadata}, metadata)
        and type(row["samples"]) is int
        and row["samples"] == clip["end"] - clip["start"]
        and same(row["reread_padding_ms"], binder.DECODER["reread"])
        and all(binder.timing(row[k]) for k in ("cpu_ms", "latency_ms", "reread_ms"))
        and type(row["reads"]) is list
        and len(row["reads"]) == 2,
        "unbound_read",
    )
    for read in row["reads"]:
        require(
            read.keys() == binder.READ_KEYS
            and read["model_id"] == binder.MODEL
            and type(read["text"]) is str
            and binder.timing(read["latency_ms"])
            and all(
                type(read[k]) in (int, float) and math.isfinite(read[k])
                for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
            )
            and 0 <= read["no_speech_prob"] <= 1,
            "invalid_turbo_evidence",
        )


def _receipt(row, read, pin):
    n = row["reads_requested"]
    require(
        type(n) is int
        and 0 <= n <= len(read["reads"])
        and same(n, row["reads_used"])
        and row["missing_read"] is False
        and row["playback"] in PLAYBACK
        and row.get("multi_rate_gate") in GATES
        and (read["kind"] == 5 or row.get("multi_rate_gate") is None),
        "invalid_receipt",
    )
    # Adapt the one-read validator on a temporary copy. The original keeps
    # an absent gate distinguishable from null, even on primary rejections.
    first = min(n, 1)
    single = (
        {"multi_rate_gate": None} | row | dict(reads_requested=first, reads_used=first)
    )
    io.validated(single, read, pin)


def _method(bank, method):
    require(
        type(method) is dict
        and method.keys() == {"capture", "reads", "reads_sha256", "receipts"},
        "bad_method",
    )
    captures, reads = method["capture"], method["reads"]
    require(
        type(captures) is dict
        and type(method["receipts"]) is dict
        and method["receipts"].keys() == PROFILES.keys()
        and re.fullmatch("[a-f0-9]{64}", method["reads_sha256"]),
        "wrong_profiles_or_hash",
    )
    native.validate_events(captures, bank)
    require(all(e["id"] == k for k, e in captures.items()), "wrong_capture_id")
    slots = [(k, i) for k, c in captures.items() for i in range(len(c["clips"]))]
    _order(reads, slots)
    for (key, i), row in reads.items():
        _read(captures[key], i, row)
    pin = list(bytes.fromhex(method["reads_sha256"]))
    for profile, proposal in PROFILES.items():
        settings = io.CONCURRENCY, proposal
        rows = method["receipts"][profile]
        _order(rows, slots)
        try:
            measure.mock_load(rows, settings, require_peak=True)
        except ValueError:
            raise Invalid("invalid_mock_load") from None
        for slot, row in rows.items():
            _receipt(row, reads[slot], pin)


def _check_inputs(bank, methods):
    require(
        type(bank) is dict
        and len(bank) == qc.plan.CASES
        and all(r["id"] == k for k, r in bank.items())
        and hashlib.sha256(b"".join(qc.encoded(r) for r in bank.values())).hexdigest()
        == MANIFEST,
        "wrong_qc1_manifest",
    )
    require(type(methods) is dict and methods.keys() == set(METHODS), "wrong_methods")
    for name in METHODS:
        _method(bank, methods[name])


def validate(bank, methods):
    # Normalize malformed inputs only. A bug in scoring, attribution or
    # reporting must never become a successful negative test.
    try:
        _check_inputs(bank, methods)
    except (
        KeyError,
        AttributeError,
        TypeError,
        ValueError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("invalid_qcs_evidence") from None
    streams = {a: methods[a]["capture"] for a in METHODS}
    scores = {
        a: {
            profile: measure.score(
                bank,
                streams[a],
                methods[a]["reads"],
                methods[a]["receipts"][profile],
                profile=(io.CONCURRENCY, proposal),
            )
            for profile, proposal in PROFILES.items()
        }
        for a in METHODS
    }
    bridges = {k: proof.compare(k, case, streams, None) for k, case in bank.items()}
    return scores, bridges


def _hypotheses(read):
    # Interval, source, score, context and tail are covered by the signature.
    return [{k: v for k, v in h.items() if k != "latency_ms"} for h in read["reads"]]


def drift(key, left, right, profile):
    """Preserve multiple publications and compare corresponding slots in order."""
    a, b = (m["capture"][key]["clips"] for m in (left, right))
    changed = set()
    if list(map(proof.signature, a)) != list(map(proof.signature, b)):
        changed.add("capture")
    for i in range(min(len(a), len(b))):
        slot = key, i
        if not same(*(_hypotheses(m["reads"][slot]) for m in (left, right))):
            changed.add("reads")
        x, y = (semantic(m["receipts"][profile][slot]) for m in (left, right))
        changed.update(
            k
            for k in x.keys() | y.keys()
            if k not in x or k not in y or not same(x[k], y[k])
        )
    return sorted(changed)


def profile_changes(key, method, profile):
    """The configured offer differs by design. Count any resulting change."""
    changed = set()
    for i in range(len(method["capture"][key]["clips"])):
        slot = key, i
        x, y = (semantic(method["receipts"][p][slot]) for p in ("silent", profile))
        changed.update(
            k
            for k in x.keys() | y.keys()
            if k != "suggestion" and (k not in x or k not in y or not same(x[k], y[k]))
        )
    return sorted(changed)
