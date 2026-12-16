"""Validate in-memory BA1 pairs after the caller has authenticated the files."""

from __future__ import annotations

import math
import re

import bridge_proof as proof
import bridge_proof_inputs as native
import corpus
import experiment as exp
import measure
import paired_brain_io as io
import rebind_reads as binder
from experiment import require
from paired_brain import PROFILES
from rebind_reads import same

# WAVs, ordinary clips, extra actions, extra queries, extra controls.
GRID = {
    "tune": (348, 73, 21, 15, 3),
    "guard": (576, 120, 0, 0, 45),
    "holdout": (280, 119, 14, 7, 12),
}
HEX = re.compile("[0-9a-f]{64}")
GATES = (
    None,
    "missing_verifier",
    "tokens_disagree",
    "missing_name",
    "insufficient_evidence",
    "outside_pattern",
    "matched",
)
PLAYBACK = ("completed", "cancelled", "silent", "timeout", "unconfirmed")
ARMS = ("current", "subordinate")


def _proof(split, bundle):
    manifest = bundle["manifest"]
    frozen = bundle["cases"]
    require(
        type(manifest) is dict
        and type(frozen) is dict
        and list(frozen) == list(manifest),
        "wrong_proof_order",
    )
    streams = {a: bundle[a]["capture"] for a in ARMS} | {"h90": bundle["h90"]}
    phrases = corpus.phrases(split)
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    require(
        manifest.keys() == exp.expected_grid(split, phrases, profiles), "wrong_manifest"
    )
    for events in streams.values():
        native.validate_events(events, manifest)
    checked = []
    for key, case in manifest.items():
        measure.check_case(key, case)
        _, _, index, variant = key.split("-")
        require(
            case["id"] == key
            and case["split"] == split
            and HEX.fullmatch(case["sha256"])
            and case["profile"] == profiles[int(variant)]
            and (case["text"], case["expected"]) == phrases[int(index)]
            and all(type(case[x]) is int for x in ("samples", "onset", "end"))
            and all(events[key]["id"] == key for events in streams.values()),
            "bad_wave_identity",
        )
        predicted = frozen[key]["predicted"]
        require(type(predicted) is bool, "causal_proof_required")
        row = proof.compare(key, case, streams, predicted)
        require(same(row, frozen[key]) and not row["issues"], "unproved_publication")
        checked.append(row)
    summary = proof.summarize(checked)
    extra = summary["verified_extras"]
    require(
        (
            summary["entries"],
            summary["ordinary_clips"],
            extra["action_requests"],
            extra["queries"],
            extra["controls"],
        )
        == GRID[split]
        and not summary["blocked_entries"]
        and extra["total"] == summary["new_publications"],
        "wrong_bridge_population",
    )


def _slots(rows, order):
    require(
        type(rows) is dict
        and list(rows) == order
        and all(
            type(i) is int
            and i == 0
            and value["id"] == k
            and type(value["clip"]) is int
            and value["clip"] == i
            for (k, i), value in rows.items()
        ),
        "wrong_clip_order",
    )


def _read(row, event, clip):
    metadata = {k: v for k, v in clip.items() if k not in ("start", "end")}
    require(
        row.keys() == binder.ROW_KEYS | metadata.keys()
        and row["schema"] == "nexa-synthetic-v1"
        and row["sha256"] == event["sha256"]
        and same(metadata, {k: row[k] for k in metadata})
        and type(row["samples"]) is int
        and row["samples"] == clip["end"] - clip["start"]
        and same(row["reread_padding_ms"], binder.DECODER["reread"])
        and all(binder.timing(row[k]) for k in ("cpu_ms", "latency_ms", "reread_ms"))
        and type(row["reads"]) is list
        and len(row["reads"]) == 2,
        "wrong_turbo_clip",
    )
    for obs in row["reads"]:
        require(
            obs.keys() == binder.READ_KEYS
            and obs["model_id"] == binder.MODEL
            and type(obs["text"]) is str
            and binder.timing(obs["latency_ms"])
            and all(
                type(obs[k]) in (int, float) and math.isfinite(obs[k])
                for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
            )
            and 0 <= obs["no_speech_prob"] <= 1,
            "bad_turbo_read",
        )


def _content(row):
    ignored = {"cpu_ms", "latency_ms", "reread_ms", "shadow_ms", "reads"}
    return {k: v for k, v in row.items() if k not in ignored} | dict(
        reads=[
            {k: v for k, v in obs.items() if k != "latency_ms"} for obs in row["reads"]
        ]
    )


def _receipt(row, read, sha):
    n = row["reads_requested"]
    require(
        type(n) is int
        and 0 <= n <= len(read["reads"])
        and same(n, row["reads_used"])
        and row["missing_read"] is False
        and row.get("multi_rate_gate") in GATES
        and row["playback"] in PLAYBACK
        and (read["kind"] == 5 or row.get("multi_rate_gate") is None),
        "invalid_receipt_evidence",
    )
    # All 2.5.33 receipts must carry multi_rate_gate, including null for
    # kind 1. Preserve a missing key in the original for the integrity veto
    # and the exposure report even when no multi-rate gate was applicable.
    # Reuse the existing one-read harness validation for effects and history.
    # Only this temporary copy uses the one-read convention. The original
    # counters are also revalidated by measure.score, including rereads.
    first = min(n, 1)
    projection = (
        {"multi_rate_gate": None} | row | dict(reads_requested=first, reads_used=first)
    )
    io.validated(projection, read, sha)


def _arm(manifest, arm):
    events, reads = arm["capture"], arm["reads"]
    order = [(k, i) for k, e in events.items() for i in range(len(e["clips"]))]
    _slots(reads, order)
    for k, i in order:
        _read(reads[k, i], events[k], events[k]["clips"][i])
    require(
        HEX.fullmatch(arm["reads_sha256"])
        and arm["receipts"].keys() == PROFILES.keys(),
        "wrong_profile_grid",
    )
    sha = list(bytes.fromhex(arm["reads_sha256"]))
    reports = {}
    for profile, suggestion in PROFILES.items():
        receipts = arm["receipts"][profile]
        _slots(receipts, order)
        settings = io.CONCURRENCY, suggestion
        measure.mock_load(receipts, settings, require_peak=True)
        for key, row in receipts.items():
            _receipt(row, reads[key], sha)
        reports[profile] = measure.score(
            manifest, events, reads, receipts, profile=settings
        )
    return reports


def validate(split, bundle):
    require(
        type(bundle) is dict and bundle.keys() == {"manifest", "cases", "h90", *ARMS},
        "bad_bridge_bundle",
    )
    for arm in ARMS:
        require(
            type(bundle[arm]) is dict
            and bundle[arm].keys() == {"capture", "reads", "reads_sha256", "receipts"},
            "wrong_arm",
        )
    _proof(split, bundle)
    results = {arm: _arm(bundle["manifest"], bundle[arm]) for arm in ARMS}
    for key, read in bundle["current"]["reads"].items():
        require(
            same(_content(read), _content(bundle["subordinate"]["reads"][key])),
            "ordinary_read_changed",
        )
    return results
