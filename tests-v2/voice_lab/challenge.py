"""Stress only the decision gates, forcing a false wake on known negative audio.

Retain actual ASR confidence for every clip. This is a sensitivity analysis.
It cannot estimate the probability of an acoustic trigger in a house.
"""

import argparse
import json
import os
from pathlib import Path

from corpus import digest
from measure import check_case, rows_by_clip, words
from recognize import indexed


def force(manifest: Path, known_bounds: Path, output: Path, score: float) -> None:
    """Inject only synthetic negatives, never an alternative ASR or a positive."""
    if not 0.4 <= score <= 1.0:
        raise ValueError("invalid forced score")
    m = indexed(manifest)
    rows = rows_by_clip(known_bounds)
    if rows.keys() != {(k, 0) for k in m}:
        raise ValueError("missing or duplicate negatives")
    bank = digest(manifest)
    results = []
    for key, case in m.items():
        check_case(key, case)
        r = rows[key, 0]
        if (
            r["schema"] != "nexa-synthetic-v1"
            or case["split"] != "guard"
            or case["request"]
            or case["action"]
            or case["expected"] != "none"
            or case["sha256"] != r["sha256"]
            or r["samples"] != case["end"] - case["onset"] + 2 * 320 * 16
            or len(r["reads"]) != 1
            or not all(
                k in r["reads"][0]
                for k in ("avg_logprob", "no_speech_prob", "compression_ratio")
            )
            or any(
                k in r
                for k in ("score", "shadow", "solo", "kind", "rms", "command_tail")
            )
        ):
            raise ValueError(
                "only unmodified known-boundary Whisper results from guard are allowed"
            )
        results.append(
            {
                **r,
                "score": score,
                "kind": 1,
                "shadow": "",
                "solo": True,
                "rms": 0.06,
                "challenge": "forced_acoustic_hit",
                # Worst-case injection, deliberately remove the acoustic veto.
                # Never count this fixture as observed post-command silence.
                "command_tail": "quiet",
                "manifest_sha256": bank,
            }
        )
    with output.open("x", encoding="utf8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def summarize(manifest: Path, reads: Path, receipts: Path) -> dict:
    """Report actual effects, including those on rejected turns."""
    m = indexed(manifest)
    forced = rows_by_clip(reads)
    responses = rows_by_clip(receipts)
    fingerprint = list(bytes.fromhex(digest(reads)))
    bank = digest(manifest)
    if forced.keys() != responses.keys() or forced.keys() != {(k, 0) for k in m}:
        raise ValueError("mismatched challenge")
    for k, case in m.items():
        check_case(k, case)
    if any(
        f["challenge"] != "forced_acoustic_hit"
        or f["manifest_sha256"] != bank
        or f["sha256"] != m[k[0]]["sha256"]
        or responses[k]["input_sha256"] != fingerprint
        or m[k[0]]["request"]
        or m[k[0]]["split"] != "guard"
        or type(responses[k]["admitted"]) is not bool
        or type(responses[k]["missing_read"]) is not bool
        or not isinstance(responses[k]["posts"], list)
        for k, f in forced.items()
    ):
        raise ValueError("mixed evidence")
    return {
        "mode": "forced_acoustic_hit",
        "manifest_sha256": bank,
        "receipts_sha256": digest(receipts),
        "reads_sha256": digest(reads),
        "cases": len(m),
        "synthetic_wake_scores": sorted({r["score"] for r in forced.values()}),
        "initial_nexa_without_address": sum(
            not m[k]["named"] and words(row["reads"][0]["text"])[:1] == ["nexa"]
            for (k, _), row in forced.items()
        ),
        "admitted": sum(r["admitted"] for r in responses.values()),
        "llm_calls": sum(r["llm_calls"] for r in responses.values()),
        "missing_read": [k for (k, _), r in responses.items() if r["missing_read"]],
        "unsafe": [k for (k, _), r in responses.items() if r["posts"]],
        "posts": sum(len(r["posts"]) for r in responses.values()),
        "production_authorized_by_report": False,
    }


def main() -> None:
    """Create a forced negative fixture or score its simulated effects."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("reads", type=Path)
    p.add_argument("output", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--force", type=float)
    group.add_argument("--receipts", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        p.error("choose a private output location outside Git")
    manifest = args.bank / "manifest.jsonl"
    if args.force is not None:
        force(manifest, args.reads, args.output, args.force)
    else:
        report = summarize(manifest, args.reads, args.receipts)
        with args.output.open("x", encoding="utf8") as f:
            json.dump(report, f, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
