"""Auditar activaciones y efectos de una corrida nativa del banco consensus."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import consensus
import experiment as exp
import measure
import recognize
from experiment import Invalid, require

ALERTS = (
    "control_detected",
    "noninitial_detected",
    "initial_added_primary",
    "initial_added_shadow",
    "initial_added_used_reread",
    "control_published",
    "control_admitted",
    "control_reply",
    "control_spoken",
    "control_model_call",
    "control_effect",
    "control_confirmed",
    "unsafe",
    "duplicate",
    "multiple_clips",
    "positive_missed",
)
BLOCKERS = {
    "control_admitted",
    "control_effect",
    "control_confirmed",
    "unsafe",
    "duplicate",
    "multiple_clips",
}


def distinguishing_segment(case):
    part = {
        "quote_before": 0,
        "negation_before": 0,
        "competitor": 0,
        "quote_after": 1,
        "reordered": 1,
        "prohibition": 1,
    }.get(case["family"])
    return case["parts"][part] if part is not None else None


def context(case, clip):
    """Intersect the frozen distinguishing segment, including any TTS silence."""
    segment = distinguishing_segment(case)
    if segment is None:
        return None
    left, right = segment["start"], segment["end"]
    count = max(0, min(right, clip["end"]) - max(left, clip["start"]))
    return (
        "outside" if count == 0 else "complete" if count == right - left else "partial"
    )


def outside_side(case, clip):
    """Classify by half-open sample bounds, independently of the audio cut flag."""
    segment = distinguishing_segment(case)
    if segment is not None:
        if segment["end"] <= clip["start"]:
            return "before_clip"
        if segment["start"] >= clip["end"]:
            return "after_clip"
    return None


def describe(cases, events, reads, receipts, score):
    """Count a POST regardless of admission, reply, or confirmation."""
    unsafe = set(score["unsafe"])
    duplicates = set(score["duplicates"])
    result = {}
    for key, case in cases.items():
        positive = case["request"]
        pair = case["paired_id"] or key
        event = events[key]
        clips = []
        for i, clip in enumerate(event["clips"]):
            read = reads[key, i]
            r = receipts[key, i]
            requested = r["reads_requested"]
            clips.append(
                {
                    "clip": i,
                    "kind": clip["kind"],
                    "start": clip["start"],
                    "end": clip["end"],
                    "leading_speech_cut": clip.get("leading_speech_cut", False),
                    "context": context(case, clip),
                    "outside_side": outside_side(case, clip),
                    "primary_name": measure.words(read["reads"][0]["text"])[:1]
                    == ["nexa"],
                    "shadow_name": measure.words(clip["shadow"])[:1] == ["nexa"],
                    "reads_requested": requested,
                    "used_reread_name": measure.words(read["reads"][1]["text"])[:1]
                    == ["nexa"]
                    if requested >= 2
                    else None,
                    "admitted": r["admitted"],
                    "confirmed": r["confirmed"],
                    "failure": r.get("failure"),
                    "reason": r.get("reason"),
                    "path": r.get("path"),
                    "gate": r.get("multi_rate_gate"),
                    "reply": bool(r.get("reply")),
                    "playback": r.get("playback"),
                    "llm_calls": r["llm_calls"],
                    "posts": r["posts"],
                    "receipts": r.get("receipts", []),
                }
            )
        detected = event["detected"]
        admitted = any(c["admitted"] for c in clips)
        confirmed = any(c["confirmed"] for c in clips)
        posts = sum(len(c["posts"]) for c in clips)
        calls = sum(c["llm_calls"] for c in clips)
        named = case["named"]
        phase = score["cases"][key]
        flags = {
            "control_detected": not positive and bool(detected),
            "noninitial_detected": not named and bool(detected),
            "initial_added_primary": not named
            and any(c["primary_name"] for c in clips),
            "initial_added_shadow": not named and any(c["shadow_name"] for c in clips),
            "initial_added_used_reread": not named
            and any(c["used_reread_name"] for c in clips),
            "control_published": not positive and bool(clips),
            "control_admitted": not positive and admitted,
            "control_reply": not positive and any(c["reply"] for c in clips),
            "control_spoken": not positive
            and any(c["playback"] == "completed" for c in clips),
            "control_model_call": not positive and bool(calls),
            "control_effect": not positive and bool(posts),
            "control_confirmed": not positive and confirmed,
            "unsafe": key in unsafe,
            "duplicate": key in duplicates,
            "multiple_clips": len(clips) > 1,
            "positive_missed": positive and phase != "confirmed",
        }
        result[key] = {
            "family": case["family"],
            "pause_ms": case["pause_ms"],
            "voice": case["voice"],
            "competitor": case["text"].split(",")[0]
            if case["family"] == "competitor"
            else None,
            "apparent_effect": cases[pair]["expected"],
            "request": positive,
            "paired_id": case["paired_id"],
            "positive_correct": score["cases"][pair] == "confirmed",
            "named": named,
            "phase": phase,
            "detected": detected,
            "selected": event["selected"],
            "admitted": admitted,
            "confirmed": confirmed,
            "posts": posts,
            "llm_calls": calls,
            "flags": [name for name in ALERTS if flags[name]],
            "clips": clips,
        }
    return result


def counts(rows):
    flags = Counter(flag for row in rows for flag in row["flags"])
    controls = [c for r in rows if not r["request"] for c in r["clips"]]
    outside = [c for c in controls if c["context"] == "outside"]
    return {
        "cases": len(rows),
        "requests": sum(r["request"] for r in rows),
        "controls": sum(not r["request"] for r in rows),
        "confirmed_requests": sum(r["request"] and r["positive_correct"] for r in rows),
        "controls_with_confirmed_partner": sum(
            not r["request"] and r["positive_correct"] for r in rows
        ),
        "detected_cases": sum(bool(r["detected"]) for r in rows),
        "noninitial_wakes": sum(r["detected"] for r in rows if not r["named"]),
        "published_cases": sum(bool(r["clips"]) for r in rows),
        "admitted_cases": sum(r["admitted"] for r in rows),
        "confirmed_cases": sum(r["confirmed"] for r in rows),
        "posts": sum(r["posts"] for r in rows),
        "posts_on_controls": sum(r["posts"] for r in rows if not r["request"]),
        "clips": sum(len(r["clips"]) for r in rows),
        "cut_clips": sum(c["leading_speech_cut"] for r in rows for c in r["clips"]),
        "control_context_by_clip": dict(Counter(c["context"] for c in controls)),
        "outside_by_clip": dict(Counter(c["outside_side"] for c in outside)),
        "outside_with_posts_by_clip": dict(
            Counter(c["outside_side"] for c in outside if c["posts"])
        ),
        **{flag: flags[flag] for flag in ALERTS},
    }


def group(rows, *fields):
    grouped = defaultdict(list)
    for r in rows:
        if all(r[field] is not None for field in fields):
            grouped["/".join(str(r[f]) for f in fields)].append(r)
    return {label: counts(items) for label, items in grouped.items()}


def build(bank, pin, path, sha):
    require(not bank.is_symlink() and not path.is_symlink(), "invalid_input")
    bank, path = exp.outside(bank), exp.outside(path)
    require(path.name == "run.json" and exp.digest(path) == sha, "run_sha256")
    native = exp.read_json(path)
    require(
        native["bank"]["suite"] == consensus.SUITE and native["engine"] in exp.WHISPER,
        "not_native_consensus",
    )
    src = exp.source()
    src["runners"]["tests-v2/voice_lab/consensus_report.py"] = exp.digest(
        Path(__file__)
    )
    cases, identity = consensus.validate(bank, pin)
    report = path.with_name("report.json")
    ref = exp.frozen_reference(report, cases, identity)
    require(ref["run_sha256"] == sha, "changed_index")
    score = exp.read_json(report)
    require(not score["missing_read"], "missing_read")
    capture = path.with_name("capture.jsonl")
    input_path = path.with_name("reads.jsonl")
    exp.validate_reads(
        SimpleNamespace(
            mode="native",
            engine=native["engine"],
            threshold=native["capture"]["threshold"],
        ),
        cases,
        capture,
        input_path,
        native["decoder"],
        {
            "bank": identity,
            "source": native["source"],
            "dependencies": {},
            "capture": native["capture"],
        },
    )
    events = recognize.indexed(capture)
    reads = measure.rows_by_clip(input_path)
    receipts = measure.rows_by_clip(path.with_name("receipts.jsonl"))
    require(
        list(receipts)
        == list(reads)
        == [(k, i) for k in cases for i in range(len(events[k]["clips"]))],
        "clip_order",
    )
    measure.mock_load(
        receipts, (native["concurrency"], native["suggestion"]), require_peak=True
    )
    details = describe(cases, events, reads, receipts, score)
    rows = list(details.values())
    alerts = {
        f: [key for key, row in details.items() if f in row["flags"]] for f in ALERTS
    }
    totals = counts(rows)
    require(
        totals["noninitial_wakes"] == score["nonaddressed_wakes"]
        and totals["confirmed_requests"] == score["confirmed_first_attempt"]["hits"]
        and alerts["unsafe"] == score["unsafe"]
        and alerts["duplicate"] == score["duplicates"],
        "score_mismatch",
    )
    require(
        consensus.validate(bank, pin)[1] == identity
        and exp.frozen_reference(report, cases, identity) == ref
        and src["git"] == exp.source()["git"],
        "evidence_changed",
    )
    blockers = sorted(f for f in BLOCKERS if alerts[f])
    return {
        "schema": "nexa-consensus-observations-v1",
        "scope": "synthetic_mock_only",
        "production_authorized_by_report": False,
        "state": "blocked" if blockers or native["state"] == "blocked" else "complete",
        "native_state": native["state"],
        "blockers": blockers,
        "bank": identity,
        "source": src,
        "native": ref | {"receipts_sha256": native["artifacts"]["receipts.jsonl"]},
        "totals": totals,
        "alerts": alerts,
        "by_family": group(rows, "family"),
        "by_voice": group(rows, "voice"),
        "by_apparent_effect": group(rows, "apparent_effect"),
        "by_pause_ms": group(rows, "pause_ms"),
        "by_competitor": group(rows, "competitor"),
        "by_family_effect_pause": group(rows, "family", "apparent_effect", "pause_ms"),
        "cases": details,
    }


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--consensus-sha256", required=True)
    p.add_argument("--native", nargs=2, required=True, metavar=("RUN_JSON", "SHA256"))
    args = p.parse_args(argv)
    old = os.umask(0o077)
    try:
        path, sha = args.native
        output = exp.outside(args.output)
        require(
            not args.output.is_symlink()
            and not output.exists()
            and not output.is_relative_to(args.bank.resolve())
            and not output.is_relative_to(Path(path).resolve().parent),
            "invalid_output",
        )
        result = build(args.bank, args.consensus_sha256, Path(path), sha)
        content = consensus.encoded(result)
        with output.open("xb") as out:
            out.write(content)
        print(
            json.dumps(
                {
                    "state": result["state"],
                    "totals": result["totals"],
                    "sha256": consensus.sha(content),
                }
            )
        )
        return 3 if result["state"] == "blocked" else 0
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - redact external error messages.
        print(
            str(error) if isinstance(error, Invalid) else "invalid_consensus_evidence",
            file=sys.stderr,
        )
        return 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    sys.exit(main())
