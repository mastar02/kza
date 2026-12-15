"""Comprobar que la captura subordinada conserva la vía habitual sobre la misma inferencia."""

import json
import os
import sys
import tempfile
import wave
from collections import Counter
from pathlib import Path
from struct import Struct

import bridge_proof_inputs as source
import experiment as exp
import rebind_reads as binder
import recognize
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import COUNTERS, FRAME, METHODS
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-bridge-proof-v1"
F32 = Struct("<f")
PREROLL = 24
TAIL = 24


def native(value):
    return F32.unpack(F32.pack(value))[0]


def signature(clip):
    """The only volatile clip field is the time spent by live Parakeet."""
    return fingerprint({k: v for k, v in clip.items() if k != "shadow_ms"})


def compare_traces(ordinary, mixed, replay, issues):
    # With one recorded inference file even trace[][2] must match. No
    # comparison of lookup, total wall time or verifier duration.
    if not binder.same(ordinary, replay):
        issues.append("ordinary_trace_changed")
    if not binder.same([[p, t] for p, _, t in ordinary], [[p, t] for p, _, t in mixed]):
        issues.append("h90_primary_or_time_changed")
    if any(
        not (m == b or m > b and m >= binder.PROBE_MIN)
        for (_, b, _), (_, m, _) in zip(ordinary, mixed, strict=True)
    ):
        issues.append("incompatible_h90_bank")


def extra(ordinary, h90, entry, issues):
    """An extra may only reproduce the first H90 event of an idle WAV."""
    clip = entry["clips"][0]
    if any(ordinary[k] for k in COUNTERS) or any(
        e["detected"] != 1 or e["selected"] != 1 or any(e[k] for k in COUNTERS[2:])
        for e in (h90, entry)
    ):
        issues.append("contested_or_failed_capture")
    if not h90["clips"] or signature(clip) != signature(h90["clips"][0]):
        issues.append("not_first_h90_clip")
    if (
        clip["kind"] != 5
        or not clip["solo"]
        or clip["leading_speech_cut"]
        or clip["command_tail"] != "quiet"
        or not clip["shadow"].strip()
    ):
        issues.append("unverified_extra")
    first = source.first_probe(ordinary, h90)
    trigger = clip["start"] // FRAME + PREROLL
    post = clip["end"] - (trigger + 1) * FRAME
    through = clip["end"] // FRAME + TAIL
    if not (
        clip["start"] > 0
        and clip["end"] % FRAME == 0
        and 0 < post <= 5 * 16000
        and through <= entry["frames"]
        and first is not None
        and 3 <= trigger - first <= 10
        and clip["score"] == max(b for _, b, _ in h90["trace"][first : trigger + 1])
    ):
        issues.append("unanchored_extra")
    hits = [
        i
        for i, (p, b, _) in enumerate(ordinary["trace"])
        if native(p) >= binder.THRESHOLD or native(b) >= native(0.55)
    ]
    if any(i < through for i in hits):
        issues.append("ordinary_crossing_through_tail")
    if any(i >= through for i in hits):
        issues.append("later_ordinary_crossing")


def compare(key, case, streams, expected):
    ordinary, h90, entry = (streams[n][key] for n in METHODS)
    issues = []
    compare_traces(ordinary["trace"], h90["trace"], entry["trace"], issues)
    clips = {
        name: list(map(signature, streams[name][key]["clips"])) for name in METHODS
    }
    old, new = clips["current"], clips["subordinate"]
    added = len(new) > len(old)
    if old and old != new:
        issues.append("ordinary_clips_changed")
    if len(new) > 1:
        issues.append("multiple_publications")
    if entry["dropped"] > ordinary["dropped"]:
        issues.append("new_drop")
    if any(
        entry[k] != ordinary[k] + int(added and k in ("detected", "selected"))
        for k in COUNTERS
    ):
        issues.append("unexpected_counters")
    if added and not old:
        extra(ordinary, h90, entry, issues)
    if expected is False and added:
        issues.append("not_predicted")
    return {
        "id": key,
        "sha256": case["sha256"],
        "request": case["request"],
        "action": case["action"],
        "clips_sha256": clips,
        "counts": {
            name: {k: streams[name][key][k] for k in COUNTERS} for name in METHODS
        },
        "new_publication": added,
        "verified_extra": added and not issues,
        "predicted": expected,
        "issues": issues,
    }


def summarize(rows):
    new = [r for r in rows if r["verified_extra"]]
    result = {
        "entries": len(rows),
        "ordinary_clips": sum(len(r["clips_sha256"]["current"]) for r in rows),
        "ordinary_changed_entries": sum(
            "ordinary_clips_changed" in r["issues"] for r in rows
        ),
        "ordinary_trace_changes": sum(
            "ordinary_trace_changed" in r["issues"] for r in rows
        ),
        "new_publications": sum(
            max(
                0,
                len(r["clips_sha256"]["subordinate"])
                - len(r["clips_sha256"]["current"]),
            )
            for r in rows
        ),
        "verified_extras": {
            "total": len(new),
            "action_requests": sum(r["action"] for r in new),
            "queries": sum(r["request"] and not r["action"] for r in new),
            "controls": sum(not r["request"] for r in new),
        },
        "dropped_by_method": {
            name: sum(r["counts"][name]["dropped"] for r in rows) for name in METHODS
        },
        "blocked_entries": sum(bool(r["issues"]) for r in rows),
        "issues": dict(Counter(i for r in rows for i in r["issues"])),
    }
    if rows[0]["predicted"] is not None:
        pairs = [(r["predicted"], r["new_publication"]) for r in rows]
        result["prediction"] = {
            "both": pairs.count((True, True)),
            "neither": pairs.count((False, False)),
            "prediction_only": pairs.count((True, False)),
            "native_only": pairs.count((False, True)),
        }
    return result


def execute(args, work, captures, pins):
    src = source.source()
    source.check_pins(pins)
    cases, info = source.bank(args.bank)
    streams, protocol = source.load(captures, pins, src, cases, info)
    prediction = source.predictions(args, cases, streams)
    protocol.update(
        source=src, bank=info, causal_sha256=args.causal[1] if args.causal else None
    )
    rows = [compare(k, row, streams, prediction.get(k)) for k, row in cases.items()]
    output = work / "cases.jsonl"
    write_rows(output, rows)
    require(
        src == source.source()
        and source.bank(args.bank)[1] == info
        and binder.same(rows, list(recognize.indexed(output).values())),
        "changed_inputs",
    )
    source.check_pins(pins)
    result = summarize(rows)
    return {
        "state": "blocked" if result["blocked_entries"] else "complete",
        "protocol": protocol,
        "protocol_sha256": fingerprint(protocol),
        "cases_sha256": exp.digest(output),
        "result": result,
    }


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    for name in METHODS:
        parser.add_argument(
            "--" + name,
            nargs=3,
            required=True,
            metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
        )
    parser.add_argument("--causal", nargs=2, metavar=("CASES_JSONL", "SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            captures, pins = source.locate(args)
            output = exp.outside(args.output)
            require(
                not args.output.is_symlink()
                and all(
                    not output.is_relative_to(p.resolve())
                    and not p.resolve().is_relative_to(output)
                    for p in (*pins, args.bank)
                ),
                "overlap",
            )
            output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print(
                "Se requieren archivos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "state": "error",
            "scope": "synthetic_capture_only",
            "production_authorized_by_report": False,
            "actions_measured": False,
            "asr_measured": False,
            "timings_measured": False,
            "parakeet_weights_verified": False,
        }
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                data = execute(args, Path(temp), captures, pins)
                (Path(temp) / "cases.jsonl").rename(output / "cases.jsonl")
            run.update(data)
        except Invalid as exc:
            run["error"] = exc.args[0]
        except (
            ValueError,
            OSError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            EOFError,
            wave.Error,
        ) as exc:
            run.update(error="invalid_or_missing_evidence", category=type(exc).__name__)
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return {"complete": 0, "blocked": 3, "error": 2}[run["state"]]
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
