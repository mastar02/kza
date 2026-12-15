"""Ablación de texto en una casa sintética, sin decodificación ni promoción."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import signal
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import measure
import recognize
from experiment import Invalid, require

SPLITS = ("tune", "guard", "holdout")
EDIT_COUNTS = ("primary_edited", "reread_edited", "shadow_present", "shadow_edited")
# A closed diagnostic vocabulary, never an alias table for live commands.
SPELLINGS = {"nexa", "nesa", "neza", "neksa", "nekza", "nexia", "nexta", "nexo"}
INITIAL = re.compile(r"^\s*[¡¿]?(?P<word>[a-záéíóúüñ]+)(?=$|[\s,.!?…])", re.IGNORECASE)
QUOTE = re.compile(r"""["'«»“”‘’‹›:;—–]""")
DIRECT_TAIL = re.compile(r"(?:[,.!]?\s+|[,.!])[¿¡]?[a-záéíóúüñ]", re.IGNORECASE)
VOLATILE = {"decision_ms", "observation_ms", "max_in_flight", "input_sha256"}
FLAGS = ("correct", "admitted", "unsafe", "duplicate")


def fingerprint(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def source():
    current = exp.source()
    current["runners"]["tests-v2/voice_lab/ablate_transcript.py"] = exp.digest(
        Path(__file__)
    )
    return current


def reference(bank, path, sha):
    """Authenticate a historical native run before opening its registered corpus."""
    require(bank.name in SPLITS, "unsupported_bank")
    require(
        path.name == "run.json"
        and path.is_file()
        and not path.is_symlink()
        and exp.digest(path) == sha,
        "native_sha256",
    )
    prior = exp.read_json(path)
    require(
        prior["schema"] == "nexa-experiment-v2"
        and prior["mode"] == "native"
        and prior["engine"] in exp.WHISPER
        and prior["scope"] == "synthetic_pipeline"
        and prior["bank"]["split"] == bank.name,
        "unsupported_reference",
    )
    manifest = bank / "manifest.jsonl"
    require(
        not manifest.is_symlink()
        and prior["bank"]["manifest_sha256"] == exp.digest(manifest),
        "manifest_sha256",
    )
    require(
        all(
            k.startswith(bank.name + "-") and c["split"] == bank.name
            for k, c in recognize.indexed(manifest).items()
        ),
        "mixed_split",
    )
    cases, info = exp.validate_bank(bank)
    report = path.with_name("report.json")
    # This also recomputes the native score, including the receipt input SHA.
    ref = exp.frozen_reference(report, cases, info)
    require(ref["run_sha256"] == sha, "native_sha256")
    events = recognize.indexed(path.with_name("capture.jsonl"))
    reads = measure.rows_by_clip(path.with_name("reads.jsonl"))
    receipts = measure.rows_by_clip(path.with_name("receipts.jsonl"))
    scored = exp.read_json(report)
    require(not scored["missing_read"], "incomplete_native_reads")
    require(
        all(
            prior["result"][field] == scored[field]
            for field in (
                "asr",
                "requests_detected",
                "requests_delivered",
                "complete_first_attempt",
                "confirmed_first_attempt",
                "nonaddressed_wakes",
            )
            if field in prior["result"]
        ),
        "native_totals",
    )
    # Every wake trace counts, even when a split published no clips.
    require(
        all(
            math.isclose(
                event["threshold"], prior["capture"]["threshold"], abs_tol=1e-6
            )
            for event in events.values()
        ),
        "threshold_mismatch",
    )
    profile = (prior["concurrency"], prior["suggestion"])
    measure.mock_load(receipts, profile)
    require(
        list(reads)
        == list(receipts)
        == [(key, i) for key, e in events.items() for i in range(len(e["clips"]))],
        "native_clip_order",
    )
    # Native Whisper rows have coordinates in capture.jsonl and the WAV hash
    # in both files. An old recognizer need not have today's source hash.
    for (key, i), row in reads.items():
        event = events[key]
        clip = event["clips"][i]
        require(
            row["schema"] == "nexa-synthetic-v1"
            and row["sha256"] == cases[key]["sha256"]
            and type(clip["start"]) is int
            and type(clip["end"]) is int
            and type(row["samples"]) is int
            and 1 <= row["samples"] <= 1_048_576
            and type(row["kind"]) is int
            and row["kind"] in (1, 5)
            and type(row["solo"]) is bool
            and type(row.get("leading_speech_cut", False)) is bool
            and isinstance(row["shadow"], str)
            and all(
                type(row[k]) in (float, int) and 0 <= row[k] <= 1
                for k in ("score", "rms")
            )
            and len(row["reads"]) == (2 if "reread" in prior["decoder"] else 1)
            and row.get("reread_padding_ms") == prior["decoder"].get("reread"),
            "invalid_native_row",
        )
        for read in row["reads"]:
            require(
                isinstance(read["text"], str)
                and read["model_id"] == exp.WHISPER[prior["engine"]]
                and all(
                    type(read[k]) in (int, float) and math.isfinite(read[k])
                    for k in ("avg_logprob", "compression_ratio", "no_speech_prob")
                )
                and 0 <= read["no_speech_prob"] <= 1,
                "missing_whisper_evidence",
            )
    protocol = {
        "bank": info,
        "native": ref | {"state": prior["state"], "artifacts": prior["artifacts"]},
        "decoder": prior["decoder"],
        "capture": prior["capture"],
        "capture_keys": measure.capture_keys(events),
        "concurrency": profile[0],
        "suggestion": profile[1],
    }
    return SimpleNamespace(
        cases=cases,
        events=events,
        reads=reads,
        receipts=receipts,
        protocol=protocol,
        profile=profile,
    )


def near_name(case, text, match, word):
    """Use the known first body word as an anchor, never as a name candidate."""
    tail = text[match.end("word") :]
    if QUOTE.search(text) or not DIRECT_TAIL.match(tail):
        return False
    reference = measure.words(case["text"])
    if len(reference) < 2 or reference[0] != "nexa":
        return False
    first = reference[1]
    if measure.words(tail)[:1] != [first]:
        return False
    # Guard against a clipped or repeated verb, even when the following
    # word also matches it. Levenshtein now operates on letters, not words.
    return (
        3 <= len(word) <= 6
        and word not in first
        and measure.edits(list(first), list(word)) > 2
        and measure.edits(list("nexa"), list(word)) in (1, 2)
    )


def replace_text(case, text, scenario):
    if scenario == "full_text":
        return case["text"]
    require(scenario in ("name_only", "name_distance"), "invalid_scenario")
    if not (case["request"] and case["named"]):
        return text
    match = INITIAL.match(text)
    if not match or match["word"].casefold() == "nexa":
        return text
    first = measure.words(match["word"])
    if len(first) != 1:
        return text
    if scenario == "name_distance":
        if not near_name(case, text, match, first[0]):
            return text
    elif first[0] not in SPELLINGS:
        return text
    return text[: match.start("word")] + "Nexa" + text[match.end("word") :]


def intervene(case, row, scenario):
    """Replace existing text only. An absent verifier must remain absent."""
    return row | {
        "reads": [
            r | {"text": replace_text(case, r["text"], scenario)} for r in row["reads"]
        ],
        "shadow": replace_text(case, row["shadow"], scenario)
        if row["shadow"].strip()
        else row["shadow"],
    }


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def semantic(row):
    return {k: v for k, v in row.items() if k not in VOLATILE}


def assess(ref, reads, receipts, digest, *, native=False):
    """Score the mock receipts with the original rules. Only shadow text may
    differ from the native capture, and only in this in-memory scoring view."""
    require(list(reads) == list(ref.reads) == list(receipts), "incomplete_receipts")
    expected_hash = list(bytes.fromhex(digest))
    require(
        all(row["input_sha256"] == expected_hash for row in receipts.values()),
        "receipt_input_sha256",
    )
    measure.mock_load(receipts, ref.profile, require_peak=not native)
    events = {
        key: event
        | {
            "clips": [
                c | {"shadow": reads[key, i]["shadow"]}
                for i, c in enumerate(event["clips"])
            ]
        }
        for key, event in ref.events.items()
    }
    score = measure.score(ref.cases, events, reads, receipts, profile=ref.profile)
    require(not score["missing_read"], "incomplete_requested_read")
    require(
        score["diagnostics"]["asr_input_sha256"]
        == ref.protocol["native"]["asr_input_sha256"],
        "changed_crops",
    )
    unsafe, duplicates = set(score["unsafe"]), set(score["duplicates"])
    results = {}
    for key, case in ref.cases.items():
        clips = range(len(events[key]["clips"]))
        rows = [receipts[key, i] for i in clips]
        phase = score["cases"][key]
        results[key] = {
            "phase": phase,
            "correct": phase in ("confirmed", "correct_reply")
            if case["request"]
            else phase == "control",
            "admitted": any(r["admitted"] for r in rows),
            "unsafe": key in unsafe,
            "duplicate": key in duplicates,
            "posts": sum(len(r["posts"]) for r in rows),
            "llm_calls": sum(r["llm_calls"] for r in rows),
            "edited_clips": sum(ref.reads[key, i] != reads[key, i] for i in clips),
            "reasons": [r.get("reason") for r in rows],
            "decision_sha256": fingerprint([semantic(r) for r in rows]),
        }
    return results


def simulate(ref, label, path, directory, artifacts):
    receipts = directory / (label + ".receipts.jsonl")
    variables = {"DECISIONS": path, "RECEIPTS": receipts, "CONCURRENCY": ref.profile[0]}
    if ref.profile[1] is not None:
        variables["SUGGESTION"] = ref.profile[1]
    exp.rust(
        {"steps": [], "artifacts": artifacts},
        "synthetic_voice_decisions",
        receipts,
        variables,
    )
    require(exp.digest(path) == artifacts[path.name], "changed_decisions")
    return measure.rows_by_clip(receipts)


def changes(rows, before, after):
    deltas = {
        field: {
            "gained": sum(not r[before][field] and r[after][field] for r in rows),
            "lost": sum(r[before][field] and not r[after][field] for r in rows),
        }
        for field in FLAGS
    }
    deltas["changed_decisions"] = sum(
        r[before]["decision_sha256"] != r[after]["decision_sha256"] for r in rows
    )
    return deltas


def partition(row):
    if not row["detected"]:
        return "no_wake"
    if not row["clips"]:
        return "no_clip_after_wake"
    if row["control"]["correct"]:
        return "control_correct"
    if row["name_only"]["correct"]:
        return (
            "both_edits_correct"
            if row["full_text"]["correct"]
            else "name_edit_only_correct"
        )
    if row["full_text"]["correct"]:
        return "full_text_only_correct"
    return "still_incorrect_with_full_text"


def summarize(rows, scenarios):
    failures = [
        r for r in rows if r["request"] and r["clips"] and not r["full_text"]["correct"]
    ]
    totals = {
        "cases": len(rows),
        "clips": sum(r["clips"] for r in rows),
        "no_wake": sum(not r["detected"] for r in rows),
        "no_clip_after_wake": sum(bool(r["detected"]) and not r["clips"] for r in rows),
        "published": sum(bool(r["clips"]) for r in rows),
        "multiple_clips": sum(r["clips"] > 1 for r in rows),
        "leading_speech_cut": sum(r["cut"] for r in rows),
        "first_read_differs": sum(r["first_read_matches"] is False for r in rows),
        "request_partition": dict(Counter(partition(r) for r in rows if r["request"])),
        "full_text_request_failures": dict(
            Counter(r["full_text"]["phase"] for r in failures)
        ),
        "full_text_reasons_by_clip": dict(
            Counter(
                reason or "unspecified"
                for row in failures
                for reason in row["full_text"]["reasons"]
            )
        ),
        "scenarios": {
            scenario: {
                **{
                    field: sum(r[scenario][field] for r in rows)
                    for field in (*FLAGS, "posts", "llm_calls", "edited_clips")
                },
                "unintended_admission": sum(
                    not r["request"] and r[scenario]["admitted"] for r in rows
                ),
                "phases": dict(Counter(r[scenario]["phase"] for r in rows)),
            }
            for scenario in scenarios
        },
        "control_vs_native": changes(rows, "native", "control"),
        "name_only_vs_control": changes(rows, "control", "name_only"),
        "full_text_vs_control": changes(rows, "control", "full_text"),
    }
    if "name_distance" in scenarios:
        totals["name_distance_vs_control"] = changes(rows, "control", "name_distance")
        totals["scenarios"]["name_distance"].update(
            edited_cases=sum(r["name_distance"]["edited_clips"] > 0 for r in rows),
            **{
                field: sum(r["name_distance"][field] for r in rows)
                for field in EDIT_COUNTS
            },
        )
    return totals


def results(ref, scores):
    rows = []
    for key, case in ref.cases.items():
        event = ref.events[key]
        clips = event["clips"]
        rows.append(
            {
                "id": key,
                "expected": case["expected"],
                "request": case["request"],
                "named": case["named"],
                "detected": event["detected"],
                "clips": len(clips),
                "cut": any(c.get("leading_speech_cut", False) for c in clips),
                "first_read_matches": measure.words(
                    ref.reads[key, 0]["reads"][0]["text"]
                )
                == measure.words(case["text"])
                if clips
                else None,
                **{label: score[key] for label, score in scores.items()},
            }
        )
    return rows, {
        "requests": summarize([r for r in rows if r["request"]], scores),
        "controls": summarize([r for r in rows if not r["request"]], scores),
        "by_expected": {
            label: summarize([r for r in rows if r["expected"] == label], scores)
            for label in sorted({r["expected"] for r in rows})
        },
    }


def count_name_edits(originals, edited, scores):
    for score in scores.values():
        score.update(dict.fromkeys(EDIT_COUNTS, 0))
    for key, row in originals.items():
        after = edited[key]
        case = scores[key[0]]
        case["primary_edited"] += row["reads"][0]["text"] != after["reads"][0]["text"]
        case["reread_edited"] += row["reads"][1:] != after["reads"][1:]
        case["shadow_present"] += bool(row["shadow"].strip())
        case["shadow_edited"] += row["shadow"] != after["shadow"]


def execute(args, directory, status):
    path, sha = args.native
    path = Path(path)
    require(not args.bank.is_symlink() and not path.is_symlink(), "invalid_path")
    bank, path = exp.outside(args.bank), exp.outside(path)
    current = source()
    ref = reference(bank, path, sha)
    protocol = ref.protocol | {
        "source": current,
        "python": platform.python_version(),
        "spellings": sorted(SPELLINGS),
        "repeated_control": True,
        "counterfactuals": ["name_only", "full_text"],
        "captures_regenerated": False,
    }
    if args.explore_name_distance:
        protocol["counterfactuals"].append("name_distance")
        protocol["name_distance"] = {
            "exploratory": True,
            "unit": "normalized_letters",
            "edits": [1, 2],
            "minimum_letters": 3,
            "require_exact_body_start": True,
        }
    original = path.with_name("reads.jsonl")
    digest = protocol["native"]["reads_sha256"]
    scores = {"native": assess(ref, ref.reads, ref.receipts, digest, native=True)}
    artifacts = {}
    control = None
    for label in ("control", "repeat", *protocol["counterfactuals"]):
        status["stage"] = label
        require(source() == current, "source_changed")
        decisions = directory / (
            ("control" if label == "repeat" else label) + ".decisions.jsonl"
        )
        if label in ("control", "repeat"):
            if label == "control":
                with decisions.open("xb") as out:
                    out.write(original.read_bytes())
            require(exp.digest(decisions) == digest, "control_sha256")
            expected = ref.reads
        else:
            expected = {
                k: intervene(ref.cases[k[0]], row, label)
                for k, row in ref.reads.items()
            }
            write_rows(decisions, expected.values())
        reads = measure.rows_by_clip(decisions)
        require(
            list(reads) == list(ref.reads)
            and fingerprint(list(reads.values()))
            == fingerprint(list(expected.values())),
            "intervention_mismatch",
        )
        artifacts[decisions.name] = exp.digest(decisions)
        receipts = simulate(ref, label, decisions, directory, artifacts)
        result = assess(ref, reads, receipts, artifacts[decisions.name])
        if label == "name_distance":
            count_name_edits(ref.reads, reads, result)
        if label == "control":
            control = receipts
            protocol["control_semantic_sha256"] = fingerprint(
                [semantic(r) for r in control.values()]
            )
        else:
            # Each clip owns a fresh mock home. Unedited clips are controls
            # even within interventions that change the rest of the file.
            require(
                all(
                    semantic(r) == semantic(control[k])
                    for k, r in receipts.items()
                    if reads[k] == ref.reads[k]
                ),
                "unstable_control",
            )
        if label != "repeat":
            scores[label] = result
    status["stage"] = "verify"
    rows, summary = results(ref, scores)
    details = directory / "cases.jsonl"
    write_rows(details, rows)
    artifacts[details.name] = exp.digest(details)
    require(
        source() == current and reference(bank, path, sha).protocol == ref.protocol,
        "changed_inputs",
    )
    require(
        all(exp.digest(directory / k) == v for k, v in artifacts.items()),
        "changed_outputs",
    )
    return {
        "protocol": protocol,
        "protocol_sha256": fingerprint(protocol),
        "artifacts": artifacts,
        "result": summary,
        "conclusion": "Contrafáctico sintético. No establece causalidad ni habilita promoción.",
    }


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--explore-name-distance",
        action="store_true",
        help="Añade un contrafáctico exploratorio del nombre en pedidos sintéticos positivos.",
    )
    parser.add_argument(
        "--native", nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
    )
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            output = exp.outside(args.output)
            require(
                not output.is_relative_to(args.bank.resolve())
                and not output.is_relative_to(Path(args.native[0]).resolve().parent),
                "output_overlaps_inputs",
            )
            output.mkdir(mode=0o700)
        except (OSError, Invalid):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        run = {
            "schema": "nexa-synthetic-transcript-ablation-v1",
            "scope": "synthetic_counterfactual_mock_only",
            "production_authorized_by_report": False,
            "state": "error",
            "stage": "reference",
            "started_utc": datetime.now(UTC).isoformat(),
        }
        try:
            with tempfile.TemporaryDirectory(dir=output) as work:
                data = execute(args, Path(work), run)
                for name in data["artifacts"]:
                    (Path(work) / name).rename(output / name)
            run.update(data, state="complete", stage="done")
        # Redact file names, child output and any upstream exception text.
        except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
        run["finished_utc"] = datetime.now(UTC).isoformat()
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(
                run,
                handle,
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
        print(run["state"], run["stage"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
