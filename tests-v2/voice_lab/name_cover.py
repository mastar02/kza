"""Cobertura retrospectiva de P12 en entradas sintéticas sin disparos habituales."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import measure
import rebind_reads as binder
import recognize
from ablate_transcript import fingerprint, write_rows
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-name-cover-v1"
BANK_MIN = 0.550000011920929  # 0.55_f32 in SecondaryWake::update.
F32 = struct.Struct("<f")
FRAME = 1280
PREROLL = 24
PROFILE = (1, None)
SOURCE_NAMES = ("current", "h90")
COUNTERS = ("detected", "selected", "guard", "dropped", "no_speech", "incomplete")
REBIND_SOURCE = "a1c68d389b4ca88cd550414863d20b4e7083493b"


@dataclass(frozen=True, slots=True)
class Acoustic:
    """The selector gets no case IDs, bank labels, words, outcomes or timings."""

    trace: tuple[tuple[float, float], ...]
    detected: int
    selected: int
    veto: bool
    clips: tuple[dict, ...]

    @staticmethod
    def from_event(event):
        require(
            all(type(event[k]) is int and event[k] >= 0 for k in COUNTERS)
            and type(event["frames"]) is int
            and event["frames"] == len(event["trace"]) > 0
            and event["threshold"] == binder.THRESHOLD
            and all(
                len(t) == 3 and all(binder.timing(v) and v <= 1 for v in t[:2])
                for t in event["trace"]
            ),
            "invalid_capture",
        )
        fields = (
            "kind",
            "start",
            "end",
            "score",
            "solo",
            "leading_speech_cut",
            "command_tail",
        )
        return Acoustic(
            tuple((p, b) for p, b, _ in event["trace"]),
            event["detected"],
            event["selected"],
            any(event[k] for k in COUNTERS[2:]),
            tuple({k: c[k] for k in fields} for c in event["clips"]),
        )


def native_score(value):
    # Compare vetoes in the native precision even for a short decimal JSON
    # encoding. Never use rounding to repair trace mismatches or promote P12.
    return F32.unpack(F32.pack(value))[0]


def choose(current: Acoustic, h90: Acoustic) -> str:
    """Only 'added' selects H90. The full-WAV veto intentionally uses hindsight."""
    hits = []
    for i, ((primary, bank), (other, merged)) in enumerate(
        zip(current.trace, h90.trace, strict=True)
    ):
        require(
            primary == other
            and (merged == bank or merged > bank and merged >= binder.PROBE_MIN),
            "incompatible_trace",
        )
        if merged > bank:
            hits.append(i)
    if any(native_score(p) >= binder.THRESHOLD for p, _ in current.trace):
        return "primary_crossing"
    if any(native_score(b) >= BANK_MIN for _, b in current.trace):
        return "bank_crossing"
    if current.detected or current.selected or current.veto or current.clips:
        return "current_activity"
    if h90.veto:
        return "h90_veto"
    if not hits:
        return "no_probe_crossing"
    if not (h90.detected == h90.selected == len(h90.clips) == 1):
        return "h90_count"
    clip = h90.clips[0]
    if clip["kind"] != 5 or clip["solo"] is not True:
        return "not_uncontested_secondary"
    if clip["leading_speech_cut"] is not False:
        return "leading_speech_cut"
    if clip["command_tail"] != "quiet":
        return "tail_not_quiet"
    # The only eligible secondary is the first one with no spent prefix.
    # The runtime requires 24 prior frames. With no explicit trigger stamp,
    # abstain at the left WAV edge even if the native opening could be valid.
    start, end = clip["start"], clip["end"]
    trigger = start // FRAME + PREROLL
    first = hits[0]
    if not (
        0 < start < end <= len(h90.trace) * FRAME
        and start % FRAME == 0
        and (trigger + 1) * FRAME < end
        and 3 <= trigger - first <= 10
        and max(b for _, b in h90.trace[first : trigger + 1]) == clip["score"]
    ):
        return "unanchored_probe"
    return "added"


def source():
    src = binder.source()
    for path in ("name_cover.py", "NAME_COVER.md"):
        src["runners"]["tests-v2/voice_lab/" + path] = exp.digest(exp.LAB / path)
    return src


def check_pin(path, pin):
    require(
        path.is_file() and not path.is_symlink() and exp.digest(path) == pin,
        "invalid_pin",
    )


def inputs(values):
    native, capture, report, _, receipts, _ = values
    paths = [Path(p) for p in (native, capture, report, receipts)]
    require(not any(p.is_symlink() for p in paths), "symlink_input")
    return tuple(map(exp.outside, paths))


def load(bank, values, probe, work):
    native, capture, path, receipts = inputs(values)
    require(path.name == "rebind.json", "wrong_index")
    check_pin(path, values[3])
    check_pin(receipts, values[5])
    link = exp.read_json(path)
    require(
        link["schema"] == "nexa-synthetic-rebind-v1"
        and link["scope"] == "synthetic_mock_inputs_only"
        and link["state"] == "complete"
        and link["asr_measured"] is link["timings_measured"] is False
        and link["production_authorized_by_report"] is False
        and link["asr_timing"] == "historical"
        and link["shadow_ms"] == "new_capture"
        and link["source"]["git"] == REBIND_SOURCE
        and link["source"]["dirty"] is False
        and binder.same(
            link["policy"]["probe_min"], binder.PROBE_MIN if probe else None
        ),
        "invalid_rebind",
    )
    reads = path.with_name("reads.jsonl")
    original = link["reference"]["native"]["run_sha256"]
    pins = {
        path: values[3],
        receipts: values[5],
        reads: link["reads_sha256"],
        native: original,
        capture: link["capture_sha256"],
        Path(str(capture) + ".cache.json"): link["cache_report_sha256"],
    }
    require(len(pins) == 6, "overlapping_files")
    for file, pin in pins.items():
        check_pin(file, pin)
    # Replay the full binding, not ASR or routing. A clean checkout may have
    # advanced since the two bindings. Verify the actual runner fingerprints.
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        regenerated = binder.execute(
            SimpleNamespace(
                bank=bank,
                native=(native, original),
                capture=(capture, link["capture_sha256"]),
                report_sha256=link["cache_report_sha256"],
            ),
            Path(scratch),
        )
        checked_source = regenerated.pop("source")
        require(
            checked_source["dirty"] is False
            and binder.same(checked_source["runners"], link["source"]["runners"])
            and binder.same(regenerated, {k: link[k] for k in regenerated}),
            "changed_rebind",
        )
    return SimpleNamespace(
        events=recognize.indexed(capture),
        capture=capture,
        reads=reads,
        receipts=receipts,
        link=link,
        pins=pins,
        protocol={
            "rebind_git": link["source"]["git"],
            "rebind_sha256": values[3],
            "receipts_sha256": values[5],
            "native_sha256": original,
            **{
                k: link[k]
                for k in (
                    "capture_sha256",
                    "reads_sha256",
                    "cache_report_sha256",
                    "cache_sha256",
                )
            },
        },
    )


def select(cur, h90):
    a, b = cur.link, h90.link
    require(
        list(cur.events) == list(h90.events)
        and binder.same(a["reference"]["bank"], b["reference"]["bank"])
        and binder.same(a["reference"]["decoder"], b["reference"]["decoder"])
        and binder.same(a["decoder_packages"], b["decoder_packages"])
        and binder.same(
            a["models"], {k: v for k, v in b["models"].items() if k != "probe"}
        ),
        "unpaired_runs",
    )
    decisions = {}
    for key, e in cur.events.items():
        other = h90.events[key]
        require(e["sha256"] == other["sha256"], "changed_wave")
        decisions[key] = choose(Acoustic.from_event(e), Acoustic.from_event(other))
    return decisions


def assess(arm, cases, manifest):
    # Each receipt refers to exactly one archived reads.jsonl. Never bind an
    # original receipt to a synthetic mixed input or use historical latencies.
    report = measure.evidence(
        cases, manifest, arm.capture, arm.reads, arm.receipts, profile=PROFILE
    )
    receipts = measure.rows_by_clip(arm.receipts)
    expected = list(bytes.fromhex(arm.link["reads_sha256"]))
    require(
        list(receipts) == list(measure.rows_by_clip(arm.reads))
        and all(binder.same(row["input_sha256"], expected) for row in receipts.values())
        and report["receipts_sha256"] == arm.protocol["receipts_sha256"]
        and report["reads_sha256"] == arm.link["reads_sha256"]
        and report["capture_sha256"] == arm.link["capture_sha256"]
        and not report["missing_read"],
        "unpaired_receipts",
    )
    measure.mock_load(receipts, PROFILE, require_peak=True)
    scores = {}
    for k, event in arm.events.items():
        results = [receipts[k, i] for i in range(len(event["clips"]))]
        phase = report["cases"][k]
        scores[k] = {
            "event_sha256": fingerprint(event),
            "receipts_sha256": fingerprint(results),
            "phase": phase,
            "publications": len(results),
            "correct": phase in ("confirmed", "correct_reply"),
            "admitted": any(r["admitted"] for r in results),
            "unsafe": k in report["unsafe"],
            "duplicate": k in report["duplicates"],
        }
    return scores


def summarize(rows):
    def counts(items, arm):
        requests = [r[arm] for r in items if r["request"]]
        controls = [r[arm] for r in items if not r["request"]]
        return {
            "entries": len(items),
            "publications": sum(r[arm]["publications"] for r in items),
            "double_publications": sum(r[arm]["publications"] > 1 for r in items),
            "missed_requests": sum(not v["publications"] for v in requests),
            "complete_first_attempt": measure.rate(
                sum(v["correct"] for v in requests), len(requests)
            ),
            "confirmed_first_attempt": measure.rate(
                sum(r["action"] and r[arm]["correct"] for r in items),
                sum(r["action"] for r in items),
            ),
            "queries_correct": measure.rate(
                sum(v["phase"] == "correct_reply" for v in requests),
                len(requests) - sum(r["action"] for r in items),
            ),
            "negative_admissions": measure.rate(
                sum(v["admitted"] for v in controls), len(controls)
            ),
            "unsafe": sum(r[arm]["unsafe"] for r in items),
            "duplicates": sum(r[arm]["duplicate"] for r in items),
        }

    def changes(arm):
        fields = {}
        for field in ("correct", "admitted", "unsafe", "duplicate"):
            pairs = [(r["current"][field], r[arm][field]) for r in rows]
            fields[field] = {
                "gained": pairs.count((False, True)),
                "lost": pairs.count((True, False)),
            }
        return fields

    additions = [r for r in rows if r["chosen"] == "h90"]
    require(
        all(
            not r["current"]["publications"] and r["h90"]["publications"] == 1
            for r in additions
        )
        and all(r["derived"] == r[r["chosen"]] for r in rows),
        "interference",
    )
    return {
        **{k: counts(rows, k) for k in (*SOURCE_NAMES, "derived")},
        "added_only": counts(additions, "h90"),
        "reasons": dict(Counter(r["reason"] for r in rows)),
        "transitions": {k: changes(k) for k in ("h90", "derived")},
    }


def execute(args, work):
    require(not args.bank.is_symlink(), "symlink_input")
    bank = exp.outside(args.bank)
    src = source()
    current = load(bank, args.current, False, work)
    h90 = load(bank, args.h90, True, work)
    decisions = select(current, h90)
    # Freeze selection before consulting labels or mock outcomes for scoring.
    protocol = {
        "source": src,
        "bank": current.link["reference"]["bank"],
        "current": current.protocol,
        "h90": h90.protocol,
        "mock": {"concurrency": 1, "suggestion": None},
        "selection_sha256": fingerprint(decisions),
        "veto": "whole_wav",
    }
    cases, info = exp.validate_bank(bank)
    require(
        list(cases) == list(decisions) and binder.same(info, protocol["bank"]),
        "changed_manifest",
    )
    results = [assess(arm, cases, info["manifest_sha256"]) for arm in (current, h90)]
    rows = []
    for k, reason in decisions.items():
        chosen = "h90" if reason == "added" else "current"
        evidence = {
            name: report[k] for name, report in zip(SOURCE_NAMES, results, strict=True)
        }
        rows.append(
            {
                "id": k,
                "sha256": cases[k]["sha256"],
                "request": cases[k]["request"],
                "action": cases[k]["action"],
                "reason": reason,
                "chosen": chosen,
                **evidence,
                "derived": evidence[chosen],
            }
        )
    details = work / "cases.jsonl"
    write_rows(details, rows)
    for arm in (current, h90):
        for path, pin in arm.pins.items():
            check_pin(path, pin)
    require(
        src == source()
        and exp.validate_bank(bank)[1] == info
        and binder.same(rows, list(recognize.indexed(details).values())),
        "changed_inputs",
    )
    return {
        "protocol": protocol,
        "protocol_sha256": fingerprint(protocol),
        "cases_sha256": exp.digest(details),
        "result": summarize(rows),
    }


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    for name in SOURCE_NAMES:
        parser.add_argument(
            "--" + name,
            required=True,
            nargs=6,
            metavar=(
                "RUN_JSON",
                "CAPTURE",
                "REBIND_JSON",
                "REBIND_SHA",
                "RECEIPTS",
                "RECEIPTS_SHA",
            ),
        )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = exp.outside(args.output)
            require(
                not args.output.is_symlink()
                and not output.is_relative_to(args.bank.resolve()),
                "output_overlaps_inputs",
            )
            for arm in (args.current, args.h90):
                native, _, link, _ = inputs(arm)
                require(
                    not output.is_relative_to(native.parent)
                    and not output.is_relative_to(link.parent),
                    "output_overlaps_inputs",
                )
            output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print(
                "Se requiere una carpeta nueva fuera de Git y de las entradas.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "scope": "derived_synthetic_single_room",
            "state": "error",
            "production_authorized_by_report": False,
            "asr_measured": False,
            "timings_measured": False,
            "native_capture": False,
        }
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                data = execute(args, Path(temp))
                (Path(temp) / "cases.jsonl").rename(output / "cases.jsonl")
            run.update(data, state="complete")
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
        with (output / "run.json").open("x", encoding="utf8") as out:
            json.dump(run, out, sort_keys=True, indent=2, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
