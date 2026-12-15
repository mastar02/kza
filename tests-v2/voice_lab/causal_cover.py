"""Contraste sintético de P12 con prioridad habitual hasta el cierre de cola."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import wave
from dataclasses import asdict
from pathlib import Path

import causal_cover_cache as cache
import causal_cover_report as report
import causal_cover_stream as live
import experiment as exp
import name_cover as base
import rebind_reads as binder
import recognize
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-causal-cover-v1"
FILES = (
    "causal_cover.py",
    "causal_cover_cache.py",
    "causal_cover_report.py",
    "causal_cover_stream.py",
    "CAUSAL_COVER.md",
)


def source():
    state = base.source()
    for name in FILES:
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def paired(current, h90):
    a, b = current.link, h90.link
    require(
        list(current.events) == list(h90.events)
        and binder.same(a["reference"]["bank"], b["reference"]["bank"])
        and binder.same(a["reference"]["decoder"], b["reference"]["decoder"])
        and binder.same(a["decoder_packages"], b["decoder_packages"])
        and binder.same(
            a["models"], {k: v for k, v in b["models"].items() if k != "probe"}
        ),
        "unpaired_runs",
    )
    return a["reference"]["bank"]


def resolve(current, h90, signals):
    decisions = {}
    for k, cur in current.events.items():
        candidate = h90.events[k]
        require(cur["sha256"] == candidate["sha256"], "changed_wave")
        frames = live.project(
            cur, candidate, signals[k] if signals is not None else None
        )
        decisions[k] = live.decide(frames)
        # Confirm file integrity, including incompatible suffixes, separately.
        # The frozen resolution cannot see, skip or veto based on this suffix.
        for _ in frames:
            pass
    return decisions


def execute(args, work):
    require(not args.bank.is_symlink(), "symlink_input")
    bank = exp.outside(args.bank)
    src = source()
    current = base.load(bank, args.current, False, work)
    h90 = base.load(bank, args.h90, True, work)
    info = paired(current, h90)
    signals = cache.load(args.cache, bank, current, h90) if args.cache else None
    decisions = resolve(current, h90, signals)
    protocol = {
        "source": src,
        "bank": info,
        "current": current.protocol,
        "h90": h90.protocol,
        "mock": {"concurrency": 1, "suggestion": None},
        "cache_sha256": args.cache[1] if args.cache else None,
        "mode": "reconstructed_vad"
        if signals is not None
        else "conditional_terminal_only",
        "tail_frames": live.TAIL,
        "frame_samples": live.FRAME,
        "resolution_sha256": base.fingerprint(
            {k: asdict(d) for k, d in decisions.items()}
        ),
    }
    cases, checked = exp.validate_bank(bank)
    require(
        list(cases) == list(decisions) and binder.same(info, checked),
        "changed_manifest",
    )
    rows = report.rows(current, h90, cases, info["manifest_sha256"], decisions)
    details = work / "cases.jsonl"
    base.write_rows(details, rows)
    for arm in (current, h90):
        for path, pin in arm.pins.items():
            base.check_pin(path, pin)
    if args.cache:
        base.check_pin(Path(args.cache[0]), args.cache[1])
    require(
        src == source()
        and exp.validate_bank(bank)[1] == info
        and binder.same(rows, list(recognize.indexed(details).values())),
        "changed_inputs",
    )
    return {
        "protocol": protocol,
        "protocol_sha256": base.fingerprint(protocol),
        "cases_sha256": exp.digest(details),
        "result": report.summarize(rows),
    }


def output_dir(args):
    output = exp.outside(args.output)
    # The native reference and rebind are directory bundles. Captures,
    # sidecars and receipts are standalone files, sometimes in a shared
    # parent. Never claim even a missing input path as the output folder.
    protected = [args.bank.resolve()]
    for values in (args.current, args.h90):
        native, capture, link, receipts = base.inputs(values)
        sidecar = Path(str(capture) + ".cache.json")
        protected.extend((native.parent, link.parent, capture, sidecar, receipts))
    if args.cache:
        protected.append(Path(args.cache[0]).resolve())
    require(
        not args.output.is_symlink()
        and all(
            not output.is_relative_to(p) and not p.is_relative_to(output)
            for p in protected
        ),
        "output_overlaps_inputs",
    )
    output.mkdir(mode=0o700)
    return output


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    for name in base.SOURCE_NAMES:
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
    parser.add_argument("--cache", nargs=2, metavar=("H90_ARCHIVE", "SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = output_dir(args)
        except (Invalid, OSError):
            print(
                "Se requiere una carpeta nueva fuera de Git y de las entradas.",
                file=sys.stderr,
            )
            return 2
        run = {
            "schema": SCHEMA,
            "scope": "conditional_synthetic_single_room",
            "production_authorized_by_report": False,
            "state": "error",
            "timings_measured": False,
            "asr_measured": False,
            "native_capture": False,
            "verifier_availability_known": False,
        }
        try:
            with tempfile.TemporaryDirectory(dir=output) as scratch:
                data = execute(args, Path(scratch))
                (Path(scratch) / "cases.jsonl").rename(output / "cases.jsonl")
            run.update(data, state="complete")
        except Invalid as exc:
            run["error"] = exc.args[0]
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            struct.error,
            wave.Error,
            EOFError,
        ) as exc:
            run["error"] = "invalid_or_missing_evidence"
            run["category"] = type(exc).__name__
        with (output / "run.json").open("x", encoding="utf8") as out:
            json.dump(run, out, sort_keys=True, indent=2, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
