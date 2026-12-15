"""Contrastar el rearmado con ocupación publicada y con temporizador en trazas sintéticas."""

import hashlib
import json
import os
import re
import sys
import tempfile
import wave
from pathlib import Path

import bridge_proof_inputs as proof
import carryover
import carryover_inputs as inputs
import carryover_report as audit
import experiment as exp
import latch_report as report
import latch_stream as latch
import rebind_reads as binder
from ablate_transcript import fingerprint
from experiment import Invalid, require


def source():
    src = inputs.source()
    for name in ("latch.py", "latch_report.py", "latch_stream.py", "LATCH.md"):
        src["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return src


def encoded(row):
    return (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()


def check_reference(values, proof_inputs, profiles, digest):
    path, pin = Path(values[0]), values[1]
    pins = {path: pin, path.with_name("cases.jsonl"): digest}
    proof.check_pins(pins)
    run = exp.read_json(path)
    protocol = run["protocol"]
    expected_source = inputs.source()
    expected_source["git"] = protocol["source"]["git"]
    expected = dict(
        source=expected_source,
        inputs=proof_inputs,
        seed=audit.SEED,
        orders=audit.ORDERS,
        targets=audit.GAPS,
        frame_ms=latch.FRAME_MS,
        silence_frames=carryover.live.TAIL,
        history_frames=carryover.live.HISTORY,
        primary=binder.THRESHOLD,
        bank=carryover.base.BANK_MIN,
        probe=binder.PROBE_MIN,
        vad=carryover.live.VAD,
        rms=carryover.live.MIN_RMS,
    )
    require(
        path.name == "run.json"
        and run["schema"] == carryover.SCHEMA
        and run["state"] == "complete"
        and run["scope"] == "synthetic_trace_only"
        and run["production_authorized_by_report"] is False
        and run["cases_sha256"] == digest
        and run["protocol_sha256"] == fingerprint(protocol)
        and re.fullmatch("[a-f0-9]{40}", expected_source["git"])
        and binder.same(protocol, expected)
        and run["counterexample"]
        is any(p["baseline"]["counterexample"] for p in profiles)
        and binder.same(run["profiles"], [p["baseline"] for p in profiles]),
        "different_reference",
    )
    return pins


def execute(args, output):
    src = source()
    banks, evidence, pins = {}, {}, {}
    for key in audit.ORDERS:
        banks[key], evidence[key], files = inputs.load(key, getattr(args, key), src)
        pins.update(files)
    models = [dict(d["stored"], manifest=None) for d in evidence.values()]
    require(binder.same(*models), "different_models")
    profiles = []
    original = hashlib.sha256()
    with output.open("xb") as handle:
        for first in audit.ORDERS:
            entries = audit.schedule(banks, first)
            for gap in audit.GAPS:
                reference = list(audit.replay(entries, first, gap))
                for row in reference:
                    original.update(encoded(row))
                profile, rows = report.contrast(entries, first, gap, reference)
                profiles.append(profile)
                for row in rows:
                    handle.write(encoded(row))
    if args.reference:
        pins.update(
            check_reference(args.reference, evidence, profiles, original.hexdigest())
        )
    for key in banks:
        info = proof.bank(Path(getattr(args, key)[0]))[1]
        require(info == evidence[key]["bank"], "changed_bank")
    proof.check_pins(pins)
    require(src == source(), "changed_source")
    protocol = dict(
        source=src,
        inputs=evidence,
        seed=audit.SEED,
        baseline_cases_sha256=original.hexdigest(),
        baseline_run_sha256=args.reference[1] if args.reference else None,
        orders=audit.ORDERS,
        targets=audit.GAPS,
        frame_ms=latch.FRAME_MS,
        verification_ms=latch.VERIFY_MS,
        fixed_hold_frames=latch.MAX_HOLD,
    )
    return dict(
        state="complete",
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(output),
        profiles=profiles,
        counterexamples=[
            dict(
                policy=first["policy"],
                verification_ms=first["verification_ms"],
                profiles_with_counterexamples=sum(
                    p["trials"][i]["counterexample"] for p in profiles
                ),
                partial_profiles=sum(bool(p["trials"][i]["partial"]) for p in profiles),
            )
            for i, first in enumerate(profiles[0]["trials"])
        ],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for key in audit.ORDERS:
        parser.add_argument(
            "--" + key,
            nargs=7,
            required=True,
            metavar=("BANK", "PROOF_RUN", "PROOF_SHA256", "CUR", "H90", "SUB", "CACHE"),
        )
    parser.add_argument("--reference", nargs=2, metavar=("RUN", "SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = exp.outside(args.output)
            paths = [p for k in audit.ORDERS for p in inputs.paths(getattr(args, k))]
            if args.reference:
                ref = Path(args.reference[0])
                paths.extend((ref, ref.with_name("cases.jsonl")))
            require(
                not args.output.is_symlink()
                and len({p.resolve() for p in paths}) == len(paths)
                and all(
                    not p.is_symlink()
                    and not output.is_relative_to(p.resolve())
                    and not p.resolve().is_relative_to(output)
                    for p in paths
                ),
                "overlap",
            )
            output.mkdir(mode=0o700)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema="nexa-synthetic-latch-v1",
            scope="synthetic_trace_only",
            state="error",
            production_authorized_by_report=False,
            continuous_inference=False,
            verification_measured=False,
            publications_measured=False,
            actions_measured=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                detail = Path(temp) / "cases.jsonl"
                data = execute(args, detail)
                detail.rename(output / detail.name)
            run.update(data)
        except Invalid as err:
            run["error"] = err.args[0]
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
        ):
            run["error"] = "invalid_or_missing_evidence"
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, indent=2, allow_nan=False, sort_keys=True)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
