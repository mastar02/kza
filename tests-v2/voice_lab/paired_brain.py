"""Simular Brain sobre pares sintéticos con Turbo congelado y sin pistas."""

import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import experiment as exp
import flow_pairs_bank as bank
import island_reads
import island_reads_inputs as frozen
import measure
import paired_brain_io as proof
import paired_brain_score as score
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS, check_pins
from experiment import Invalid, require
from paired_brain_io import CONCURRENCY
from speech_islands_report import ALL

SCHEMA = "nexa-synthetic-paired-brain-v1"
PREREGISTRATION = "8c11f4ace38a453f12a87244ff48f257f8c17f63"
PROFILES = {"silent": None, "turn_off": "turn_off", "turn_on": "turn_on"}


def source():
    state = island_reads.source()
    for name in (
        "paired_brain.py",
        "paired_brain_io.py",
        "paired_brain_score.py",
        "PAIRED_BRAIN.md",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def simulate(run, work, method, profile, events, decisions):
    path = work / (method + ".decisions.jsonl")
    digest = run["artifacts"][path.name]
    out = work / (method + "." + profile + ".receipts.jsonl")
    require(exp.digest(path) == digest, "changed_decisions")
    variables = dict(DECISIONS=path, RECEIPTS=out, CONCURRENCY=CONCURRENCY)
    suggestion = PROFILES[profile]
    if suggestion is not None:
        variables["SUGGESTION"] = suggestion
    exp.rust(run, "synthetic_voice_decisions", out, variables)
    require(exp.digest(path) == digest, "changed_decisions")
    receipts = proof.receipts(out, decisions, digest, suggestion)
    require(exp.digest(out) == run["artifacts"][out.name], "changed_receipts")
    tail, _ = measure.command_tail(events, decisions, receipts)
    run["steps"][-1].update(
        profile=profile,
        method=method,
        clips=len(receipts),
        max_in_flight=max(
            (r["max_in_flight"] for r in receipts.values()), default=None
        ),
        llm_calls=sum(r["llm_calls"] for r in receipts.values()),
        command_tail=tail,
    )
    print(method, profile, len(receipts), flush=True)
    return receipts


def case(record, profile, methods, results):
    key = record["id"]
    views = {}
    for method in METHODS:
        event = methods[method][0][key]
        receipts = [results[method][key, i] for i in range(len(event["clips"]))]
        views[method] = score.evaluate(event, record["zones"], receipts)
    return dict(
        id=key,
        sha256=record["sha256"],
        pair=record["pair"],
        kind=record["kind"],
        gap_frames=record["gap_frames"],
        profile=profile,
        methods=views,
    )


def execute(args, work):
    before = source()
    zones, methods, protocol, pins = proof.load(args, work)
    protocol.update(
        preregistration=PREREGISTRATION,
        mock_profiles=PROFILES,
        native_only=list(METHODS),
        concurrency=CONCURRENCY,
        isolated_house_per_clip=True,
        available_reads=1,
    )
    run = dict(steps=[], artifacts={})
    profiles = {}
    records = []
    for method, (_, decisions) in methods.items():
        path = work / (method + ".decisions.jsonl")
        write_rows(path, decisions.values())
        run["artifacts"][path.name] = exp.digest(path)
    for profile in PROFILES:
        results = {
            name: simulate(run, work, name, profile, *methods[name]) for name in METHODS
        }
        rows = [case(item, profile, methods, results) for item in zones.values()]
        profiles[profile] = dict(
            overall=score.report(rows),
            by_gap={
                str(g): score.report([r for r in rows if r["gap_frames"] == g])
                for g in bank.GAPS
            },
        )
        records.extend(rows)
    write_rows(work / "cases.jsonl", records)
    run["artifacts"]["cases.jsonl"] = exp.digest(work / "cases.jsonl")
    check_pins(pins)
    require(before == source(), "changed_source")
    require(
        {p.name for p in work.iterdir()} == set(run["artifacts"])
        and all(
            not (work / k).is_symlink() and exp.digest(work / k) == v
            for k, v in run["artifacts"].items()
        ),
        "changed_artifacts",
    )
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        profiles=profiles,
        steps=run["steps"],
        artifacts=run["artifacts"],
    )


def arguments(argv):
    # Same evidence as island_reads, without its optional hints branch.
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for split in ("tune", "guard"):
        parser.add_argument("--" + split, required=True, type=Path)
    for key in ("bank", "cache", "islands"):
        parser.add_argument(
            "--" + key, nargs=2, metavar=(key.upper(), "SHA256"), required=True
        )
    for name in METHODS:
        parser.add_argument(
            "--" + name,
            nargs=3,
            metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
            required=True,
        )
    for name in ALL:
        parser.add_argument(
            "--reads-" + name,
            nargs=3,
            metavar=("READS", "SHA256", "META_SHA256"),
            required=True,
        )
    parser.set_defaults(mode="analyze", hints=False)
    return parser.parse_args(argv)


def publish(work, output, reservation, report):
    # Complete serialization and close the file before anything becomes visible.
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    with (work / "run.json").open("x", encoding="utf8") as handle:
        handle.write(data)
    if not os.path.samestat(reservation, output.lstat()):
        raise OSError("lost output reservation")
    # prepare() reserved an empty directory. POSIX rename replaces that directory
    # atomically on this filesystem, without exposing individual JSONL files.
    work.rename(output)


def produce(args, output, staging):
    reservation = output.lstat()
    base = dict(
        schema=SCHEMA,
        scope="synthetic_pairs_only",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        continuous_session_measured=False,
        service_latency_measured=False,
        asr_measured=False,
    )
    work = staging / "results"
    work.mkdir(mode=0o700)
    phase = "evaluation"
    try:
        result = execute(args, work)
        phase = "publication"
        report = dict(**base, **result, state="complete")
        publish(work, output, reservation, report)
        return report
    except Invalid:
        reason, kind = "invalid_experiment", "Invalid"
    except (TypeError, KeyError, IndexError, AttributeError, RuntimeError) as error:
        reason, kind = "processing_error", type(error).__name__
    except (ValueError, OverflowError, EOFError, wave.Error, struct.error) as error:
        reason, kind = "invalid_data", type(error).__name__
    except (OSError, subprocess.SubprocessError) as error:
        reason, kind = "execution_error", type(error).__name__
    except Exception:
        # CLI boundary: report a failed run without emitting an untrusted
        # exception name, message or traceback. Never catch interrupts.
        reason, kind = "processing_error", "Unexpected"
    # Discard all partial evidence. Exception messages and their arguments
    # may contain paths, untrusted values or transcripts, even on Invalid.
    report = dict(
        **base, state="error", error=reason, error_kind=kind, error_stage=phase
    )
    failure = staging / "failure"
    failure.mkdir(mode=0o700)
    publish(failure, output, reservation, report)
    return report


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = frozen.prepare(args)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        try:
            with tempfile.TemporaryDirectory(
                dir=output.parent, prefix=".paired-"
            ) as temp:
                run = produce(args, output, Path(temp))
        except (OSError, TypeError, ValueError):
            # A storage failure may also prevent a minimal report. Never fall
            # back to writing into the reserved directory one file at a time.
            print("No se pudo publicar el informe.", file=sys.stderr)
            return 2
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    raise SystemExit(main())
