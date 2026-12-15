"""Comparar cinco lecturas Turbo congeladas sobre pares sintéticos, sin decodificar."""

import json
import os
import struct
import sys
import tempfile
import wave
from pathlib import Path

import experiment as exp
import flow_pairs_bank as bank
import island_reads_inputs as inputs
import island_reads_score as score
import speech_islands as islands
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import METHODS
from experiment import Invalid, require
from speech_islands_report import ALL

SCHEMA = "nexa-synthetic-island-reads-v1"
PREREGISTRATION = "b46530df85b6570887974e42cc6b6819c88726b3"


def source():
    state = islands.source()
    for name in (
        "island_reads.py",
        "island_reads_inputs.py",
        "island_reads_score.py",
        "ISLAND_READS.md",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def execute(args, work):
    before = source()
    cases, sources, streams, protocol = inputs.load(args, work)
    if args.hints:
        protocol.update(borrowed_scoring_protocol=PREREGISTRATION)
    else:
        protocol.update(preregistration=PREREGISTRATION)
    rows = [score.row(c, sources, streams) for c in cases.values()]
    result = dict(
        overall=score.summary(rows),
        by_gap={
            str(g): score.summary([r for r in rows if r["gap_frames"] == g])
            for g in bank.GAPS
        },
    )
    write_rows(work / "cases.jsonl", rows)
    require(before == source(), "changed_source")
    return dict(
        source=before,
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(work / "cases.jsonl"),
        result=result,
    )


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--hints",
        action="store_true",
        help="Análisis secundario. Exige las cinco lecturas con --hints del lector original.",
    )
    for split in ("tune", "guard"):
        parser.add_argument("--" + split, type=Path, required=True)
    for item in ("bank", "cache", "islands"):
        parser.add_argument(
            "--" + item, required=True, nargs=2, metavar=(item.upper(), "SHA256")
        )
    for item in METHODS:
        parser.add_argument(
            "--" + item,
            required=True,
            nargs=3,
            metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
        )
    for item in ALL:
        parser.add_argument(
            "--reads-" + item,
            required=True,
            nargs=3,
            metavar=("READS", "SHA256", "META_SHA256"),
        )
    parser.set_defaults(mode="analyze")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = inputs.prepare(args)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema=SCHEMA,
            scope="synthetic_pairs_only",
            state="error",
            production_authorized_by_report=False,
            actions_measured=False,
            native_candidate_publication=False,
            service_latency_measured=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                work = Path(temp)
                result = execute(args, work)
                (work / "cases.jsonl").rename(output / "cases.jsonl")
            run.update(result, state="complete")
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
            struct.error,
        ):
            run["error"] = "invalid_or_missing_evidence"
        with (output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
