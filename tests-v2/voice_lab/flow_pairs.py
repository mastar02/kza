"""Generar pares sintéticos y auditar su captura continua en el lector de Nexa."""

import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import experiment as exp
import flow_pairs_bank as bank
from bridge_proof_inputs import METHODS
from experiment import Invalid, require


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("generate", "analyze"):
        sub = modes.add_parser(mode, allow_abbrev=False)
        sub.add_argument("output", type=Path)
        for split in ("tune", "guard"):
            sub.add_argument("--" + split, type=Path, required=True)
        if mode == "analyze":
            sub.add_argument(
                "--bank", nargs=2, metavar=("BANK", "RUN_SHA256"), required=True
            )
            sub.add_argument(
                "--cache", nargs=2, metavar=("CACHE", "SHA256"), required=True
            )
            for name in METHODS:
                sub.add_argument(
                    "--" + name,
                    nargs=3,
                    metavar=("CAPTURE", "SHA256", "SIDECAR_SHA256"),
                    required=True,
                )
    return parser.parse_args(argv)


def prepare(args):
    output = exp.outside(args.output)
    paths = [args.tune, args.guard]
    if args.mode == "analyze":
        paths.extend((Path(args.bank[0]), Path(args.cache[0])))
        for name in METHODS:
            path = getattr(args, name)[0]
            paths.extend((Path(path), Path(path + ".cache.json")))
    require(
        not args.output.is_symlink()
        and len(set(p.resolve() for p in paths)) == len(paths)
        and all(
            not p.is_symlink()
            and not output.is_relative_to(p.resolve())
            and not p.resolve().is_relative_to(output)
            for p in paths
        ),
        "overlap",
    )
    output.mkdir(mode=0o700)
    return output


def main(argv=None):
    args = arguments(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = prepare(args)
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema=f"nexa-synthetic-flow-{args.mode}-v1",
            scope="synthetic_pairs_only",
            state="error",
            production_authorized_by_report=False,
            actions_measured=False,
            service_latency_measured=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as temp:
                work = Path(temp)
                before = bank.source()
                if args.mode == "generate":
                    result = bank.build(args.tune, args.guard, work)
                else:
                    from flow_pairs_analysis import analyze

                    result = analyze(args, work)
                require(bank.source() == before, "changed_source")
                for path in work.iterdir():
                    path.rename(output / path.name)
                run.update(state="complete", source=before, **result)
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
            json.dump(run, handle, indent=2, sort_keys=True, allow_nan=False)
        print(run["state"], run.get("error", ""))
        if run["state"] == "complete" and args.mode == "generate":
            print("manifest_sha256", run["protocol"]["manifest_sha256"])
            print("run_sha256", exp.digest(output / "run.json"))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
