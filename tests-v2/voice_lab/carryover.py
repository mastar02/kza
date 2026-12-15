"""Evaluar rearmado por silencio con secuencias de trazas sintéticas de Nexa."""

import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import bridge_proof_inputs as proof
import carryover_inputs as inputs
import carryover_report as audit
import causal_cover_stream as live
import experiment as exp
import name_cover as base
import rebind_reads as binder
from ablate_transcript import fingerprint
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-carryover-v1"


def execute(args, detail):
    src = inputs.source()
    banks, evidence, pins = {}, {}, {}
    for split in audit.ORDERS:
        banks[split], evidence[split], files = inputs.load(
            split, getattr(args, split), src
        )
        pins.update(files)
    models = [dict(d["stored"], manifest=None) for d in evidence.values()]
    require(binder.same(*models), "different_models")
    protocol = dict(
        source=src,
        inputs=evidence,
        seed=audit.SEED,
        orders=audit.ORDERS,
        targets=audit.GAPS,
        frame_ms=80,
        silence_frames=live.TAIL,
        history_frames=live.HISTORY,
        primary=binder.THRESHOLD,
        bank=base.BANK_MIN,
        probe=binder.PROBE_MIN,
        vad=live.VAD,
        rms=live.MIN_RMS,
    )
    profiles = []
    with detail.open("x", encoding="utf8") as handle:
        for first in audit.ORDERS:
            order = audit.schedule(banks, first)
            for target in audit.GAPS:
                try:
                    rows = list(audit.replay(order, first, target))
                    profiles.append(audit.summarize(rows))
                except Invalid:
                    raise
                except (
                    KeyError,
                    IndexError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    ArithmeticError,
                    RuntimeError,
                ) as err:
                    # Do not confuse a failure in the experiment itself
                    # with missing evidence, or include partial results.
                    raise Invalid("replay_internal_error") from err
                for row in rows:
                    handle.write(
                        json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
                    )
    for split in banks:
        info = proof.bank(Path(getattr(args, split)[0]))[1]
        require(info == evidence[split]["bank"], "changed_bank")
    proof.check_pins(pins)
    require(src == inputs.source(), "changed_source")
    return dict(
        state="complete",
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(detail),
        isolated={
            key: dict(
                unique=len(values),
                extras=sum(bool(e.window and e.window.extra) for e in values),
            )
            for key, values in banks.items()
        },
        counterexample=any(p["counterexample"] for p in profiles),
        profiles=profiles,
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    for split in audit.ORDERS:
        parser.add_argument(
            "--" + split,
            nargs=7,
            required=True,
            metavar=("BANK", "PROOF_RUN", "PROOF_SHA256", "CUR", "H90", "SUB", "CACHE"),
        )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = exp.outside(args.output)
            paths = [p for k in audit.ORDERS for p in inputs.paths(getattr(args, k))]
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
        except (Invalid, OSError, ValueError):
            print(
                "Se requieren insumos separados y un destino nuevo fuera de Git.",
                file=sys.stderr,
            )
            return 2
        run = dict(
            schema=SCHEMA,
            state="error",
            scope="synthetic_trace_only",
            production_authorized_by_report=False,
            continuous_inference=False,
            publications_measured=False,
            service_latency_measured=False,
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
