"""Comparar verificadores de H90 con Qwen ya medido. Solo simulación sintética."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import ablate_transcript as mock
import experiment as exp
import measure
import rebind_reads as binder
import third_vote_inputs as inputs
import third_vote_report as report
from experiment import Invalid, require

SCHEMA = "nexa-synthetic-third-vote-v1"


def synthetic(work, bound, qwen, votes, run):
    """Preserve the complete rows. Only shadow can differ, never Whisper's evidence."""
    variants, digests = {"control": bound}, {"control": run["rebind"]["reads_sha256"]}
    for arm in inputs.ARMS[1:]:
        path = work / (arm + ".synthetic.jsonl")
        rows = {
            k: (r | {"shadow": qwen[k]["reads"][0]["text"]} if votes[k][arm] else r)
            for k, r in bound.items()
        }
        mock.write_rows(path, rows.values())
        actual = measure.rows_by_clip(path)
        require(
            binder.same(list(actual.values()), list(rows.values())),
            "bad_synthetic_output",
        )
        variants[arm] = actual
        digests[arm] = exp.digest(path)
    run["synthetic_only"] = {
        "control": "original_rebound_reads",
        "inputs_sha256": digests,
        "changes": {
            arm: sum(r[arm] for r in votes.values()) for arm in inputs.ARMS[1:]
        },
        "shadow_ms": "parakeet_not_qwen",
        "timing": "no_injected_asr_delay",
    }
    return variants, digests


def execute(args, work):
    a, pins = inputs.locate(args)
    check = inputs.weights(a)
    run = {"source": inputs.source()}
    cases, reads, third = inputs.frozen(a, pins, run)
    bound = None
    if a.rebind:
        events, bound = inputs.rebound(a, pins, work, run)
        require(list(bound) == list(reads), "rebound_order")
    votes = report.observations(cases, reads, third, bound)
    mock.write_rows(work / "votes.jsonl", votes.values())
    run["strict_available"] = bound is not None
    run["lexical"] = report.lexical(cases, votes)
    if bound is not None:
        variants, digests = synthetic(work, bound, third, votes, run)
        if a.receipts:
            run["receipt_sha256"] = {arm: pins[p] for arm, p in a.receipts.items()}
            run["simulation"] = report.outcomes(
                cases, events, variants, digests, a.receipts, run, votes
            )
    inputs.checked(pins)
    require(check() and inputs.source() == run["source"], "changed_environment")
    require(exp.validate_bank(a.bank) == (cases, run["bank"]), "changed_bank")
    require(
        exp.frozen_reference(a.native.with_name("report.json"), cases, run["bank"])
        == {k: v for k, v in run["native"].items() if k != "state"},
        "changed_native",
    )
    run["artifacts"] = {path.name: exp.digest(path) for path in work.glob("*.jsonl")}
    return run


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument(
        "--model", required=True, nargs=2, metavar=("SHA256SUMS", "SHA256")
    )
    parser.add_argument(
        "--native", required=True, nargs=2, metavar=("RUN_JSON", "SHA256")
    )
    parser.add_argument(
        "--third",
        required=True,
        nargs=4,
        metavar=("JSONL", "SHA256", "META_JSON", "SHA256"),
    )
    parser.add_argument(
        "--rebind", nargs=3, metavar=("REBIND_JSON", "SHA256", "NEW_CAPTURE")
    )
    parser.add_argument(
        "--receipts",
        nargs=6,
        metavar=("CONTROL", "SHA256", "OPTIMISTIC", "SHA256", "STRICT", "SHA256"),
    )
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        try:
            output = inputs.external(args.output)
            protected = [args.bank, args.assets, Path(args.native[0]).parent]
            if args.rebind:
                protected.append(Path(args.rebind[0]).parent)
            require(
                not any(output.is_relative_to(p.resolve()) for p in protected),
                "nested_output",
            )
            output.mkdir(mode=0o700)
        except (Invalid, OSError):
            parser.error("invalid_output")
        run = dict(
            schema=SCHEMA,
            scope="synthetic_diagnostic_only",
            state="error",
            started_utc=datetime.now(UTC).isoformat(),
            production_authorized_by_report=False,
            executed_actions=False,
            measured_asr=False,
        )
        try:
            with tempfile.TemporaryDirectory(dir=output) as scratch:
                work = Path(scratch)
                data = execute(args, work)
                # Do not publish simulator inputs if the report itself is invalid.
                json.dumps(data, allow_nan=False)
                for name in data["artifacts"]:
                    (work / name).rename(output / name)
            run.update(data, state="complete")
        except Exception as error:
            run["error"] = (
                str(error)
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
        run["ended_utc"] = datetime.now(UTC).isoformat()
        report_json = json.dumps(run, sort_keys=True, indent=2, allow_nan=False)
        with (output / "run.json").open("x", encoding="utf8") as dest:
            dest.write(report_json)
        print(run["state"], run.get("error", run.get("clips")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    sys.exit(main())
