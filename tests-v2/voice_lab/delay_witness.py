"""Audit two externally sealed synthetic delay runs without loading ONNX or audio."""

from __future__ import annotations

import json
import subprocess
import sys
from itertools import permutations
from pathlib import Path

import array_delay as delay
import array_delay_native as native
import array_validation as validation
import delay_witness_capture as capture
import delay_witness_score as score
import experiment as exp
from experiment import require
from rebind_reads import same

CAPTURE = "e75b4093b8f4abb0b534e26616f7dedfd2a4ae00"
SCHEMA = "nexa-synthetic-delay-witness-v1"


def archive(path: Path, pin: str) -> dict:
    receipt = path / "run.json"
    require(
        path.is_dir()
        and not path.is_symlink()
        and receipt.is_file()
        and not receipt.is_symlink()
        and delay.engine.SHA.fullmatch(pin)
        and exp.digest(receipt) == pin,
        "invalid_receipt",
    )
    with receipt.open(encoding="utf8") as f:
        data = json.load(f, object_pairs_hook=native.unique)
    require(type(data) is dict, "wrong_receipt")
    return data


def _original(meta: dict, commit: str) -> dict:
    """Bind the current recipe to its historical checkout, including every runner."""
    files = meta["source"]["runners"]
    require(
        not exp.version(["git", "diff", "--name-only", commit, "--", *sorted(files)]),
        "changed_runners",
    )
    tree = exp.version(["git", "rev-parse", commit + "^{tree}"])
    return meta | dict(source=meta["source"] | dict(git=commit, tree=tree))


def context(bank):
    baseline = _original(delay.context(bank, None), capture.BASE)
    witness = _original(capture.reference(bank, None), CAPTURE)
    require(same(baseline["plan"], witness["plan"]), "wrong_plan")
    src = exp.source()
    for name in ("delay_witness.py", "delay_witness_score.py"):
        path = exp.LAB / name
        src["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return baseline, witness, src


def compare(before, observed, collector, expected):
    count = 0
    for ref, row in zip(before, observed, strict=True):
        require(
            type(row["index"]) is int
            and row["index"] == count
            and same(ref, collector(row)),
            "changed_publication_or_signal",
        )
        count += 1
    require(count == expected, "incomplete_observations")


def _bind_stages(base, test, paired, original, transport):
    a = {k: validation._pins(base / k, transport) for k in validation.STAGES}
    b = validation._pins(test / "paired", transport)
    require(
        same(a, original["pins"])
        and same(b, paired["pins"])
        and a["paired"]["trace.jsonl"] == b["trace.jsonl"],
        "changed_plan_or_trace",
    )
    return a, b


def _count(collector):
    n = 0
    for clips, series in zip(collector.clips, collector.series, strict=True):
        require(set(clips) == set(series) == set(native.probe.ARMS), "different_arms")
        for name, events in clips.items():
            require(len(events) == len(series[name]), "missing_levels")
            n += len(events)
    return n


def evaluate(base, test, bank, original, paired, old, new):
    plan = old["plan"]
    transport = delay.grid.transport(plan)
    pins, extra = _bind_stages(base, test, paired, original, transport)
    # Recompute both stages and all outcomes, including the arm without a probe.
    result, _ = delay._stages(base, bank, plan, None, original)
    traces = result["trace_summary"]["observations"]
    require(
        same(
            original,
            old
            | dict(
                pins=pins,
                distinct_mixtures=len(traces),
                frames_per_pass=sum(t["frames"] for t in traces.values()),
                trials_per_arm=len(plan["trials"]),
                summary=delay.score.summarize(plan, result["results"]),
                reuse_sha256=None,
            ),
        ),
        "changed_original",
    )
    collector = validation.Collector()
    compare(
        native.records(base / "paired" / "observed.jsonl"),
        native.records(test / "paired" / "observed.jsonl"),
        collector,
        len(plan["trials"]),
    )
    n = _count(collector)
    require(
        n > 0
        and same(
            paired, new | dict(pins=extra, publications=n, trials=len(collector.clips))
        ),
        "changed_witness",
    )
    arms = {
        name: score.grade(plan, result["results"], collector, name)
        for name in native.probe.ARMS
    }
    _bind_stages(base, test, paired, original, transport)
    return dict(
        arms=arms,
        trials_per_arm=len(collector.clips),
        publications=n,
        distinct_source_recordings=len(plan["samples"]),
        paired_trace_sha256=extra["trace.jsonl"],
    )


def run(args):
    bank, base, test, output = (
        exp.outside(p) for p in (args.bank, args.baseline, args.witness, args.output)
    )
    require(
        all(
            not p.is_symlink()
            for p in (args.bank, args.baseline, args.witness, args.output)
        )
        and bank.name == "holdout"
        and all(not a.is_relative_to(b) for a, b in permutations((bank, base, test), 2))
        and all(not output.is_relative_to(p) for p in (bank, base, test))
        and not output.exists()
        and output.parent.is_dir(),
        "wrong_destination",
    )
    original, paired = archive(base, args.original_pin), archive(test, args.witness_pin)
    old, new, src = context(bank)
    results = evaluate(base, test, bank, original, paired, old, new)
    require(
        same((old, new, src), context(bank))
        and exp.digest(base / "run.json") == args.original_pin
        and exp.digest(test / "run.json") == args.witness_pin,
        "inputs_changed",
    )
    audit = dict(
        schema=SCHEMA,
        source=src,
        preregistration=capture.PREREGISTRATION,
        baseline_sha256=args.original_pin,
        witness_sha256=args.witness_pin,
        synthetic_only=True,
        blind=False,
        asr_measured=False,
        service_latency_measured=False,
        actions_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
        **results,
    )
    output.mkdir(mode=0o700)
    target = output / "run.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(audit, f, allow_nan=False, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    return dict(
        status="verified",
        report_sha256=exp.digest(target),
        trials_per_arm=results["trials_per_arm"],
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "baseline", "witness", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--original-pin", required=True)
    p.add_argument("--witness-pin", required=True)
    try:
        print(json.dumps(run(p.parse_args(argv)), sort_keys=True))
        return 0
    except exp.Invalid as error:
        # Never echo user input or an arbitrary exception detail.
        known = {
            "changed_plan_or_trace",
            "changed_publication_or_signal",
            "changed_original",
            "changed_witness",
            "changed_runners",
            "invalid_receipt",
            "inputs_changed",
            "missing_levels",
        }
        reason = error.args[0] if error.args and type(error.args[0]) is str else ""
        print(reason if reason in known else "invalid_evidence", file=sys.stderr)
        return 1
    except (
        ValueError,
        LookupError,
        EOFError,
        RuntimeError,
        AttributeError,
        TypeError,
        OverflowError,
        OSError,
        subprocess.SubprocessError,
    ):
        print(
            "No se pudo verificar el contraste sintético de retardos.", file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
