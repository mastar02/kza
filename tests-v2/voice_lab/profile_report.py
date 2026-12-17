"""Authenticate both schedules of AC7 before comparing the synthetic house."""

import os
from pathlib import Path
import sys

import experiment as exp
import profile_effects as effects
import profile_execute as job
import profile_repeat as repeat
import profile_stage as stage
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

REPORT = "ac7-comparison.json"


def load(root, suite, inputs, source, pin):
    require(
        suite in stage.SUITES and type(pin) is str and stage.tape.PIN.fullmatch(pin),
        "ac7_schedule_pin",
    )
    folder = root / f"ac7-house-{suite}"
    stage.private(folder, folder=True)
    raw = stage.locked(folder / "index.json", pin)
    index = stage.record(raw, "ac7_dispatch")
    runs = index.pop("schedule", None)
    require(
        type(runs) is list
        and len(runs) == 144
        and encode(index)
        == encode(
            dict(
                schema="nexa-ac7-receipts-v1",
                suite=suite,
                synthetic_only=True,
                production_authorized_by_report=False,
                independent_validation=False,
                concurrency=4,
                brain=stage.BRAIN,
                source=source,
                columns_sha256=sha(inputs["index.json"]),
            )
        ),
        "ac7_dispatch",
    )
    receipts = {which: {p: {} for p in stage.PROFILES} for which in stage.PASSES}
    files = {"index.json"}
    costs = dict.fromkeys(stage.PASSES, 0)
    rows = iter(runs)
    for which in stage.PASSES:
        for p, i, m, a in job.order(which):
            r = next(rows, None)
            label, name = job.path_for(suite, which, p, i, m, a)
            require(
                type(r) is dict
                and set(r) == {"input_sha256", "output", "output_sha256", "elapsed_ns"}
                and r["input_sha256"] == sha(inputs[label])
                and type(r["output_sha256"]) is str
                and stage.tape.PIN.fullmatch(r["output_sha256"])
                and r["output"] == name
                and name not in files
                and type(r["elapsed_ns"]) is int
                and 0 < r["elapsed_ns"] <= job.TIMEOUT * 10**9,
                "ac7_run",
            )
            files.add(name)
            raw = stage.locked(folder / name, r["output_sha256"])
            require(
                raw.endswith(b"\n") and raw.count(b"\n") == stage.NAMES[label],
                "ac7_publications",
            )
            job.validate_output(inputs[label], raw, i, m)
            receipts[which][p][f"{i}-{a}-{m}.jsonl"] = raw
            costs[which] += r["elapsed_ns"]
    require(not list(rows), "ac7_dispatch")
    require({p.name for p in folder.iterdir()} == files, "ac7_schedule_files")
    stage.locked(folder / "index.json", pin)
    return receipts, costs


def compare(root, suite, inputs, source, pin):
    runs, time = load(root, suite, inputs, source, pin)
    cases, events, neutral = stage.binding.historical(root, suite)
    profiles = {
        p: {a: inputs[f"{suite}-{p}-{a}.jsonl"] for a in stage.ARMS}
        for p in stage.PROFILES
    }
    require(profiles["neutral"] == neutral, "ac7_neutral")
    scores = [
        effects.summarize(suite, cases, events, profiles, runs[which])
        for which in stage.PASSES
    ]
    require(encode(scores[0]) == encode(scores[1]), "ac7_disagreement")
    timing = repeat.compare(runs["forward"], runs["reverse"])
    require(
        type(timing) is dict
        and timing.get("suite") == suite
        and type(timing.get("conditions")) is int
        and timing["conditions"] == 72,
        "ac7_repeat_suite",
    )
    require(
        load(root, suite, inputs, source, pin) == (runs, time), "ac7_result_changed"
    )
    return dict(duration_ns=time, performance=timing, effects=scores[0])


def report(root, columns, pins, verify=None):
    require(type(pins) is dict and set(pins) == set(stage.SUITES), "ac7_banks")
    stage.private(root, folder=True)
    target = root / REPORT
    if verify is None:
        require(not os.path.lexists(target), "ac7_existing")
    else:
        require(
            type(verify) is str and stage.tape.PIN.fullmatch(verify), "ac7_output_pin"
        )
        stage.locked(target, verify)
    inputs = stage.inspect(root, columns)
    source = stage.tape.source()
    banks = {
        suite: compare(root, suite, inputs, source, pins[suite])
        for suite in stage.SUITES
    }
    require(
        inputs == stage.inspect(root, columns) and source == stage.tape.source(),
        "ac7_changed",
    )
    raw = encode(
        dict(
            schema="nexa-ac7-house-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            source=source,
            protocol=stage.turbo.PLAN,
            turbo_sha256=stage.READ_PIN,
            ac5_sha256=stage.ac6.AC5_PIN,
            columns_sha256=columns,
            receipts_sha256=pins,
            brain=stage.BRAIN,
            banks=banks,
        )
    )
    require(0 < len(raw) <= stage.LIMIT, "ac7_too_large")
    if verify is None:
        publish(target, raw)
    require(raw == stage.locked(target, verify), "ac7_recompute")
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("columns")
    for suite in stage.SUITES:
        parser.add_argument(suite)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        pins = {k: getattr(args, k) for k in stage.SUITES}
        print(report(args.root, args.columns, pins, args.verify))
        return 0
    except Exception as exc:
        reasons = {
            "ac7_schedule_pin",
            "ac7_dispatch",
            "ac7_run",
            "ac7_receipt",
            "ac7_private",
            "ac7_outside",
            "ac7_index",
            "ac7_publications",
            "ac7_schedule_files",
            "ac7_neutral",
            "ac7_disagreement",
            "ac7_repeat_suite",
            "ac7_result_changed",
            "ac7_banks",
            "ac7_existing",
            "ac7_output_pin",
            "ac7_changed",
            "ac7_too_large",
            "ac7_recompute",
            "ac7_effects",
            "ac7_repeat",
            "ac7_seal",
        }
        print(
            str(exc)
            if type(exc) is exp.Invalid and str(exc) in reasons
            else "ac7_invalid",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
