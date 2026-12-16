"""Compare Turbo timestamp decoding on synthetic inputs, or audit pinned reports on CPU."""

import json
import os
import resource
import signal
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import decoder_time_inputs as inputs
import decoder_time_rows as rows
import decoder_time_score as score
import experiment as exp
import phase_repeat as phase
import phase_repeat_inputs as inventory
from experiment import require
from nbest import fingerprint
from word_gap_signal import timed

HEADER = dict(
    schema=rows.SCHEMA,
    scope="synthetic_recognition_only",
    actions_measured=False,
    production_authorized_by_report=False,
)


def validate_cost(cost: dict) -> None:
    keys = {"load_ms", "warmup_ms", "elapsed_ms", "cpu_ms", "peak_rss_mib"}
    require(
        cost.keys() == keys
        and all(rows.duration(cost[k]) for k in keys)
        and cost["elapsed_ms"] + 0.002 >= cost["load_ms"] + cost["warmup_ms"]
        and cost["peak_rss_mib"] > 0,
        "bad_cost",
    )


def execute(root: Path, block: str, work: Path, progress: dict, saved=None) -> dict:
    """The CPU path never imports the model, warms it up, or probes the GPU."""
    start, cpu = time.perf_counter(), time.process_time()
    refs, opts, protocol, stamps = inputs.catalog(root, block, progress)
    pin = fingerprint(protocol)
    if saved is None:
        progress["stage"] = "load"
        decoders, load_ms, _ = timed(inputs.load, opts)
        progress["stage"] = "warmup"
        _, warmup_ms, _ = timed(rows.warmup, decoders)
    else:
        progress["stage"] = "protocol"
        require(
            pin == saved["protocol_sha256"] == fingerprint(saved["protocol"]),
            "protocol_mismatch",
        )
    splits = {}
    for split, ref in refs.items():
        progress["stage"] = "series_" + split
        path = work / (split + ".jsonl")
        digest = (
            rows.write(path, ref, pin, decoders)
            if saved is None
            else saved["splits"][split]["rows_sha256"]
        )
        progress["stage"] = "verify_" + split
        splits[split] = rows.replay(path, digest, ref, pin)
    _, _, final, final_stamps = inputs.catalog(root, block, progress)
    progress["stage"] = "verification"
    files = {s + ".jsonl" for s in refs}
    if saved is not None:
        files.add("run.json")
    require(
        stamps == final_stamps
        and pin == fingerprint(final) == fingerprint(protocol)
        and {p.name for p in work.iterdir()} == files
        and all(
            not (work / (s + ".jsonl")).is_symlink()
            and exp.digest(work / (s + ".jsonl")) == report["rows_sha256"]
            for s, report in splits.items()
        ),
        "changed_during_run",
    )
    cost = (
        dict(
            load_ms=load_ms,
            warmup_ms=warmup_ms,
            elapsed_ms=round(1000 * (time.perf_counter() - start), 3),
            cpu_ms=round(1000 * (time.process_time() - cpu), 3),
            peak_rss_mib=round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / (1024**2 if sys.platform == "darwin" else 1024),
                2,
            ),
        )
        if saved is None
        else saved["cost"]
    )
    validate_cost(cost)
    return dict(
        protocol=protocol,
        protocol_sha256=pin,
        splits=splits,
        cost=cost,
        eligibility=score.eligibility(splits),
    )


def report(start: str, finish: str, result: dict) -> dict:
    a, b = (datetime.fromisoformat(t) for t in (start, finish))
    require(a.tzinfo == b.tzinfo == UTC and a <= b, "clock_error")
    return dict(
        **HEADER,
        state="complete",
        stage="done",
        started_utc=start,
        finished_utc=finish,
        **result,
    )


def produce(args, progress: dict) -> str:
    root, out = inputs.paths(args.root, args.output)
    out.mkdir(mode=0o700)
    reservation = out.lstat()
    start = datetime.now(UTC).isoformat()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".dt1-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir(mode=0o700)
        try:
            result = execute(root, args.block, work, progress)
            progress["stage"] = "publication"
            complete = report(start, datetime.now(UTC).isoformat(), result)
            phase.publish(work, out, reservation, complete)
        except (Exception, KeyboardInterrupt):
            failed = Path(tmp) / "failure"
            failed.mkdir(mode=0o700)
            failure = dict(**HEADER, state="error", started_utc=start, **progress)
            phase.publish(failed, out, reservation, failure)
            raise
    return exp.digest(out / "run.json")


def verify(args, progress: dict) -> dict:
    """An externally supplied pin is mandatory for every requested block."""
    blocks, splits, sealed = {}, {}, {}
    common = None
    for block in inputs.BLOCKS:
        pairs = getattr(args, block)
        if pairs is None:
            continue
        require(len(pairs) == 1, "repeated_pin")
        pair = pairs[0]
        progress["stage"] = "pin_" + block
        root, work = inputs.paths(args.root, Path(pair[0]))
        path = work / "run.json"
        saved = inventory.checked(path, pair[1])
        require(
            saved["state"] == "complete"
            and saved["stage"] == "done"
            and saved["protocol"]["block"] == block,
            "wrong_block",
        )
        result = execute(root, block, work, progress, saved)
        expected = report(saved["started_utc"], saved["finished_utc"], result)
        shared = fingerprint(result["protocol"]["shared"])
        require(
            fingerprint(expected) == fingerprint(saved)
            and exp.digest(path) == pair[1]
            and (common is None or common == shared),
            "incompatible_report",
        )
        common = shared
        blocks[block] = pair[1]
        splits.update(result["splits"])
        sealed[path] = pair[1]
        for split, summary in result["splits"].items():
            sealed[work / (split + ".jsonl")] = summary["rows_sha256"]
    require(blocks, "no_pins")
    require(
        all(not p.is_symlink() and exp.digest(p) == pin for p, pin in sealed.items()),
        "changed_during_verify",
    )
    return dict(
        **HEADER,
        state="verified",
        blocks=blocks,
        shared_sha256=common,
        rows=sum(s["rows"] for s in splits.values()),
        readings=sum(s["readings"] for s in splits.values()),
        eligibility=score.eligibility(splits),
    )


def main(argv=None) -> int:
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", allow_abbrev=False)
    run.add_argument("block", choices=inputs.BLOCKS)
    run.add_argument("root", type=Path)
    run.add_argument("output", type=Path)
    check = sub.add_parser("verify", allow_abbrev=False)
    check.add_argument("root", type=Path)
    for block in inputs.BLOCKS:
        check.add_argument(
            "--" + block, action="append", nargs=2, metavar=("DIR", "RUN_SHA256")
        )
    args = parser.parse_args(argv)
    previous, mask = os.environ.copy(), os.umask(0o077)
    progress = {"stage": "environment"}
    try:
        clean = exp.environment()
        if args.command == "run":
            require(previous.get("CUDA_VISIBLE_DEVICES") == "0", "gpu_0_required")
            clean["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ.clear()
        os.environ.update(clean)
        progress["stage"] = "paths"
        if args.command == "run":
            print("complete", args.block, produce(args, progress))
        else:
            print(json.dumps(verify(args, progress), sort_keys=True))
        return 0
    except (Exception, KeyboardInterrupt):
        print("error", progress["stage"], file=sys.stderr)
        return 2
    finally:
        os.environ.clear()
        os.environ.update(previous)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
