"""WT6. Frozen post-speech ablation with two independent offline processes.

Read one predeclared synthetic inventory. Keep timings out of semantic
comparison, and keep transcripts out of the aggregate report and console.
"""

from contextlib import redirect_stdout
import os
from pathlib import Path
import re
import sys
import time

import addressed_run as acquisition
import boundary_reads as turbo
import bridge_admission_inputs as binding
import endpoint_reads as ep
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
import profile_stage as stage
import rebind_reads as binder
import tail_ablation_inputs as inputs
import tail_ablation_score as metrics

DIRECTIONS = ("forward", "reverse")
INDEX = "index.json"
PIN = re.compile("[0-9a-f]{64}")
FIELDS = ("reads", "reread_padding_ms", "cpu_ms", "latency_ms", "reread_ms")
PROTOCOL = "d27b1051ca72f721af1628d471602f0a464b50ec3fb2b321ef0fa0d77a4df606"


def _identity(root, inventory, seals):
    stage.private(root, folder=True)
    require(
        sha(encode(seals))
        == "5d16cf198a06c9e4075bb996f7899be7dce0f654b9645860d28cfed2932fb14b"
        and len(inventory) == 224,
        "wt6_inventory",
    )
    require(
        inputs.PROTOCOL == PROTOCOL == exp.digest(exp.LAB / "TAIL_ABLATION.md"),
        "wt6_plan",
    )
    files = {}
    for name in (
        "tail_ablation_run.py",
        "tail_ablation_inputs.py",
        "tail_ablation_score.py",
        "granite_inputs.py",
        "profile_stage.py",
        "hybrid_run.py",
        "addressed_reads.py",
        "ma1_literal_stages.py",
        "rebind_reads.py",
        "phase_repeat_inputs.py",
    ):
        path = exp.LAB / name
        require(path.resolve() == path and path.is_file(), "wt6_source")
        files[name] = exp.digest(path)
    cuts = [
        [
            x.meta,
            sha(x.a) if x.a is not None else None,
            sha(x.b) if x.b is not None else None,
            sha(encode(x.original)),
        ]
        for x in inventory
    ]
    ctx = ep.context(
        "wt6",
        dict(
            plan=PROTOCOL,
            scripts=files,
            seals=seals,
            intervals_sha256=sha(encode(cuts)),
            independent_validation=False,
            physical_actions_measured=False,
        ),
    )
    ctx["schema"] = "nexa-synthetic-tail-ablation-v1"
    return ctx, turbo.si.weights(root)


def _open(root):
    stage.private(root, folder=True)
    items, seals = inputs.load(root)
    return items, _identity(root, items, seals)


def _order(items, direction):
    require(direction in DIRECTIONS, "wt6_direction")
    jobs = [
        (i, arm, pcm)
        for i, item in enumerate(items)
        for arm, pcm in (("a", item.a), ("b", item.b))
        if pcm is not None
    ]
    require(jobs, "wt6_empty")
    return jobs if direction == "forward" else jobs[::-1]


def _produce(root, jobs):
    def sample(n):
        readings = turbo.fa._sample()
        samples.append([n, readings, turbo.recognize.gpu_mib()])
        if readings[1] >= 74:
            time.sleep(0.65)

    results, samples = [], []
    with acquisition._device(root), redirect_stdout(sys.stderr):
        model, load = turbo.fa._model(root)
        worker = turbo.fa._worker()
        for n, (i, arm, pcm) in enumerate(jobs):
            if n % 10 == 0:
                sample(n)
            before = sha(pcm)
            pair = turbo.decode(model, worker, pcm)
            require(sha(pcm) == before, "wt6_changed")
            results.append([i, arm, before, pair])
        sample(len(jobs))
    return dict(results=results, load=load, samples=samples)


def _semantic(pair):
    return encode(binding._content(pair))


def _verify(data, items, ctx, direction):
    record = parse(data)
    require(
        encode(record) == data
        and record.keys() == {"identity", "direction", "results", "samples", "load"}
        and record["direction"] == direction
        and encode(record["identity"]) == encode(ctx),
        "wt6_pass",
    )
    jobs = _order(items, direction)
    results = record["results"]
    require(type(results) is list and len(results) == len(jobs), "wt6_count")
    rows = [dict(meta=x.meta, a=None, b=None) for x in items]
    for row, (i, arm, pcm) in zip(results, jobs, strict=True):
        require(
            type(row) is list
            and len(row) == 4
            and encode(row[:3]) == encode([i, arm, sha(pcm)]),
            "wt6_slot",
        )
        metrics._validate_decode(row[3])
        rows[i][arm] = row[3]
    resources = {k: record[k] for k in ("samples", "load")}
    load, samples = resources["load"], resources["samples"]
    require(
        type(load) is dict
        and load.keys() == {"load_ms", "before", "ready"}
        and binder.timing(load["load_ms"])
        and type(samples) is list
        and all(type(s) is list and len(s) == 3 and type(s[0]) is int for s in samples),
        "wt6_cost",
    )
    ep.validate(
        encode(dict(**resources, unique_pairs=len(jobs), files={})),
        {},
        dict(unique_pairs=len(jobs)),
        {},
    )
    return rows, resources


def _compare(x, y, items):
    drift = dict(acquisition_a=0, replica_a=0, replica_b=0, identical_input=0)
    for first, second, item in zip(x, y, items, strict=True):
        if first["a"] is None:
            continue
        original = {k: item.original[k] for k in FIELDS}
        metrics._validate_decode(original)
        for arm in ("a", "b"):
            if first[arm] is not None:
                drift["replica_" + arm] += int(
                    _semantic(first[arm]) != _semantic(second[arm])
                )
        drift["acquisition_a"] += int(_semantic(first["a"]) != _semantic(original))
        if item.meta["identical"]:
            drift["identical_input"] += int(
                _semantic(first["a"]) != _semantic(first["b"])
            )
    return drift


def _read(path, pin):
    info = stage.private(path, folder=True)
    require({p.name for p in path.iterdir()} == {INDEX}, "wt6_folder")
    raw = stage.locked(path / INDEX, pin)
    require(
        info.st_ctime_ns == stage.private(path, folder=True).st_ctime_ns, "wt6_race"
    )
    return raw


def _score(root, prefix, items, ctx, pins):
    results, timings = {}, {}
    for d in DIRECTIONS:
        data = _read(root / (prefix + d), pins[d])
        results[d], timings[d] = _verify(data, items, ctx, d)
    drift = _compare(results["forward"], results["reverse"], items)
    failures = sorted(k for k, n in drift.items() if n)
    summary = None if failures else metrics.summarize(results["forward"])
    return encode(
        dict(
            schema="nexa-synthetic-tail-ablation-report-v1",
            identity=ctx,
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            decision_measured=False,
            passes=pins,
            resources=timings,
            divergence=drift,
            invalid=bool(failures),
            discarded=bool(failures) or summary["discarded"],
            blocked_by=failures or summary["blocked_by"],
            summary=summary,
        )
    )


def execute(root, label, mode, identity=None, forward=None, reverse=None, verify=None):
    require(
        re.fullmatch("[a-z0-9]{1,24}", label)
        and mode in ("preflight", "score", *DIRECTIONS)
        and all(
            q is None or PIN.fullmatch(q) for q in (identity, forward, reverse, verify)
        )
        and (
            (mode == "preflight" and identity is None and verify is None)
            or (mode != "preflight" and identity is not None)
        )
        and (
            (
                mode == "score"
                and forward is not None
                and reverse is not None
                and forward != reverse
            )
            or (mode != "score" and forward is reverse is None)
        ),
        "wt6_request",
    )
    stage.private(root, folder=True)
    prefix = "wt6-" + label + "-"
    out = root / (prefix + mode)
    if mode != "preflight" and verify is None:
        require(not os.path.lexists(out), "wt6_exists")
    items, bound = _open(root)
    ctx = bound[0]
    origin = sha(encode(ctx))
    if mode == "preflight":
        return origin
    require(origin == identity, "wt6_identity")
    pins = {}
    if mode == "score":
        pins = dict(forward=forward, reverse=reverse)
        data = _score(root, prefix, items, ctx, pins)
    else:
        if verify is None:
            actual = _produce(root, _order(items, mode))
            data = encode(dict(identity=ctx, direction=mode, **actual))
        else:
            data = _read(out, verify)
        _verify(data, items, ctx, mode)
    require(0 < len(data) <= stage.LIMIT and _open(root)[1] == bound, "wt6_changed")
    for d, pin in pins.items():
        _read(root / (prefix + d), pin)
    seal = sha(data)
    if verify is None:
        stage.store_new(root, out, {INDEX: data})
    else:
        require(seal == verify, "wt6_verify")
    require(_read(out, seal) == data, "wt6_reopen")
    return seal


class Parser(exp.Parser):
    def error(self, message):
        raise exp.Invalid("wt6_args")


def main(argv):
    os.umask(0o077)
    try:
        parser = Parser(add_help=False, allow_abbrev=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("label")
        parser.add_argument("mode", choices=("preflight", *DIRECTIONS, "score"))
        for name in ("identity", "forward", "reverse", "verify"):
            parser.add_argument("--" + name)
        print(execute(**vars(parser.parse_args(argv))))
        return 0
    except (Exception, SystemExit):
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
