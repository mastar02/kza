"""AC7. Reacquire and seal native Turbo scores, without running a house."""

from contextlib import redirect_stdout
from importlib import metadata
import os
from pathlib import Path
import resource
import sys
import time

import activity_pcm as pcm
import activity_record as rec
import activity_run as ac5
import experiment as exp
import factor_reads as fa
import q17_tape as tape
import trial_bounds as ac6
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from spanish_adapter import stats

PLAN = "7c95d1a6f0a65a5e0c2bedd62be88c539e8502b68f3723fd8fae61e35e133a9f"
TARGET = r"ac7-turbo-[a-z0-9]{1,24}\.json"
PROFILES = ("neutral", "peak", "hp100")


def source(root):
    path = exp.LAB / "PROFILE_HOME.md"
    try:
        require(
            not path.is_symlink() and path.is_file() and exp.digest(path) == PLAN,
            "ac7_plan",
        )
    except OSError:
        raise exp.Invalid("ac7_plan") from None
    require(
        rec.PROFILES == PROFILES == pcm.PROFILES
        and rec.PASSES == ("forward", "reverse"),
        "ac7_profiles",
    )
    try:
        require(
            all(metadata.version(k) == v for k, v in ac6.VERSIONS.items()),
            "ac7_environment",
        )
        return dict(ac5.source(root), ac7=PLAN, ac5_seal=ac6.AC5_PIN)
    except metadata.PackageNotFoundError:
        raise exp.Invalid("ac7_environment") from None


def order(indices, arm):
    require(arm in rec.PASSES and type(indices) is dict and indices, "ac7_order")
    grid = tuple((i, p) for i in sorted(indices) for p in PROFILES)
    return grid if arm == "forward" else grid[::-1]


def acquire(dataset, call):
    data, indices, hashes, _, texts = dataset
    runs = {}
    samples = []
    calls = 0
    for arm in rec.PASSES:
        runs[arm] = rows = []
        for i, p in order(indices, arm):
            if calls % rec.EVERY == 0:
                samples.append(ac5.sample(calls))
            if calls % 150 == 0:
                print(arm, calls, file=sys.stderr, flush=True)
            x = pcm.variant(data.pcm[i], "native", p)
            digest = hashes[i]["native"][p]
            require(sha(x) == digest, "ac7_pcm")
            obs, timing = call(x)
            require(sha(x) == digest, "ac7_changed")
            fa._cell(obs, timing)
            require(obs["text"] == texts[i]["native"][p], "ac7_turbo")
            rows.append([i, p, digest, obs, timing])
            calls += 1
    samples.append(ac5.sample(calls))
    return runs, samples


def validate(dataset, runs, samples, usage):
    _, indices, hashes, _, texts = dataset
    require(type(runs) is dict and set(runs) == set(rec.PASSES), "ac7_runs")
    observations = {i: {} for i in indices}
    costs = {}
    for arm in rec.PASSES:
        rows = runs[arm]
        keys = order(indices, arm)
        require(type(rows) is list and len(rows) == len(keys), "ac7_grid")
        durations = {
            p: {"wall_ns": [], "cpu_ns": [], "worker_ms": []} for p in PROFILES
        }
        for row, key in zip(rows, keys, strict=True):
            require(type(row) is list and len(row) == 5, "ac7_record")
            i, p, digest, obs, timing = row
            require(
                type(i) is int and (i, p) == key and hashes[i]["native"][p] == digest,
                "ac7_binding",
            )
            fa._cell(obs, timing)
            require(obs["text"] == texts[i]["native"][p], "ac7_turbo")
            require(
                -1e3 <= obs["avg_logprob"] <= 0
                and 0 <= obs["no_speech_prob"] <= 1
                and obs["compression_ratio"] >= 0,
                "ac7_quality",
            )
            if arm == "forward":
                observations[i][p] = dict(obs=obs, timing=timing)
            else:
                require(
                    encode(obs) == encode(observations[i][p]["obs"]), "ac7_reordering"
                )
            for src, target in (("wall_ms", "wall_ns"), ("cpu_ms", "cpu_ns")):
                durations[p][target].append(rec.integer(round(1e6 * timing[src])))
            durations[p]["worker_ms"].append(rec.integer(timing["worker_ms"], 0))
        costs[arm] = {
            p: dict(
                wall=stats(v["wall_ns"]),
                cpu=stats(v["cpu_ns"]),
                worker_ms=ac5.check.distribution(v["worker_ms"]),
            )
            for p, v in durations.items()
        }
    gpu = rec.check_samples(samples, sum(len(rows) for rows in runs.values()))
    require(
        type(usage) is dict
        and set(usage) == {"total_ns", "load_ns", "process_ns", "peak_rss_kib"},
        "ac7_usage",
    )
    for value in usage.values():
        rec.integer(value)
    for kind, limit in (
        ("wall", usage["total_ns"] - usage["load_ns"]),
        ("cpu", usage["process_ns"]),
    ):
        require(
            sum(
                cost[kind]["total_ns"]
                for run in costs.values()
                for cost in run.values()
            )
            <= limit,
            "ac7_time",
        )
    return observations, dict(costs=costs, gpu=gpu)


def readout(provenance, dataset, runs, samples, usage):
    observations, measurements = validate(dataset, runs, samples, usage)
    report = dict(
        schema="nexa-ac7-turbo-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=provenance,
        configuration=dict(
            language="es",
            device="cuda:0",
            precision="float16",
            beam=5,
            cell="000",
            level="native",
            profiles=PROFILES,
            model=fa.nbest.MODEL,
        ),
        usage=usage,
        measurements=measurements,
        observations=runs,
        samples=samples,
    )
    return observations, encode(report)


def restore(data, provenance, dataset):
    try:
        d = parse(data)
    except (ValueError, TypeError, RecursionError):
        raise exp.Invalid("ac7_record") from None
    require({"observations", "samples", "usage"} <= d.keys(), "ac7_record")
    observations, raw = readout(
        provenance, dataset, d["observations"], d["samples"], d["usage"]
    )
    require(raw == data, "ac7_recompute")
    return observations


def run(root, out, verify=None):
    prior = tape.location(root, out, TARGET, verify)
    provenance = source(root)
    stamps = fa.si.weights(root)
    dataset = ac6.evidence(root)
    if prior is None:
        begin = time.perf_counter_ns()
        cpu = time.process_time_ns()
        # Keep explicit progress counters on stderr, discard worker stdout.
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            fa._environment()
            model, _ = fa._model(root)
            try:
                slot = fa._worker()
                loading = time.perf_counter_ns() - begin
                runs, samples = acquire(
                    dataset, lambda x: fa._invoke(model, slot, x, "000")
                )
            finally:
                del model
        usage = dict(
            total_ns=time.perf_counter_ns() - begin,
            load_ns=loading,
            process_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        _, raw = readout(provenance, dataset, runs, samples, usage)
    else:
        restore(prior, provenance, dataset)
        raw = prior
    require(len(raw) <= tape.LIMIT, "ac7_size")
    ac5.close_inputs(
        root,
        dataset[0],
        {k: v for k, v in provenance.items() if k not in ("ac7", "ac5_seal")},
        stamps,
    )
    require(provenance == source(root), "ac7_origin")
    tape.location(root, root / ac6.AC5_FILE, ac5.TARGET, ac6.AC5_PIN)
    if prior is None:
        publish(out, raw)
    pin = sha(raw)
    require(tape.location(root, out, TARGET, pin) == raw, "ac7_output")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        print(run(args.root, args.root / (args.label + ".json"), args.verify))
        return 0
    except Exception as e:
        public = {
            "ac7_order",
            "ac7_profiles",
            "ac7_changed",
            "ac7_runs",
            "ac7_grid",
            "ac7_record",
            "ac7_output",
            "ac7_plan",
            "ac7_environment",
            "ac7_binding",
            "ac7_turbo",
            "ac7_reordering",
            "ac7_quality",
            "ac7_usage",
            "ac7_size",
            "ac7_time",
            "ac7_origin",
            "ac7_recompute",
            "ac7_pcm",
            "fa1_environment",
            "fa1_gpu_budget",
            "fa1_model",
            "fa1_timing",
            "fa1_version",
            "fa1_read",
            "ac5_measurement",
            "ac5_samples",
            "ac5_drift",
            "ac6_predecessor",
            "q17_pin",
            "q17_existing",
        }
        print(
            str(e) if type(e) is exp.Invalid and str(e) in public else "ac7_invalid",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
