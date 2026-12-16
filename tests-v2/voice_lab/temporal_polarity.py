"""VP3. Compare one fixed temporal classifier on the sealed VP1 observations."""

import os
from pathlib import Path
import re
import sys
import tempfile
from time import perf_counter_ns, process_time_ns

import numpy as np

import experiment as exp
import measure
import phase_repeat
import polarity_inputs as inputs
import polarity_probe as vp1
import polarity_score
import temporal_polarity_dtw as dtw
import temporal_polarity_fit as fit
from experiment import require
from nbest import fingerprint

BANK = "6663bd5f5043ffaf050cd002e91a1471e80526ca402b6bf8fd9e244d79b7070d"
PLAN = "5258fb1227594872273cbad67fef78634e413b9ca00b431e05a1ea33e56ce7e7"
FILES = ("temporal_polarity.py", "temporal_polarity_fit.py", "temporal_polarity_dtw.py")
ORDERS = ("forward", "reverse")
STAGES = ("train_transform_ns", "train_distances_ns", "train_calibration_ns")


def preflight(args, progress):
    root, training = args.root, args.training
    inputs.locations(root, training, args.output)
    require(
        training == root / "rc34vp1-training"
        and args.output.parent == root
        and exp.digest(exp.LAB / "TEMPORAL_POLARITY.md") == PLAN
        and fit.vp1.THRESHOLD == polarity_score.THRESHOLD == 0.90
        and fit.LABELS == ("off", "on", "reject"),
        "vp3_protocol",
    )
    items, labels, refs, protocol = inputs.inventory(root, training, BANK, progress)
    require(
        len(items) == inputs.COUNT == 3137
        and len(labels) == fit.vp1.TRAIN == 2160
        and {k: len(v[0]) for k, v in refs.items()} == inputs.inv.COUNTS,
        "vp3_count",
    )
    meta = dict(
        git=protocol["source"]["git"],
        files={name: exp.digest(exp.LAB / name) for name in FILES},
        registration="9a771879c776a4078e75fb5461e819646cb0801d",
        plan=PLAN,
        vp1_protocol=fingerprint(protocol),
        **{
            k: protocol[k]
            for k in (
                "training_run",
                "training_sha256",
                "inventory_sha256",
                "reference_pins",
                "packages",
                "cpu",
                "python",
            )
        },
    )
    return items, labels, refs, meta


def _bound_observations(items, count, refs):
    anchors = [r for rows, _ in refs.values() for r in rows]
    train = {key for key, _ in items[:count]}
    require(len(train) == count and len(items) == count + len(anchors), "vp3_alignment")
    unique = {}
    for (pin, pcm), row in zip(items[count:], anchors, strict=True):
        require(
            pin not in train
            and pin == row["pcm_f32le_sha256"]
            and row["samples"] == pcm.size
            and inputs.enc.signal_digest(pcm) == pin,
            "vp3_alignment",
        )
        unique.setdefault(pin, pcm)
    return list(unique.items())


def _infer(item, bank, order):
    pin, pcm = item
    distances = np.empty(len(order))
    distances[order] = bank.distances(dtw.transform(pcm, pin))
    return distances


def _predictions(scores, refs):
    predictions, decisions = {}, {}
    for split, (rows, _) in refs.items():
        values = np.array([scores[r["pcm_f32le_sha256"]] for r in rows])
        decisions[split] = fit.decisions(values)
        predictions[split] = [
            dict(
                **{k: r[k] for k in polarity_score.IDENTITY},
                p=dict(zip(fit.LABELS, p.tolist(), strict=True)),
            )
            for r, p in zip(rows, values, strict=True)
        ]
    return predictions, decisions


def one_order(items, labels, observations, refs, order, progress):
    count = len(labels)
    indices = np.arange(count)
    if order == "reverse":
        indices = indices[::-1]
        observations = observations[::-1]
    progress["stage"] = order + "_train"
    started = perf_counter_ns()
    cpu = process_time_ns()
    train = np.empty((count, dtw.BINS, dtw.WIDTH))
    for i in indices:
        pin, pcm = items[i]
        train[i] = dtw.transform(pcm, pin)
    bank = dtw.Prototypes(train[indices])
    ready = perf_counter_ns()
    matrix = np.empty((count, count))
    for i in indices:
        matrix[i, indices] = bank.distances(train[i])
    compared = perf_counter_ns()
    progress["stage"] = order + "_calibration"
    model, evidence = fit.train(matrix, labels)
    calibrated = perf_counter_ns()
    progress["stage"] = order + "_observations"
    scores, latencies = {}, []
    for item in observations:
        before = perf_counter_ns()
        distances = _infer(item, bank, indices)
        scores[item[0]] = model.predict(distances[None, :])[0]
        latencies.append(perf_counter_ns() - before)
    cpu = process_time_ns() - cpu
    wall = perf_counter_ns() - started
    timing = dict(
        train_transform_ns=ready - started,
        train_distances_ns=compared - ready,
        train_calibration_ns=calibrated - compared,
        queries_ns=latencies,
        wall_ns=wall,
        cpu_ns=cpu,
        **vp1.resources(),
    )
    predictions, decisions = _predictions(scores, refs)
    evidence.update(
        prototype_sha256=fit.digest(train),
        decisions=decisions,
        predictions_sha256=fingerprint(predictions),
    )
    sequence = fingerprint(
        [items[i][0] for i in indices] + [p for p, _ in observations]
    )
    return predictions, evidence, sequence, timing


def summarize(timings, count):
    require(timings.keys() == set(ORDERS), "vp3_orders")
    result = {}
    for order, cost in timings.items():
        queries = cost["queries_ns"]
        elapsed = [cost[k] for k in STAGES]
        memory = cost["peak_rss_mib"]
        require(
            cost.keys() == {*STAGES, "wall_ns", "cpu_ns", "queries_ns", "peak_rss_mib"}
            and type(queries) is list
            and len(queries) == count
            and all(
                type(v) is int and v > 0
                for v in (*elapsed, *queries, cost["wall_ns"], cost["cpu_ns"])
            )
            and cost["wall_ns"] >= sum(elapsed) + sum(queries)
            and type(memory) is float
            and np.isfinite(memory)
            and memory > 0,
            "vp3_cost",
        )
        result[order] = dict(
            **measure.percentiles([v / 1e6 for v in queries]),
            maximum=max(queries) / 1e6,
            total=sum(queries) / 1e6,
        )
    return result


def evaluate(data, progress):
    items, labels, refs, source = data
    observations = _bound_observations(items, len(labels), refs)
    orders, costs = {}, {}
    outcomes = None
    for order in ORDERS:
        predictions, evidence, sequence, timing = one_order(
            items, labels, observations, refs, order, progress
        )
        progress["stage"] = order + "_metrics"
        report = polarity_score.report(predictions, refs)
        require(
            report["unique_pcm"] == len(observations)
            and report["predictions_sha256"] == evidence["predictions_sha256"]
            and report["production_authorized_by_report"] is False,
            "vp3_score",
        )
        result = dict(evidence=evidence, report=report)
        if outcomes is None:
            outcomes = result
        require(fingerprint(result) == fingerprint(outcomes), "vp3_order_drift")
        orders[order] = dict(order_sha256=sequence, result_sha256=fingerprint(result))
        costs[order] = timing
    require(
        orders["forward"]["order_sha256"] != orders["reverse"]["order_sha256"],
        "vp3_order",
    )
    return dict(
        schema="nexa-temporal-polarity-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        actions_measured=False,
        source=source,
        orders=orders,
        **outcomes,
    ), costs


def _read(folder, pin):
    vp1.sealed(folder, {"run.json"})
    path = folder / "run.json"
    require(path.stat().st_size <= 32 * 2**20, "vp3_size")
    return inputs.inv.checked(path, pin)


def _assemble(result, costs):
    return dict(
        **result, costs=costs, query_ms=summarize(costs, result["report"]["unique_pcm"])
    )


def run(a, progress):
    verify = a.command == "verify"
    require(
        (verify and a.pin is not None and re.fullmatch("[a-f0-9]{64}", a.pin))
        or (not verify and a.pin is None),
        "vp3_pin",
    )
    data = preflight(a, progress)
    if a.command == "check":
        return fingerprint(data[-1])
    target = a.output
    if verify:
        archived = _read(target, a.pin)
        require(
            fingerprint(archived["source"]) == fingerprint(data[-1]),
            "vp3_archived_source",
        )
    else:
        require(not os.path.lexists(target), "vp3_existing")
    result, costs = evaluate(data, progress)
    del data
    current = _assemble(result, costs)
    progress["stage"] = "recheck"
    require(
        fingerprint(preflight(a, progress)[-1]) == fingerprint(result["source"]),
        "vp3_drift",
    )
    progress["stage"] = "report"
    if verify:
        require(
            fingerprint(_assemble(result, archived["costs"])) == fingerprint(archived)
            and fingerprint(_read(target, a.pin)) == fingerprint(archived),
            "vp3_recomputed",
        )
        return a.pin
    target.mkdir(mode=0o700)
    reservation = target.lstat()
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".vp3-") as tmp:
        work = Path(tmp) / "output"
        work.mkdir(mode=0o700)
        phase_repeat.publish(work, target, reservation, current)
    pin = exp.digest(target / "run.json")
    require(fingerprint(_read(target, pin)) == fingerprint(current), "vp3_output")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=("check", "run", "verify"))
    for name in ("root", "training", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin", nargs="?")
    progress = dict(stage="environment")
    try:
        args = parser.parse_args(argv)
        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and all(
                os.environ.get(k) == "1"
                for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            ),
            "vp3_cpu",
        )
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            print(run(args, progress))
        return 0
    except Exception as error:
        reason = str(error) if isinstance(error, exp.Invalid) else type(error).__name__
        print(
            "VP3 rejected",
            progress["stage"],
            reason if re.fullmatch("[a-zA-Z0-9_]{1,48}", reason) else "invalid",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
