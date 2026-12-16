"""SC2. Fit a synthetic Spanish CTC adapter in RAM and publish aggregates only."""

from __future__ import annotations

import math
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import experiment as exp
import measurement_check
import q17_tape as tape
import spanish_adapter_fit as model
import spanish_adapter_inputs as signals
import spanish_adapter_score as score
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

NOTES = "4bde5328171b7fadcf3d85e3dd4e95072a74ca823a180f9cad8fd721d2abb9c8"
TARGET = r"sc2-report-[a-z0-9]{1,24}\.json"
EVAL = 2119


def source():
    require(
        exp.digest(exp.LAB / "SPANISH_ADAPTER.md") == signals.PROTOCOL
        and exp.digest(exp.LAB / "SPANISH_ADAPTER_CHECKS.md") == NOTES,
        "sc2_plan",
    )
    return dict(base=tape.source(), sc2=signals.PROTOCOL, checks=NOTES)


def stats(times):
    values = sorted(times)
    require(values and all(type(x) is int and x > 0 for x in values), "sc2_time")
    return dict(
        n=len(values),
        total_ns=sum(values),
        p50_ns=values[math.ceil(len(values) * 0.50) - 1],
        p95_ns=values[math.ceil(len(values) * 0.95) - 1],
        p99_ns=values[math.ceil(len(values) * 0.99) - 1],
        max_ns=values[-1],
    )


def _progress(stage, n):
    if not n % 500:
        print(stage, n, file=sys.stderr, flush=True)


def train(torch, encoder, training):
    pcm, texts, negative, _ = training
    labels = model.targets(texts, encoder.tokens)
    steps, latency = [], []
    error = 0.0
    for i, clip in enumerate(pcm):
        _progress("features", i)
        step, ns, delta = encoder.observe(clip)
        error = max(error, delta)
        steps.append(step)
        latency.append(ns)
    proof = None
    times = []
    for i in range(2):
        _progress("fit_" + str(i), 0)
        start = time.perf_counter_ns()
        params, record = model.fit(torch, steps, labels, negative)
        times.append(time.perf_counter_ns() - start)
        if proof is not None:
            require(encode(record) == encode(proof), "sc2_fit_drift")
        proof = record
    return (
        params,
        dict(training_features=stats(latency), fits_ns=times),
        dict(
            fits=2,
            fit=proof,
            labels_sha256=sha(encode(labels)),
            max_absolute_delta=error,
        ),
    )


def evaluate(torch, encoder, pcm, weights, reverse):
    table = [None] * len(pcm)
    times = defaultdict(list)
    error = 0.0
    seq = range(len(pcm))
    for n, i in enumerate(reversed(seq) if reverse else seq):
        _progress("reverse" if reverse else "forward", n)
        step, ns, delta = encoder.observe(pcm[i])
        error = max(error, delta)
        t = time.perf_counter_ns()
        table[i] = model.predict(torch, step, weights, encoder.tokens)
        decode = time.perf_counter_ns() - t
        times["encoder"].append(ns)
        times["greedy_pair"].append(decode)
        times["combined"].append(ns + decode)
    return tuple(table), {k: stats(v) for k, v in times.items()}, error


def paired(torch, encoder, data, weights):
    a, fwd, err_a = evaluate(torch, encoder, data.pcm, weights, False)
    b, rev, err_b = evaluate(torch, encoder, data.pcm, weights, True)
    require(a == b and len(a) == EVAL, "sc2_order")
    base, adapted = zip(*a, strict=True)
    result = score.summarize(data.rows, base, adapted)
    require(result.get("production_authorized_by_report") is False, "sc2_score")
    return dict(
        passes=2,
        readings_sha256=sha(encode(a)),
        max_absolute_delta=max(err_a, err_b),
        changed_between_engines=sum(u != v for u, v in a),
        prediction_drift=0,
        comparison=result,
    ), dict(forward=fwd, reverse=rev)


def experiment(root):
    import onnx

    torch = model.runtime()
    origin = source()
    identity = model.sc.identity()
    training = signals.training(root)
    evaluation = signals.evaluation(root)
    overlap = signals.overlaps(training, evaluation)
    require(
        len(training[0]) == model.TRAIN
        and len(evaluation.pcm) == EVAL
        and overlap["pcm"] == 0,
        "sc2_input",
    )
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    encoder = model.Encoder(root)
    loading = time.perf_counter_ns() - start
    weights, cost, learned = train(torch, encoder, training)
    observed, decoding = paired(torch, encoder, evaluation, weights)
    elapsed = time.perf_counter_ns() - start
    used = time.process_time_ns() - cpu
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    evidence = dict(
        config=model.CONFIG,
        network=encoder.base.verify(),
        source=origin,
        runtime=dict(onnx=onnx.__version__, torch=str(torch.__version__), **identity),
        train=training[3],
        evaluation=evaluation.meta,
        overlap=overlap,
        fit=learned,
        observed=observed,
    )
    require(
        source() == origin
        and identity == model.sc.identity()
        and encode(signals.training(root)[3]) == encode(training[3])
        and encode(signals.evaluation(root).meta) == encode(evaluation.meta),
        "sc2_drift",
    )
    return dict(
        schema="nexa-sc2-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        evidence=evidence,
        measurements=dict(
            load_ns=loading,
            total_ns=elapsed,
            process_ns=used,
            peak_rss_kib=peak,
            **cost,
            **decoding,
        ),
    )


def run(root, out, verify=None):
    previous = tape.location(root, out, TARGET, verify)
    report = experiment(root)
    measurement_check.sc2(report.get("measurements"))
    raw = encode(report)
    require(
        len(raw) <= tape.LIMIT and report["production_authorized_by_report"] is False,
        "sc2_result",
    )
    if previous is None:
        publish(out, raw)
        pin = sha(raw)
    else:
        # Recompute all non-timing fields. The externally supplied digest
        # still authenticates the exact original performance measurements.
        old = parse(previous)
        measurement_check.sc2(old.get("measurements"))
        require(
            encode(old) == previous
            and encode(dict(old, measurements=report["measurements"])) == raw,
            "sc2_recompute",
        )
        pin = verify
    require(
        tape.location(root, out, TARGET, pin)
        == (raw if previous is None else previous),
        "sc2_result",
    )
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--verify")
    args = p.parse_args(argv)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        print(run(args.root, args.root / (args.label + ".json"), args.verify))
    except exp.Invalid as exc:
        reasons = {
            "sc2_plan",
            "sc2_time",
            "sc2_fit_drift",
            "sc2_order",
            "sc2_score",
            "sc2_input",
            "sc2_drift",
            "sc2_result",
            "sc2_measurements",
            "sc2_recompute",
            "sc2_pcm",
            "sc2_tokens",
            "sc2_graph",
            "sc2_tensor",
            "sc2_shape",
            "sc2_greedy_drift",
            "sc2_target",
            "sc2_loss",
            "sc2_finite",
            "sc2_prediction",
            "sc2_runtime",
            "sc2_provider",
            "sc2_device",
            "sc2_probabilities",
            "sc2_population",
            "sc2_torch",
            "sc2_onnx",
            "sc2_labels",
        }
        print(str(exc) if str(exc) in reasons else "sc2_rejected")
        return 2
    except (ImportError, OSError):
        print("sc2_unavailable")
        return 3
    except Exception:
        print("sc2_internal")
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
