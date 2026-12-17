"""WLA1-F. Check a fixed synthetic split and fit the 327,680 parameters twice."""

from __future__ import annotations

import argparse
import math
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np

import experiment as exp
import profile_stage as stage
import whisper_cache as cache
import whisper_lowrank as model
from experiment import Invalid, require
from hybrid_run import encode, sha

INDEX = "fit.json"
TENSOR = "adapter.f32"
COUNT = 2 * model.D * model.RANK * model.LAYERS * len(model.LOCATIONS)
SOURCES = ("whisper_training.py", "whisper_lowrank.py")
FAULTS = (
    Invalid,
    OSError,
    ImportError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    OverflowError,
    RuntimeError,
    RecursionError,
)


def _identity(root, folder, pin, producer, code):
    model.weights(root)
    require(
        type(code) is str
        and re.fullmatch("[0-9a-f]{40}", code)
        and re.fullmatch(cache.DIGEST, pin)
        and re.fullmatch("[0-9a-f]{40}", producer),
        "wla1_fit_source",
    )
    return dict(
        schema="wla1-synthetic-training-v1",
        origin=code,
        dependencies={f: exp.digest(exp.LAB / f) for f in SOURCES},
        encoder=dict(name=folder.name, seal=pin, producer=producer),
        plan=cache.PLAN,
        train=cache.TRAIN,
        evaluation=cache.EVAL,
        config=model.CONFIG,
        runtime=dict(torch="2.11.0+cpu", transformers="5.24.1", numpy=np.__version__),
        synthetic_only=True,
        production_authorized_by_report=False,
    )


def _destination(root, out):
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch("wla-fit[1-9][0-9]{0,2}", out.name),
        "wla1_fit_path",
    )


def _positive(n):
    return type(n) is int and n > 0


def _attempt(history):
    require(
        type(history) is dict
        and history.keys() == {"origin", "targets", "epochs"}
        and all(
            type(history[k]) is str and re.fullmatch(cache.DIGEST, history[k])
            for k in ("origin", "targets")
        )
        and type(history["epochs"]) is list
        and len(history["epochs"]) == model.EPOCHS,
        "wla1_attempt",
    )
    checks = []
    for epoch, (step, order) in enumerate(
        zip(history["epochs"], model.permutation(), strict=True), 1
    ):
        item = step.copy()
        require(
            type(step) is dict
            and item.keys()
            == {"epoch", "order", "losses", "norms", "end", "elapsed_ns"}
            and _positive(item.pop("elapsed_ns"))
            and _positive(item["epoch"])
            and item["epoch"] == epoch
            and item["order"] == sha(encode(order))
            and re.fullmatch(cache.DIGEST, item["end"]),
            "wla1_epoch_log",
        )
        for f in ("losses", "norms"):
            values = step[f]
            require(
                type(values) is list
                and len(values) == len(order)
                and all(
                    type(v) is float and math.isfinite(v) and v >= 0 for v in values
                )
                and any(v > 0 for v in values),
                "wla1_metric",
            )
        checks.append(item)
    return encode(dict(history, epochs=checks))


def _check(report, context, raw):
    require(type(raw) is bytes and len(raw) == 4 * COUNT, "wla1_fit_record")
    digest = sha(raw)
    require(
        np.isfinite(np.frombuffer(raw, dtype="<f4")).all()
        and encode(report["context"]) == encode(context)
        and report.keys()
        == {"context", "passes", "sha256", "wall_ns", "cpu_ns", "peak_rss_kib"}
        and report["sha256"] == digest
        and all(_positive(report[k]) for k in ("wall_ns", "cpu_ns", "peak_rss_kib")),
        "wla1_fit_record",
    )
    passed = report["passes"]
    require(
        type(passed) is list
        and len(passed) == 2
        and _attempt(passed[0]) == _attempt(passed[1])
        and passed[0]["epochs"][-1]["end"] == digest
        and passed[0]["origin"] != digest,
        "wla1_fit_repeat",
    )


def read(root, out, seal, context):
    _destination(root, out)
    stage.private(out, folder=True)
    require(
        type(seal) is str
        and re.fullmatch(cache.DIGEST, seal)
        and {p.name for p in out.iterdir()} == {INDEX, TENSOR},
        "wla1_fit_seal",
    )
    data = stage.locked(out / INDEX, seal)
    report = stage.record(data, "wla1_fit_json")
    require(encode(report) == data, "wla1_fit_encoding")
    raw = stage.locked(out / TENSOR, report["sha256"])
    _check(report, context, raw)
    return report, raw


def _train(torch, root, folder, pins, training, rep):
    net = model.Decoder(torch, root)

    def progress(epoch, step, loss):
        print("wla1_fit", rep, epoch, step, loss, flush=True)

    try:
        # Do not pass evaluation PCM, labels or cache pins to the optimizer.
        require(len(pins) == cache.LEARN, "wla1_fit_boundary")
        return net.learn(folder, pins, training[1], training[2], progress=progress)
    finally:
        net.adapter.remove()


def run(root, folder, pin, producer, out, verify=None):
    _destination(root, out)
    origin = exp.source()["git"]
    ctx = _identity(root, folder, pin, producer, origin)
    training, _, frozen = cache.from_cache(root, folder, pin, producer)
    if verify is not None:
        read(root, out, verify, ctx)
        return verify
    require(not out.exists() and not out.is_symlink(), "wla1_fit_new")
    torch = model.runtime()
    history = []
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    prev = None
    for rep in (1, 2):
        tensor, record = _train(
            torch, root, folder, frozen["pins"][: cache.LEARN], training, rep
        )
        require(prev is None or prev == tensor, "wla1_fit_drift")
        prev = tensor
        history.append(record)
        print("wla1_trained", rep, sha(tensor), flush=True)
    result = dict(
        context=ctx,
        passes=history,
        sha256=sha(prev),
        wall_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    _check(result, ctx, prev)
    body = encode(result)
    require(
        _identity(root, folder, pin, producer, exp.source()["git"]) == ctx
        and cache.from_cache(root, folder, pin, producer)[2] == frozen,
        "wla1_fit_sources",
    )
    stage.store_new(root, out, {INDEX: body, TENSOR: prev})
    read(root, out, sha(body), ctx)
    return sha(body)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("pin")
    p.add_argument("encoder_commit")
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.cache, a.pin, a.encoder_commit, a.out, a.verify))
    except FAULTS:
        print("wla1_fit_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
