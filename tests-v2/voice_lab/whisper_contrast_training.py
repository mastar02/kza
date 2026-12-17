"""WLA2. Fit the fixed synthetic contrast schedule twice and seal one adapter."""

from copy import deepcopy
from itertools import chain
import math
import os
from pathlib import Path
import re
import resource
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_contrast_bank as bank
import whisper_contrast_fit as opt
import whisper_lowrank as model
import whisper_training as base

INDEX, TENSOR = base.INDEX, base.TENSOR
PLAN = "91bb5ecdeaea893843440a3e64c45f8fcc7f4254ea69879cf4ddc5c3a454121a"
SOURCES = (
    "WHISPER_TRANSFER.md",
    "WHISPER_CONTRAST.md",
    "WHISPER_CONTRAST_FIT.md",
    "whisper_cache.py",
    "whisper_contrast_cache.py",
    "whisper_contrast_training.py",
    "whisper_contrast_fit.py",
    "whisper_contrast_bank.py",
    "whisper_contrast_text.py",
    "profile_stage.py",
)


def _identity(root, folder, pin, producer, code):
    """Bind the fit commit, which can precede the independent evaluation."""
    require(
        folder == root / "wla2-enc1" and type(pin) is str and type(producer) is str,
        "wla2_fit_source",
    )
    stage.private(folder, folder=True)
    meta = base._identity(root, folder, pin, producer, code)
    deps = meta["dependencies"] | {k: exp.digest(exp.LAB / k) for k in SOURCES}
    require(
        deps["WHISPER_TRANSFER.md"] == meta["plan"]
        and deps["WHISPER_CONTRAST.md"] == bank.PLAN
        and deps["WHISPER_CONTRAST_FIT.md"] == PLAN,
        "wla2_fit_plan",
    )
    return dict(
        meta,
        config=deepcopy(meta["config"]),
        schema="wla2-synthetic-training-v1",
        dependencies=deps,
        plan=bank.PLAN,
        train=opt.TRAINING,
        rows=opt.SIZE,
        rejects=list(opt.REJECTS),
    )


def _destination(root, out):
    stage.private(root, folder=True)
    require(out == root / "wla2-fit1", "wla2_fit_path")


def _inputs(root, folder, pin, producer):
    import whisper_contrast_cache as cache2

    data = cache2.training(root, folder, pin, producer, full=True)
    require(type(data) is tuple and len(data) == 3, "wla2_fit_inputs")
    texts, reject, fetch = data
    require(
        type(texts) is tuple
        and type(reject) is tuple
        and len(texts) == len(reject) == opt.SIZE
        and all(type(t) is str for t in texts)
        and all(type(v) is bool for v in reject)
        and sha(encode((texts, reject))) == opt.TRAINING
        and callable(fetch),
        "wla2_fit_inputs",
    )
    return texts, reject, fetch


def _check(report, context, raw):
    require(
        type(report) is dict
        and report.keys()
        == {"context", "passes", "sha256", "wall_ns", "cpu_ns", "peak_rss_kib"}
        and encode(report["context"]) == encode(context)
        and all(
            base._positive(report[k]) for k in ("wall_ns", "cpu_ns", "peak_rss_kib")
        )
        and type(raw) is bytes
        and report["sha256"] == sha(raw),
        "wla2_fit_record",
    )
    opt.check(report["passes"], raw)


def _inspect(folder, seal, context):
    stage.private(folder, folder=True)
    require(
        type(seal) is str
        and re.fullmatch(base.cache.DIGEST, seal)
        and {p.name for p in folder.iterdir()} == {INDEX, TENSOR},
        "wla2_fit_seal",
    )
    data = stage.locked(folder / INDEX, seal)
    report = stage.record(data, "wla2_fit_json")
    require(encode(report) == data, "wla2_fit_encoding")
    raw = stage.locked(folder / TENSOR)
    _check(report, context, raw)
    return report, raw


def read(root, out, seal, context):
    """Check the exact fit receipt and both schedules without loading a decoder."""
    _destination(root, out)
    return _inspect(out, seal, context)


def _train(torch, root, training, number):
    texts, reject, fetch = training
    # Cross-check the actual cache accesses, independently of the logged order.
    expected = chain.from_iterable(chain.from_iterable(model.permutation(opt.SIZE)))

    def bounded(i):
        require(type(i) is int and i == next(expected, None), "wla2_fit_order")
        return fetch(i)

    def progress(epoch, step, loss):
        require(
            type(epoch) is int
            and type(step) is int
            and type(loss) is float
            and math.isfinite(loss),
            "wla2_fit_progress",
        )
        print("wla2_fit", number, epoch, step, loss, file=sys.stderr, flush=True)

    raw, history = opt.fit(torch, root, bounded, texts, reject, progress=progress)
    require(next(expected, None) is None, "wla2_fit_short")
    require(type(raw) is bytes, "wla2_fit_tensor")
    return raw, deepcopy(history)


def _revalidate(root, folder, pin, producer, context):
    _inputs(root, folder, pin, producer)
    current = _identity(root, folder, pin, producer, exp.source()["git"])
    require(encode(current) == encode(context), "wla2_fit_sources")


def run(root, folder, pin, producer, out, verify=None):
    _destination(root, out)
    if verify is None:
        require(not os.path.lexists(out), "wla2_fit_new")
    context = _identity(root, folder, pin, producer, exp.source()["git"])
    if verify is not None:
        read(root, out, verify, context)
        _revalidate(root, folder, pin, producer, context)
        # A full cache scan can be long. Re-open the sealed pair at the end.
        read(root, out, verify, context)
        return verify

    training = _inputs(root, folder, pin, producer)
    torch = model.runtime()
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    raw, first = _train(torch, root, training, 1)
    second_raw, second = _train(torch, root, training, 2)
    require(raw == second_raw, "wla2_fit_drift")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(
        context=context,
        passes=[first, second],
        sha256=sha(raw),
        wall_ns=time.perf_counter_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_rss_kib=peak if sys.platform != "darwin" else (peak + 1023) // 1024,
    )
    _check(report, context, raw)
    body = encode(report)
    seal = sha(body)
    _revalidate(root, folder, pin, producer, context)
    with stage.pending(root, out) as pending:
        stage.publish(pending / TENSOR, raw)
        stage.publish(pending / INDEX, body)
        _inspect(pending, seal, context)
    read(root, out, seal, context)
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("pin")
    parser.add_argument("encoder_commit")
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(
            run(
                args.root,
                args.cache,
                args.pin,
                args.encoder_commit,
                args.out,
                args.verify,
            )
        )
    except (Exception, KeyboardInterrupt):
        print("wla2_fit_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
