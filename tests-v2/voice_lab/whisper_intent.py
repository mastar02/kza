"""WIC1. Two fresh CPU fits and a sealed, reproducible synthetic comparison."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import polarity_corpus_text as recipe
import profile_stage as stage
import whisper_cache as cache
import whisper_intent_net as net
import whisper_intent_score as score


PLAN = "35370180f06cad5967eaed28cec455aa29d1d29e0e692e37a353b7589d431be5"
ENCODER = "b5d5af7bec1f1d1b185cf7f7f7788ede5fedf9e4c36f3176da6e5f7d2d32bc68"
PRODUCER = "2df188835c3eef0feef76fe73687351d8d1d3c78"
DIRECTIONS = ("forward", "reverse")
MODEL_SIZE = 610204
WEIGHTS = "head.bin"
HEADER = "report.json"
LABELS = ("off", "on", "reject")
LOGITS = {d: f"{d}.bin" for d in DIRECTIONS}


def runtime():
    require(
        all(
            os.environ.get(k) == v
            for k, v in {
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            }.items()
        ),
        "wic1_environment",
    )
    import torch

    require(
        torch.__version__ == "2.11.0+cpu" and torch.version.cuda is None, "wic1_runtime"
    )
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(
        torch.get_num_threads() == 2
        and torch.get_num_interop_threads() == 1
        and torch.are_deterministic_algorithms_enabled(),
        "wic1_cpu",
    )
    return torch


def source():
    files = (
        "WHISPER_INTENT.md",
        "whisper_cache.py",
        "whisper_intent.py",
        "whisper_intent_net.py",
        "whisper_intent_score.py",
        "spanish_adapter_score.py",
        "profile_stage.py",
        "polarity_corpus_text.py",
    )
    deps = {name: exp.digest(exp.LAB / name) for name in files}
    require(deps["WHISPER_INTENT.md"] == PLAN, "wic1_protocol")
    return dict(git=exp.source()["git"], dependencies=deps)


def classes(train):
    waves, texts, reject, _ = train
    examples, _ = recipe.grid()
    data = sorted(examples, key=lambda e: e.key)
    require(
        len(waves) == len(data) == cache.LEARN
        and len({e.key for e in data}) == cache.LEARN
        and tuple(e.line.text for e in data) == texts
        and all(e.line.label in LABELS for e in data),
        "wic1_recipe",
    )
    labels = tuple(LABELS.index(e.line.label) for e in data)
    require(
        type(reject) is tuple
        and encode(reject) == encode([i == 2 for i in labels])
        and all(labels.count(i) == 720 for i in range(3)),
        "wic1_classes",
    )
    return labels


def sequences(folder, pins, samples, start):
    """Trim only the known 30 s right padding. Never trim silence inside the signal."""
    for i, pcm in enumerate(samples, start):
        n = (len(pcm) // 160 + 1) // 2
        require(3 <= n <= 1500, "wic1_steps")
        hidden = cache.fetch(folder, pins, i)
        x = np.array(hidden[:n], dtype="<f4", copy=True, order="C")
        x.setflags(write=False)
        yield x


def _state(body):
    require(
        type(body) is bytes
        and len(body) == MODEL_SIZE
        and np.isfinite(np.frombuffer(body, dtype="<f4")).all(),
        "wic1_state",
    )


def restore(torch, body):
    """Strict fixed layout. Never deserialize Python objects."""
    _state(body)
    model = net.build(torch)
    values = np.frombuffer(body, dtype="<f4").copy()
    pos = 0
    with torch.no_grad():
        for layer in (model.project, model.conv, model.attention, model.head):
            for param in (layer.weight, layer.bias):
                end = pos + param.numel()
                param.copy_(torch.from_numpy(values[pos:end]).reshape_as(param))
                pos = end
    require(pos == len(values) and body == net.export(model), "wic1_restore")
    return model.eval()


def _cost(values):
    require(
        type(values) is list
        and len(values) == cache.TEST
        and all(type(t) is int and 0 < t < 2**63 for t in values),
        "wic1_duration",
    )
    times = sorted(values)
    return {f"p{p}_ns": times[(len(times) * p - 1) // 100] for p in (50, 95, 99)} | {
        "total_ns": sum(times),
        "max_ns": times[-1],
    }


def _training(torch, records, body):
    _state(body)
    require(
        type(records) is list
        and len(records) == 2
        and encode(records[0]) == encode(records[1]),
        "wic1_repetitions",
    )
    h = records[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261217)
        origin = sha(net.export(net.build(torch)))
    require(
        type(h) is dict
        and set(h) == {"origin", "final", "epochs"}
        and h["origin"] == origin != h["final"] == sha(body)
        and type(h["epochs"]) is list
        and len(h["epochs"]) == 8,
        "wic1_history",
    )
    for epoch, order in zip(h["epochs"], net._orders(torch), strict=True):
        require(
            type(epoch) is dict
            and set(epoch) == {"order", "loss", "max_grad"}
            and epoch["order"] == sha(encode(order))
            and all(
                type(epoch[k]) is float and math.isfinite(epoch[k]) and epoch[k] >= 0
                for k in ("loss", "max_grad")
            ),
            "wic1_epoch",
        )


def _read(raw):
    require(type(raw) is bytes and len(raw) == cache.TEST * 12, "wic1_scores")
    logits = np.frombuffer(raw, dtype="<f4").reshape(cache.TEST, 3)
    require(np.isfinite(logits).all(), "wic1_finite")
    return logits


def _report(torch, context, test, files, records, fit_ns, elapsed):
    require(
        type(records) is list
        and type(fit_ns) is list
        and len(fit_ns) == 2
        and all(type(t) is int and 0 < t < 2**63 for t in fit_ns)
        and type(elapsed) is dict
        and set(elapsed) == set(DIRECTIONS),
        "wic1_meta",
    )
    require(set(files) == {WEIGHTS, *LOGITS.values()}, "wic1_members")
    _training(torch, records, files[WEIGHTS])
    require(files[LOGITS["forward"]] == files[LOGITS["reverse"]], "wic1_pair")
    logits = _read(files[LOGITS["forward"]])
    return encode(
        dict(
            schema="wic1-v1",
            context=context,
            training=records,
            fit_ns=fit_ns,
            sha256={k: sha(b) for k, b in files.items()},
            elapsed_ns=elapsed,
            cost={k: _cost(elapsed[k]) for k in DIRECTIONS},
            comparison=score.summarize(test.rows, logits),
        )
    )


def _fit(torch, folder, pins, train, test, labels):
    learn = tuple(sequences(folder, pins, train[0], 0))
    models, records, fit_ns = [], [], []
    for i in (1, 2):
        start = time.perf_counter_ns()
        model, history = net.train(
            torch,
            learn,
            labels,
            progress=lambda epoch, i=i: print("wic1", i, epoch, flush=True),
        )
        fit_ns.append(time.perf_counter_ns() - start)
        models.append(model)
        records.append(history)
    del learn
    body = net.export(models[0])
    require(body == net.export(models[1]), "wic1_model")
    _training(torch, records, body)
    # Evaluation states are not materialized until training has completed.
    features = tuple(sequences(folder, pins, test.pcm, cache.LEARN))
    files = {WEIGHTS: body}
    elapsed = {}
    for d, model in zip(DIRECTIONS, models, strict=True):
        logits, elapsed[d] = net.infer(torch, model, features, d == "reverse")
        files[LOGITS[d]] = logits.tobytes()
        require(net.export(model) == body, "wic1_mutation")
    return files, records, fit_ns, elapsed


def _sealed(out, seal):
    stage.private(out, folder=True)
    names = {WEIGHTS, *LOGITS.values()}
    require({p.name for p in out.iterdir()} == {HEADER, *names}, "wic1_archive")
    raw = stage.locked(out / HEADER, seal)
    report = stage.record(raw, "wic1_json")
    require(
        type(report) is dict
        and encode(report) == raw
        and type(report.get("sha256")) is dict
        and set(report["sha256"]) == names
        and all(
            type(pin) is str and re.fullmatch(cache.DIGEST, pin)
            for pin in report["sha256"].values()
        ),
        "wic1_header",
    )
    files = {k: stage.locked(out / k, report["sha256"][k]) for k in names}
    require(stage.locked(out / HEADER, seal) == raw, "wic1_changed")
    return raw, report, files


def run(root, out, verify=None):
    stage.private(root, folder=True)
    require(
        out.parent == root
        and re.fullmatch("wic1-r[1-9][0-9]{0,2}", out.name)
        and (
            (verify is None and not os.path.lexists(out))
            or (type(verify) is str and re.fullmatch(cache.DIGEST, verify))
        ),
        "wic1_destination",
    )
    torch = runtime()
    snapshot = source()
    folder = root / "wla-enc1"
    train, test, bank = cache.from_cache(root, folder, ENCODER, PRODUCER)
    labels = classes(train)
    context = dict(
        source=snapshot,
        producer=PRODUCER,
        encoder=ENCODER,
        learn=cache.TRAIN,
        test=cache.EVAL,
        labels=sha(encode(labels)),
        torch=str(torch.__version__),
        numpy=np.__version__,
        threads=2,
        interop=1,
        deterministic=True,
        seed=20261217,
    )
    if verify is None:
        files, records, fit_ns, elapsed = _fit(
            torch, folder, bank["pins"], train, test, labels
        )
        raw = _report(torch, context, test, files, records, fit_ns, elapsed)
        require(source() == snapshot, "wic1_source")
        stage.store_new(root, out, {HEADER: raw, **files})
        pin = sha(raw)
    else:
        pin = verify
        raw, previous, files = _sealed(out, pin)
        computed = _report(
            torch,
            context,
            test,
            files,
            previous["training"],
            previous["fit_ns"],
            previous["elapsed_ns"],
        )
        require(raw == computed, "wic1_rebuild")
        for _ in sequences(folder, bank["pins"], train[0], 0):
            pass
        data = tuple(sequences(folder, bank["pins"], test.pcm, cache.LEARN))
        logits, _ = net.infer(torch, restore(torch, files[WEIGHTS]), data, False)
        require(logits.tobytes() == files[LOGITS["forward"]], "wic1_replay")
    require(
        source() == snapshot
        and stage.locked(folder / cache.HEADER, ENCODER)
        and _sealed(out, pin)[2] == files,
        "wic1_end",
    )
    return pin


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out, args.verify))
    except (
        Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        RuntimeError,
        OverflowError,
        IndexError,
        AttributeError,
    ):
        print("wic1_invalid", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
