"""WE2. Compare two locked wake models on prior, synthetic BA15 waves only.

One dedicated offline CPU process. The deterministic part requires bitwise
identity across two orders, including every embedding and every score. The
reported timings exclude embedding generation, checks, hashes and I/O.
"""

import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import addressed_inputs as ai
import addressed_run as ar
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import wake_contrast as frontend
import wake_elastic_bank as data
import wake_elastic_score as scoring
import wake_elastic_training as training

INVENTORY = "3d01b07fd221877e878ce576a63a00be6b7b321edba590264235480b82e27152"
LOCK = "4074c5265645e097ee0ee0b8e008f8f7e8cbc3cf09ab2cb527f7846875ef269d"
TRAINER = "76784884b3385bd1bde25c78c8f7c6cf91f0e519"
REPLAY = "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
FILE = "result.json"


def _timings(times):
    require(
        len(times) > 0 and all(type(t) is int and t > 0 for t in times), "we2_clock"
    )
    seq = sorted(times)
    return dict(
        n=len(seq),
        total=sum(seq),
        **{
            "p" + str(p): seq[math.ceil(len(seq) * p / 100) - 1]
            for p in (50, 95, 99, 100)
        },
    )


def _pcm(root, key, event):
    require(
        key == event["id"] and type(event["frames"]) is int and event["frames"] >= 12,
        "we2_event",
    )
    wav = ai.cache.read(root / ai.BANK, key + ".wav", event["sha256"])
    # addressed_inputs already checked both complete banks, their canonical
    # headers and the binary32 digest of each frame against the native input.
    require(len(wav) == 44 + event["frames"] * 2560, "we2_pcm_length")
    return np.frombuffer(wav, "<i2", offset=44).astype(np.float32) / np.float32(32768)


def _scan(model, vectors, logs):
    n = len(vectors)
    start = perf_counter_ns()
    values = model.scan(vectors)
    elapsed = perf_counter_ns() - start
    last = vectors[-12:]
    start = perf_counter_ns()
    single = model.scan(last)
    isolated = perf_counter_ns() - start
    require(
        values.dtype == single.dtype == np.float64
        and values.shape == (n - 11,)
        and single.shape == (1,)
        and np.isfinite(values).all()
        and values[-1] == single[0],
        "we2_window",
    )
    logs["wave"].append(elapsed)
    logs["one"].append(isolated)
    return values


def _pass(root, current, models, stream, reverse):
    traces = {}
    commitments = {}
    timings = {k: dict(wave=[], one=[]) for k in models}
    audit = []
    order = list(enumerate(current.items()))
    if reverse:
        order.reverse()
    for i, (key, event) in order:
        vectors = stream(_pcm(root, key, event))
        require(
            vectors.dtype == np.float32
            and vectors.shape == (event["frames"], 96)
            and np.isfinite(vectors).all(),
            "we2_embeddings",
        )
        vectors.flags.writeable = False
        if i % 16 == 0:
            # Deterministic sampling independent of scores, labels and order.
            audit.append((vectors, 12 + ((i // 16) * 17) % (len(vectors) - 11)))
        seq = {}
        for name in reversed(training.ARMS) if reverse else training.ARMS:
            seq[name] = _scan(models[name], vectors, timings[name])
        traces[key] = seq
        commitments[key] = dict(
            frames=len(vectors),
            vectors=sha(vectors.astype("<f4", copy=False).tobytes()),
            margins={
                k: sha(s.astype("<f8", copy=False).tobytes()) for k, s in seq.items()
            },
        )
    witnesses = {key: training.audit(m, audit) for key, m in models.items()}
    bench = {
        key: {kind: _timings(samples) for kind, samples in t.items()}
        for key, t in timings.items()
    }
    return (
        traces,
        dict(inputs_and_margins=sha(encode(commitments)), checks=witnesses),
        bench,
    )


def _inputs(root):
    models = training.load(root, INVENTORY, LOCK, TRAINER)
    cases, runs, ctx = ai.load(root, ar.NATIVE, ar._spec(REPLAY))
    require(len(cases) == 1152 and ctx["frames"] == 143349, "we2_population")
    source, paths, pins, stamps = data._inputs(root)
    identity = dict(
        source=source,
        models=pins,
        inventory=INVENTORY,
        trainer=TRAINER,
        fit=LOCK,
        seals=ctx["seals"],
        frames=ctx["frames"],
        scripts={
            k: exp.digest(exp.LAB / k)
            for k in (
                "addressed_inputs.py",
                "addressed_run.py",
                "addressed_probe.py",
                "wake_elastic_score.py",
                "wake_elastic_transfer.py",
            )
        },
    )
    return cases, runs["current"], models, paths, identity, stamps


def _report(root, cases, current, models, paths):
    cuts = {key: model.cut for key, model in models.items()}
    views = {}
    operations = {}
    for name, reverse in (("forward", False), ("reverse", True)):
        margins, audit, bench = _pass(
            root, current, models, frontend.Stream(paths), reverse
        )
        operations[name] = bench
        summary = scoring.summarize(cases, current, margins, cuts)
        views[name] = encode(dict(**audit, summary=summary))
        del margins
    require(views["forward"] == views["reverse"], "we2_order")
    return stage.record(views["forward"], "we2_result"), operations


def run(root: Path):
    cases, current, models, paths, identity, stamps = _inputs(root)
    report, times = _report(root, cases, current, models, paths)
    *_, after, final = _inputs(root)
    require(identity == after and stamps == final, "we2_replaced")
    payload = encode(
        dict(
            schema="we2-transfer-pair-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            identity=identity,
            orders=["forward", "reverse"],
            paired=report,
            cost_ns_without_frontend=times,
        )
    )
    dest = root / "we2-transfer"
    stage.store_new(root, dest, {FILE: payload})
    return sha(stage.locked(dest / FILE, sha(payload)))
