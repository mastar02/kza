"""WLA5. One immutable char-CTC matrix per synthetic WLA3 interval."""

import json
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from fresh_bank import publish
import granite_inputs as gr
from hybrid_run import encode, sha
import initial_ctc as ctc
from nbest import fingerprint
import phase_repeat_inputs as inventory
import profile_stage as stage
import rival_ctc_paths as paths
from spanish_adapter import stats
import whisper_lateral_inputs as inputs

ANALYSIS = "851ce79a082b3d44c1ff298d71a9d1311a9e8c25"
CATALOG = "wla3-ba15.json"
FOLDER = "wla5-ctc1"
INDEX = "index.json"
DATA = "logits.f32le"
SAMPLES = 22158 * 1280
ORDERS = ("forward", "reverse")
THREADS = 2


def _source():
    prior = gr.source()
    lab = Path(inputs.__file__).resolve().parent
    here = Path(__file__).resolve()
    readers = (ctc, paths, stage, inventory)
    require(
        prior["analysis"] == ANALYSIS
        and lab == Path(gr.__file__).resolve().parent
        and inputs.gr is gr
        and paths.ctc is ctc
        and all(Path(m.__file__).resolve().parent == exp.LAB for m in readers)
        and here.parent not in (lab, exp.LAB),
        "wla5_sources",
    )
    files = [Path(m.__file__) for m in (*readers, inputs)] + [here]
    return dict(prior=prior, files={p.name: exp.digest(p) for p in files})


def _assets(root):
    files = {k: root / "assets" / "char" / k for k in ctc.PINS["char"]}
    for p in files.values():
        require(exp.outside(p) == p and p.is_file(), "wla5_path")
    before = exp.stamps(files)
    require(
        {k: exp.digest(p) for k, p in files.items()} == ctc.PINS["char"]
        and fingerprint(
            inventory.checked(files["vocab.json"], ctc.PINS["char"]["vocab.json"])
        )
        == fingerprint(paths.VOCAB)
        and exp.stamps(files) == before,
        "wla5_model",
    )
    return files, before


def _catalog(root):
    stage.private(root, folder=True)
    raw = stage.locked(root / CATALOG, gr.INTERVALS)
    rows = json.loads(raw)
    keys = [row[3] for row in rows]
    sizes = [b - a for _, a, b, _ in rows]
    require(
        raw == encode(rows)
        and len(keys) == len(set(keys)) == gr.COUNT
        and sum(sizes) == SAMPLES
        and all(n > 0 and n % gr.cpu.STEP == 0 for n in sizes),
        "wla5_catalog",
    )
    return raw, keys, sizes


def _layout(sizes):
    # Concatenated in catalog order, with no padding between matrices.
    return [(ctc.steps(n), paths.WIDTH) for n in sizes]


def _identity(keys, sizes):
    return dict(
        schema="wla5-char-ctc-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=_source(),
        catalog_sha256=gr.INTERVALS,
        keys_sha256=sha(encode(keys)),
        char=ctc.PINS["char"],
        dtype="<f4",
        shapes=_layout(sizes),
    )


def _clock():
    return time.perf_counter_ns(), time.process_time_ns()


def _elapsed(start):
    wall, cpu = _clock()
    return wall - start[0], cpu - start[1]


def _pass(order, files, pcm, keys, sizes, matrices):
    meta = {}
    start = _clock()
    engine = ctc.Engine("char", files, THREADS, meta)
    load_wall, load_cpu = _elapsed(start)
    calls = []
    slots = range(len(keys))
    for i in slots if order == "forward" else reversed(slots):
        signal = pcm[i]
        tick = _clock()
        y = paths.infer(engine, signal)
        wall, cpu = _elapsed(tick)
        require(
            sha(signal) == keys[i]
            and type(y) is np.ndarray
            and y.dtype == np.dtype("<f4")
            and y.shape == (ctc.steps(sizes[i]), paths.WIDTH)
            and np.isfinite(y).all(),
            "wla5_inference",
        )
        raw = y.tobytes()
        if order == "forward":
            matrices.append(raw)
        else:
            require(raw == matrices[i], "wla5_parity")
        calls.append([i, keys[i], sha(raw), wall, cpu])
    wall, cpu = _elapsed(start)
    # Process high-water mark at this point, including preceding work.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        runtime=meta["runtime"],
        calls=calls,
        resources=dict(
            wall_ns=wall,
            cpu_ns=cpu,
            load_wall_ns=load_wall,
            load_cpu_ns=load_cpu,
            peak_rss_kib=peak // 1024 if sys.platform == "darwin" else peak,
        ),
    )


def _positive(value):
    return type(value) is int and 0 < value < 1 << 63


def _metrics(order, run, keys, pins):
    require(
        type(run) is dict and set(run) == {"runtime", "calls", "resources"}, "wla5_run"
    )
    runtime = run["runtime"]
    require(
        type(runtime) is dict
        and set(runtime)
        == {"numpy", "onnxruntime", "provider", "threads", "python", "arch"}
        and type(runtime["threads"]) is int
        and runtime["threads"] == THREADS
        and runtime["provider"] == "CPUExecutionProvider"
        and all(type(v) is str and v for k, v in runtime.items() if k != "threads"),
        "wla5_runtime",
    )
    calls, cost = run["calls"], run["resources"]
    require(
        type(cost) is dict
        and set(cost)
        == {"wall_ns", "cpu_ns", "load_wall_ns", "load_cpu_ns", "peak_rss_kib"}
        and all(_positive(v) for v in cost.values())
        and type(calls) is list
        and len(calls) == len(keys),
        "wla5_measurements",
    )
    for j, row in enumerate(calls):
        i = j if order == "forward" else len(keys) - j - 1
        require(
            type(row) is list
            and len(row) == 5
            and type(row[0]) is int
            and row[:3] == [i, keys[i], pins[i]]
            and _positive(row[3])
            and _positive(row[4]),
            "wla5_call",
        )
    wall = stats([r[3] for r in calls])
    cpu = stats([r[4] for r in calls])
    require(
        cost["wall_ns"] >= cost["load_wall_ns"] + wall["total_ns"]
        and cost["cpu_ns"] >= cost["load_cpu_ns"] + cpu["total_ns"],
        "wla5_duration",
    )
    return dict(**cost, infer_wall=wall, infer_cpu=cpu)


def _inspect(folder, pin, keys, sizes, identity):
    require(type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin), "wla5_pin")
    node = stage.private(folder, folder=True)
    files = {k: folder / k for k in (INDEX, DATA)}
    require(set(folder.iterdir()) == set(files.values()), "wla5_files")
    before = exp.stamps(files)
    raw = stage.locked(files[INDEX], pin)
    obj = stage.record(raw, "wla5_json")
    require(
        encode(obj) == raw
        and set(obj) == {"identity", "logits_sha256", *ORDERS}
        and type(obj["logits_sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", obj["logits_sha256"])
        and encode(obj["identity"]) == encode(identity),
        "wla5_identity",
    )
    data = stage.locked(files[DATA], obj["logits_sha256"])
    shapes = _layout(sizes)
    require(len(data) == sum(n * width * 4 for n, width in shapes), "wla5_size")
    logits, offset = [], 0
    for n, width in shapes:
        matrix = np.frombuffer(data, "<f4", n * width, offset).reshape(n, width)
        require(np.isfinite(matrix).all(), "wla5_logits")
        logits.append(matrix)
        offset += matrix.nbytes
    pins = list(map(sha, logits))
    costs = {k: _metrics(k, obj[k], keys, pins) for k in ORDERS}
    require(
        obj["forward"]["runtime"] == obj["reverse"]["runtime"]
        and costs["forward"]["peak_rss_kib"] <= costs["reverse"]["peak_rss_kib"],
        "wla5_replica",
    )
    require(
        os.path.samestat(node, stage.private(folder, folder=True))
        and set(folder.iterdir()) == set(files.values())
        and before == exp.stamps(files)
        and stage.locked(files[INDEX], pin) == raw,
        "wla5_changed",
    )
    metrics = dict(
        logits_sha256=obj["logits_sha256"],
        keys_sha256=identity["keys_sha256"],
        samples=sum(sizes),
        frames=sum(n for n, _ in shapes),
        runtime=obj["forward"]["runtime"],
        **costs,
    )
    return keys, logits, metrics


def collect(root: Path) -> str:
    """Run independent CPU sessions. Seal the timing receipt and one ordered blob."""
    raw, keys, sizes = _catalog(root)
    identity = _identity(keys, sizes)
    with stage.pending(root, root / FOLDER) as tmp:
        # WN13-A import order. GR5 authenticates both BA15 replicas. Rebuild
        # WLA3's exact first-occurrence order without opening its training sets.
        bank = gr.inventory(root)
        require(
            inputs.catalog(bank) == raw
            and list(bank.keys) == keys
            and len(bank.pcm) == len(keys),
            "wla5_bank",
        )
        for signal, key, n in zip(bank.pcm, keys, sizes, strict=True):
            require(
                type(signal) is np.ndarray
                and signal.dtype == np.dtype("<f4")
                and signal.shape == (n,)
                and signal.flags.c_contiguous
                and sha(signal) == key
                and np.isfinite(signal).all(),
                "wla5_pcm",
            )
            signal.flags.writeable = False
        files, stamps = _assets(root)
        matrices = []
        runs = {k: _pass(k, files, bank.pcm, keys, sizes, matrices) for k in ORDERS}
        blob = b"".join(matrices)
        receipt = encode(dict(identity=identity, logits_sha256=sha(blob), **runs))
        pin = sha(receipt)
        publish(tmp / DATA, blob)
        publish(tmp / INDEX, receipt)
        require(
            (files, stamps) == _assets(root)
            and _catalog(root)[0] == raw
            and encode(_identity(keys, sizes)) == encode(identity),
            "wla5_drift",
        )
        _inspect(tmp, pin, keys, sizes, identity)
    return pin


def verified(root: Path, pin: str) -> tuple[list[str], list[np.ndarray], dict]:
    """Read-only matrices in catalog order. No model files or ONNX Runtime needed."""
    raw, keys, sizes = _catalog(root)
    result = _inspect(root / FOLDER, pin, keys, sizes, _identity(keys, sizes))
    require(_catalog(root)[0] == raw, "wla5_catalog_changed")
    return result
