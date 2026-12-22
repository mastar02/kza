"""CP223. Single-input reuse of Turbo's full encoder in the offline lab.

Measure all eligible LP200 signals from CP216. The base always receives
the original features. No clipping, early exit, alternate decoder vote,
live archive, persistent hidden state or change to household permissions.
Run each mode/order in its own process. Replay verifies on CPU without
loading either of the two models or using a GPU.
"""

import gc
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
import feature_gpu
import feature_pass
from hybrid_run import encode, sha
import read_capacity as cap

edge = cap.edge
ct = edge.reader
reader = cap.cpu.cpu
cost = cap.cpu.cost
bank = cap.bank
MODES = ("cpu", "mixed", "base", "wla2")
REFERENCE = {
    "forward": {
        "base": "c4fbf05d0cf9ab5d2bfc4bdcb011a457b505c00491e095148b9aa7d997c088fb",
        "wla2": "e825397cca5be7c5dc9bd8879b22b895faefd6c098ac00a3c5ad23152a973760",
    },
    "reverse": {
        "base": "dcdc81993f109c536a169e5c477883a913c666e3f3cc189053b3c07c98021151",
        "wla2": "388a8e504929edd83c0f6a53e8e7b33ab777faac0a4c722e3fe7387b6ce7b2b0",
    },
}
CP216 = "79264825d218244ee0184ee6e3ff21a8ecb1f02c"
FLAGS = dict(**cap.FLAGS, synthetic_same_clip_only=True, independent_encoders=False)
_TARGET = "cp223-{}-{}"


def _scope(root):
    """Tie the runner, both weight sets, frozen decoder, inputs and recipes."""
    here = Path(__file__).resolve(strict=True).parent
    runner = here.parents[1]
    fixture = edge.fixture
    git = fixture.git
    files = {
        f.name: f
        for f in map(
            Path,
            (
                __file__,
                feature_gpu.__file__,
                feature_pass.__file__,
                cap.__file__,
                edge.__file__,
                bank.__file__,
                bank.selector.__file__,
                cap.cpu.__file__,
                reader.__file__,
                cost.__file__,
                fixture.__file__,
                edge.scoring.__file__,
                edge.scoring.counts.__file__,
                here / "EDGE_READS.md",
            ),
        )
    }
    doc = here / "FEATURE_BUDGET.md"
    files[doc.name] = doc
    require(
        len(files) == 15
        and all(
            p == p.resolve(strict=True) and p.parent == here for p in files.values()
        )
        and runner != exp.ROOT
        and here == runner / "tests-v2/voice_lab"
        and Path.cwd() == runner
        and Path(git(runner, "rev-parse", "--show-toplevel")) == runner
        and not git(runner, "status", "--porcelain", "--untracked-files=all")
        and not any(root.is_relative_to(p) for p in (exp.ROOT, runner))
        and os.environ.get("PYTHONPATH", "").split(os.pathsep)
        == [str(exp.ROOT / "workers/nexa-ml/src"), str(exp.LAB), str(here)]
        and os.environ.get("HF_HUB_OFFLINE")
        == os.environ.get("TRANSFORMERS_OFFLINE")
        == "1"
        and ct is cap.cpu.ct is fixture.reader
        and ct.reads is reader.reads is bank.ct2_reads
        and ct.factor is reader.factor
        and feature_gpu.__name__ == "feature_gpu"
        and feature_pass.__name__ == "feature_pass",
        "cp223_context",
    )
    stamps = exp.stamps(files)
    weights, meta = ct._scope(root, "vd54", fixture.BASELINES["vd54"], fixture.EXPORTED)
    runner_pin = git(runner, "rev-parse", "HEAD")
    require(
        fixture.journey_identity.revision(runner_pin)
        and meta["source"]["checkout"] == fixture.READER
        and meta["source"]["options"] == ct.reads._WORKER,
        "cp223_reader",
    )
    info = dict(
        runner=runner_pin,
        ct2=meta,
        modules={k: exp.digest(p) for k, p in files.items()},
        grid=edge.GRID,
        cpu_reference_runner=CP216,
        cpu=dict(
            device="cpu",
            device_index=0,
            compute_type=cap.COMPUTE,
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        ),
        gpu=ct.ENGINE,
        protocol=exp.digest(doc),
    )
    return (stamps, weights, bank.snapshot(root)), info


def _reference(root, pcm, grid, info, order):
    rows = {}
    stamps = {}
    for arm, pin in REFERENCE[order].items():
        folder = root / f"cp216-{arm}-4-{order}"
        stamp, raw = bank.replay.ft97._sealed(folder, pin)
        prior = ct.store.record(raw, "cp223_previous")
        source = prior["source"]
        require(
            source["runner"] == CP216
            and source["engine"] == info["cpu"]
            and source["binaries"] == info["ct2"]["binaries"]
            and source["stock"] == info["ct2"]["source"]
            and source["modules"]
            == {
                k: v
                for k, v in info["modules"].items()
                if k
                not in (
                    "feature_budget.py",
                    "feature_pass.py",
                    "feature_gpu.py",
                    "FEATURE_BUDGET.md",
                )
            },
            "cp223_reference",
        )
        header = dict(
            schema=cap.SCHEMA,
            **cap.FLAGS,
            source=source,
            arm=arm,
            threads=4,
            inventory=grid,
            order=order,
        )
        require(cap._receipt(header, pcm, prior["payload"]) == raw, "cp223_previous")
        rows[arm] = prior["payload"]["rows"]
        stamps[arm] = stamp
    return stamps, rows


def _transfer_cpu(view):
    import ctranslate2 as ct2

    require(
        type(view) is ct2.StorageView
        and type(view.shape) is list
        and all(type(x) is int for x in view.shape)
        and view.shape == [1, 1500, 1280]
        and view.device == "cpu"
        and type(view.device_index) is int
        and view.device_index == 0
        and view.dtype == ct2.DataType.float32,
        "cp223_features",
    )
    data = np.asarray(view)
    require(
        data.shape == (1, 1500, 1280)
        and data.dtype == np.float32
        and np.isfinite(data).all(),
        "cp223_features",
    )
    return view


def _cpu_pair(root, pcm, order):
    start = time.perf_counter_ns()
    a = reader.open_model(
        root / "assets/models" / ct.nbest.MODEL, cap.COMPUTE, threads=4
    )
    b = reader.open_model(root / ct.export.OUT / "wla2", cap.COMPUTE, threads=4)
    loaded = time.perf_counter_ns() - start
    offline, slot = reader._context(loading=False)
    base = reader._engine(a, cap.COMPUTE, offline)
    adjusted = reader._engine(b, cap.COMPUTE, offline)
    require(base is not adjusted, "cp223_models")
    primary, candidate, timers = [], [], []
    for key, x in ct.reads._plan(pcm, order):
        (first, second), stats = feature_gpu._one(
            feature_pass.run,
            (a, b),
            (base, adjusted),
            slot,
            key,
            x,
            cpu_transfer=_transfer_cpu,
        )
        require(
            reader._engine(a, cap.COMPUTE, offline) is base
            and reader._engine(b, cap.COMPUTE, offline) is adjusted,
            "cp223_backend",
        )
        primary.append(first)
        candidate.append(second)
        timers.append(stats)
    return dict(
        load_ns=loaded,
        primary=primary,
        candidate=candidate,
        timers=timers,
        telemetry=None,
        rss_kib=cap.cpu._kib(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform
        ),
    )


def _measure(root, pcm, mode, order):
    if mode == "cpu":
        return _cpu_pair(root, pcm, order)
    if mode == "mixed":
        return feature_gpu.acquire(root, pcm, order, feature_pass.run)
    rows, t = ct._acquire(root, pcm, order, mode)
    return dict(rows=rows, telemetry=t)


def _clock(samples):
    points = sorted(samples)
    return {f"p{q}": points[(len(points) * q + 99) // 100 - 1] for q in (50, 95, 99)}


def _score(payload, pcm, mode, order, prior):
    require(type(payload) is dict and len(pcm) == 22, "cp223_size")
    if mode in ("base", "wla2"):
        require(payload.keys() == {"rows", "telemetry"}, "cp223_native")
        ct._check(payload["rows"], payload["telemetry"], pcm, order)
        return dict(
            standalone=cost._times(payload["rows"]),
            vs_cpu=cost._stability(prior[mode], payload["rows"]),
        )
    require(
        payload.keys()
        == {"load_ns", "primary", "candidate", "timers", "telemetry", "rss_kib"}
        and all(
            type(payload[k]) is int and 0 < payload[k] < 2**63
            for k in ("load_ns", "rss_kib")
        ),
        "cp223_pair",
    )
    a = ct.reads.validate(payload["primary"], pcm, order)
    b = ct.reads.validate(payload["candidate"], pcm, order)
    if mode == "mixed":
        feature_gpu.validate_telemetry(payload["telemetry"])
    else:
        require(payload["telemetry"] is None and mode == "cpu", "cp223_telemetry")
    timers = payload["timers"]
    require(type(timers) is list and len(timers) == len(a), "cp223_timers")
    for t, u, v in zip(timers, a, b, strict=True):
        require(
            type(t) is dict
            and t.keys() == {"encode_ns", "transfer_ns", "pair_ns"}
            and all(type(n) is int and 0 < n < 2**63 for n in t.values())
            and 0 < t["encode_ns"] <= u["wall_ns"]
            and t["transfer_ns"] <= v["wall_ns"]
            and t["transfer_ns"] <= t["pair_ns"] - t["encode_ns"]
            and u["wall_ns"] + v["wall_ns"] <= t["pair_ns"],
            "cp223_clock",
        )
    return dict(
        primary=cost._times(a),
        candidate=cost._times(b),
        timed_ns={k: _clock(t[k] for t in timers) for k in timers[0]},
        vs_cpu=dict(
            primary=cost._stability(prior["base"], a),
            candidate=cost._stability(prior["wla2"], b),
        ),
    )


def run(root, mode, order, verify=None):
    require(
        type(mode) is str
        and mode in MODES
        and type(order) is str
        and order in cap.ORDERS,
        "cp223_mode",
    )
    if verify is not None:
        ct.bank._pin(verify)
    if verify is not None or mode == "cpu":
        reader._cpu(cap.COMPUTE)
        require(
            all(
                os.environ.get(k) == "1"
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            ),
            "cp223_threads",
        )
    else:
        ct.factor._environment()
    ct.store.private(root, folder=True)
    sealed = bank.replay.ft97._sealed
    out = root / _TARGET.format(mode, order)
    if verify is None:
        require(not os.path.lexists(out), "cp223_exists")
    state, info = _scope(root)
    groups, all_pcm, grid = bank.inventory(root)
    pcm = cap._eligible(groups, all_pcm, grid)
    marks, prior = _reference(root, pcm, grid, info, order)
    if verify is not None:
        old = sealed(out, verify)
        payload = cap.cpu._field(old[1], "payload")
    else:
        payload = _measure(root, pcm, mode, order)
        gc.collect()
    result = _score(payload, pcm, mode, order, prior)
    raw = encode(
        dict(
            schema="nexa-synthetic-cp223-v1",
            **FLAGS,
            source=info,
            mode=mode,
            order=order,
            inventory=grid,
            references=REFERENCE[order],
            readers={
                "cpu": ["base:cpu", "wla2:cpu"],
                "mixed": ["base:gpu", "wla2:cpu"],
                "base": ["base:gpu"],
                "wla2": ["wla2:gpu"],
            }[mode],
            payload=payload,
            result=result,
        )
    )
    require(
        _scope(root) == (state, info)
        and bank.fingerprint(groups, all_pcm) == grid
        and marks == _reference(root, pcm, grid, info, order)[0],
        "cp223_changed",
    )
    pin = sha(raw)
    if verify is not None:
        require(
            verify == pin and old[1] == raw and old == sealed(out, pin), "cp223_receipt"
        )
    else:
        ct.store.store_new(root, out, {bank.replay.SUMMARY: raw})
        require(sealed(out, pin)[1] == raw, "cp223_written")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=MODES)
    p.add_argument("order", choices=cap.ORDERS)
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        [verify] = args.verify or [None]
        pin = run(args.root, args.mode, args.order, verify)
    except Exception:
        print("cp223_invalid", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
