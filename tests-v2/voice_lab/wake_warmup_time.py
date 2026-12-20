"""RW18-B. Compare two CPU wake replay paths on generated signals, without ASR."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from struct import pack

from experiment import ROOT, Invalid, digest, require

SEED = 18121926
KINDS = ("silence", "noise", "modulated")
EDGES = (
    1,
    479,
    480,
    1279,
    1280,
    1281,
    5120,
    12799,
    12800,
    12801,
    20000,
    29440,
    32000,
    83200,
    112000,
    192000,
)
SAMPLES = {
    "signal": (8192, 16000, 24960, 35841, 48000, 66130, 89121, 108800),
    "review": (8192, 16000, 24960, 35841, 48000, 86400, 132801, 187200),
}
BLOCKS = 4
REPLICATES = 3
WORKER = ROOT / "workers/nexa-ml/src"
HERE = Path(__file__).resolve()


def signal(n, kind, seed):
    import numpy as np

    rng = np.random.default_rng(seed)
    if kind == "silence":
        x = np.zeros(n, np.float32)
    elif kind == "noise":
        x = rng.uniform(-0.8, 0.8, n).astype(np.float32)
    else:
        require(kind == "modulated", "rw18_signal")
        phase = 2 * np.pi * np.arange(n) / 16000
        carrier = np.sin(rng.integers(120, 600) * phase + rng.uniform(0, 2 * np.pi))
        x = (carrier * (0.4 + 0.3 * np.sin(5 * phase))).astype(np.float32)
    x.flags.writeable = False
    return x


def _continue():
    return False


@dataclass
class Counter:
    """Only used in the untimed parity pass."""

    session: object
    calls: int = 0

    def run(self, outputs, inputs):
        self.calls += 1
        return self.session.run(outputs, inputs)


def _counted(lane):
    return replace(lane, mel=Counter(lane.mel), embedding=Counter(lane.embedding))


def parity(full, fast):
    import numpy as np

    a, b = _counted(full), _counted(fast)
    counts = dict(
        views=0,
        vectors=0,
        heads=0,
        different_vectors=0,
        different_values=0,
        different_peaks=0,
        different_frames=0,
        max_abs=0.0,
    )
    inputs = hashlib.sha256()
    for i, (n, kind) in enumerate(product(EDGES, KINDS)):
        x = signal(n, kind, SEED + i)
        inputs.update(x)
        for rate in (10, 11, 12):
            with (
                a._features(x, _continue, rate) as u,
                b._features(x, _continue, rate) as v,
            ):
                frames = (40 + (n + 1279) // 1280) * rate // 10
                require(u.shape == v.shape == (frames, 96), "rw18_shape")
                diff = u.view(np.uint32) != v.view(np.uint32)
                counts["views"] += 1
                counts["vectors"] += frames
                counts["different_vectors"] += int(diff.any(axis=1).sum())
                counts["different_values"] += int(diff.sum())
                counts["max_abs"] = max(counts["max_abs"], float(np.max(np.abs(u - v))))
                for head in ("primary", "probe") if rate == 10 else ("primary",):
                    p, j = getattr(a, head).peak(u, _continue, lead=3 * rate)
                    q, k = getattr(b, head).peak(v, _continue, lead=3 * rate)
                    counts["heads"] += 1
                    counts["different_peaks"] += pack("<f", p) != pack("<f", q)
                    counts["different_frames"] += j != k
    clips = len(EDGES) * len(KINDS)
    require(
        a.mel.calls == a.embedding.calls == counts["vectors"]
        and a.mel.calls - b.mel.calls == 96 * clips
        and a.embedding.calls - b.embedding.calls == 69 * clips,
        "rw18_inference_count",
    )
    return dict(
        **counts,
        input_sha256=inputs.hexdigest(),
        full_calls=a.mel.calls + a.embedding.calls,
        fast_calls=b.mel.calls + b.embedding.calls,
        exact=not any(v for k, v in counts.items() if k.startswith("different_")),
    )


def _peak_key(wr, result, n, mode):
    base, rates = result if mode == "review" else (result, None)
    require(wr.valid_base(base, n), "rw18_base")
    key = pack(
        "<fIfI",
        base.primary_peak,
        base.primary_frame,
        base.probe_peak,
        base.probe_frame,
    )
    if mode == "review":
        require(wr.valid_rates(rates, n), "rw18_rates")
        key += pack(
            "<fIfI", rates.peak_11, rates.frame_11, rates.peak_12, rates.frame_12
        )
    return key


def _pair(wr, engines, mode, x, fast_first):
    source = hashlib.sha256(x).digest()
    row = {"fast_first": fast_first}
    keys = []
    for name in ("fast", "full") if fast_first else ("full", "fast"):
        engine = engines[name]
        call = engine.evaluate if mode == "signal" else engine.evaluate_with_rates
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        result = call(x)
        cpu = time.process_time_ns() - cpu
        wall = time.perf_counter_ns() - wall
        require(wall > 0 and cpu > 0, "rw18_clock")
        row[name] = dict(wall=wall, cpu=cpu)
        keys.append(_peak_key(wr, result, len(x), mode))
        require(hashlib.sha256(x).digest() == source, "rw18_mutation")
    return dict(**row, mismatch=keys[0] != keys[1])


def _ms(values):
    ordered = sorted(values)
    return {
        f"p{p}": ordered[(p * len(values) + 99) // 100 - 1] / 1e6 for p in (50, 95, 99)
    }


def _cost(rows, clock):
    full = [r["full"][clock] for r in rows]
    fast = [r["fast"][clock] for r in rows]
    delta = [b - a for a, b in zip(full, fast, strict=True)]
    return dict(
        full_ms=_ms(full),
        fast_ms=_ms(fast),
        paired_delta_ms=_ms(delta),
        full_sum_ms=sum(full) / 1e6,
        fast_sum_ms=sum(fast) / 1e6,
        saved_pct=round(100 * (sum(full) - sum(fast)) / sum(full), 3),
        wins=sum(d < 0 for d in delta),
        ties=delta.count(0),
        losses=sum(d > 0 for d in delta),
    )


def summarize(blocks):
    rows = [row for block in blocks for row in block]
    n = len(rows)
    first = sum(r["fast_first"] for r in rows)
    require(
        n
        and len(blocks) == BLOCKS
        and all(
            len(b) * BLOCKS == n and 2 * sum(r["fast_first"] for r in b) == len(b)
            for b in blocks
        ),
        "rw18_order",
    )
    wall, cpu = (_cost(rows, c) for c in ("wall", "cpu"))
    wins = [
        all(
            sum(r["fast"][c] - r["full"][c] for r in group) < 0 for c in ("cpu", "wall")
        )
        for group in blocks
    ]
    different = sum(r["mismatch"] for r in rows)
    return dict(
        pairs=n,
        fast_first=first,
        different_results=different,
        wall=wall,
        cpu=cpu,
        blocks_faster_on_both=wins,
        passes=not different
        and sum(wins) >= 3
        and all(
            100 * sum(r["fast"][c] for r in rows)
            <= 95 * sum(r["full"][c] for r in rows)
            for c in ("wall", "cpu")
        )
        and wall["fast_ms"]["p95"] <= wall["full_ms"]["p95"],
    )


def plan(mode):
    cases = [
        (n, kind, SEED + 1000 + i)
        for i, (n, kind, _) in enumerate(
            product(SAMPLES[mode], KINDS, range(REPLICATES))
        )
    ]
    random.Random(SEED).shuffle(cases)
    return cases


def timing(wr, engines):
    warm = signal(32768, "noise", SEED + 2000)
    for mode in SAMPLES:
        require(not _pair(wr, engines, mode, warm, False)["mismatch"], "rw18_warmup")
    blocks = {m: [[] for _ in range(BLOCKS)] for m in SAMPLES}
    inputs = hashlib.sha256()
    for block in range(BLOCKS):
        for mode in reversed(SAMPLES) if block % 2 else SAMPLES:
            for i, args in enumerate(plan(mode)):
                x = signal(*args)
                inputs.update(x)
                pair = _pair(wr, engines, mode, x, bool((block + i) % 2))
                blocks[mode][block].append(pair)
    return dict(
        input_sha256=inputs.hexdigest(),
        **{mode: summarize(groups) for mode, groups in blocks.items()},
    )


def run(root):
    require(
        sys.platform == "linux"
        and root.is_absolute()
        and root.parent != root
        and root.is_dir()
        and root.resolve() == root
        and not root.is_relative_to(ROOT),
        "rw18_root",
    )
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    sys.path.insert(0, str(WORKER))
    import numpy as np
    import onnxruntime as ort
    from nexa_ml import wake_replay as wr

    worker = WORKER / "nexa_ml/wake_replay.py"
    require(Path(wr.__file__).resolve() == worker, "rw18_worker")
    library = (
        Path(ort.__file__).parent / "capi" / f"libonnxruntime.so.{ort.__version__}"
    )
    files = (
        HERE,
        HERE.with_name("WAKE_WARMUP_TIME.md"),
        HERE.with_name("experiment.py"),
        HERE.with_name("corpus.py"),
        worker,
        worker.with_name("offline.py"),
        library,
    )
    hashes = {p.name: digest(p) for p in files}
    models = root / "assets/models"
    fast = wr._Models.open(models, _continue)
    require(fast._reuse_warmup, "rw18_profile")
    for session in (fast.mel, fast.embedding, fast.primary.session, fast.probe.session):
        opts = session.get_session_options()
        require(
            opts.intra_op_num_threads == opts.inter_op_num_threads == 1, "rw18_threads"
        )
    loaded_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    full = replace(fast, _reuse_warmup=False)
    checks = parity(full, fast)
    engines = {"full": wr.WakeReplay(models), "fast": wr.WakeReplay(models)}
    engines["full"]._models, engines["fast"]._models = full, fast
    measured = timing(wr, engines)
    require(hashes == {p.name: digest(p) for p in files}, "rw18_drift")
    return dict(
        schema="nexa-rw18-b-v1",
        cli="wake_warmup_time.py LAB_ROOT",
        python=platform.python_version(),
        numpy=np.__version__,
        onnxruntime=ort.__version__,
        system=sys.platform,
        machine=platform.machine(),
        cpu_count=len(os.sched_getaffinity(0)),
        provider="CPUExecutionProvider",
        intra_threads=1,
        inter_threads=1,
        loaded_peak_rss_kib=loaded_rss,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hashes=hashes,
        models=wr._PINS,
        seed=SEED,
        blocks=BLOCKS,
        replicates=REPLICATES,
        kinds=KINDS,
        edge_samples=EDGES,
        timing_samples=SAMPLES,
        parity=checks,
        timing=measured,
        passes=checks["exact"] and all(measured[m]["passes"] for m in SAMPLES),
        production_authorized_by_report=False,
    )


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0].startswith("-"):
        print("rw18_arguments", file=sys.stderr)
        return 2
    try:
        result = run(Path(args[0]))
        print(
            json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    except Invalid as err:
        print(str(err), file=sys.stderr)
        return 1
    except Exception:
        print("rw18_measurement_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
