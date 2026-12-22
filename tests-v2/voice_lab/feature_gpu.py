"""CP223-G. One offline synthetic traversal, with a single CT2 transfer per cut.

The launcher pins both checkpoints via ct2_run._scope and reserves CUDA 0.
Here both models stay loaded for the whole traversal. The four CPU threads
belong to WLA2, not Turbo. Timers and rows follow the requested order.
External telemetry is sampled outside the pair and model loading clocks.
"""

import resource
import time

import numpy as np

import ct2_reads as reads
import ct2_run as run
from experiment import Invalid, require
import factor_reads as factor
import resume_cpu as cpu


def validate_telemetry(t):
    """Apply the same preflight and in-use GPU budgets on receipt verification."""
    require(
        type(t) is dict
        and t.keys() == {"before", "ready", "after"}
        and all(type(k) is str for k in t),
        "cp223_telemetry",
    )
    for stage in ("before", "ready", "after"):
        factor._budget(t[stage], loading=stage == "before")


def _transfer(view):
    import ctranslate2 as ct

    def check(value, device, dtype):
        require(
            type(value) is ct.StorageView
            and type(value.shape) is list
            and value.shape == [1, 1500, 1280]
            and all(type(n) is int for n in value.shape)
            and value.device == device
            and type(value.device_index) is int
            and value.device_index == 0
            and value.dtype == dtype,
            "cp223_view",
        )

    check(view, "cuda", ct.DataType.float16)
    host = view.to_device(ct.Device.cpu)
    check(host, "cpu", ct.DataType.float16)
    memory = host.to(ct.DataType.float32)
    check(memory, "cpu", ct.DataType.float32)
    # FP16 -> FP32 is exact. Check on the host after the single device copy.
    values = np.asarray(memory)
    require(
        values.shape == (1, 1500, 1280)
        and values.dtype == np.float32
        and np.isfinite(values).all(),
        "cp223_features",
    )
    return memory


def _engine(model, gpu):
    engine = reads._engine(model) if gpu else model.model
    require(
        (gpu or (engine.device == "cpu" and engine.compute_type == "int8_float32"))
        and type(engine.device_index) is list
        and engine.device_index == [0]
        and type(engine.device_index[0]) is int
        and engine.is_multilingual is True
        and engine.model_is_loaded is True
        and type(engine.num_workers) is type(engine.n_mels) is int
        and engine.num_workers == 1
        and engine.n_mels == 128,
        "cp223_engine",
    )
    return engine


def _open(stock, adapted):
    # The original CPU-only loader rightly rejects visible CUDA. Use a
    # separate constructor here, retaining the offline worker and A decoder.
    primary = run._open(stock)
    offline, slot = cpu._context(loading=False)
    offline.reject_remote_source(str(adapted))
    import faster_whisper as fw

    factor._environment()
    offline.assert_offline_effective()
    candidate = fw.WhisperModel(
        str(adapted),
        device="cpu",
        device_index=0,
        compute_type="int8_float32",
        cpu_threads=4,
        num_workers=1,
        local_files_only=True,
    )
    return primary, candidate, offline, slot


def _positive(value):
    return type(value) is int and 0 < value < 2**63


def _one(pair, models, engines, slot, key, x, *, cpu_transfer=None):
    # The pair uses local copies of the wrappers, sharing the same backends.
    rows = []
    attempts = transfers = 0
    transferred = False

    def transfer(view):
        nonlocal transfers, transferred
        transfers += 1
        require(transfers == 1, "cp223_transfer")
        result = (_transfer if cpu_transfer is None else cpu_transfer)(view)
        transferred = True
        return result

    def read(model, pcm):
        # Count attempted calls, including ones the pair might catch.
        nonlocal attempts
        i = attempts
        attempts += 1
        gpu = i == 0 and cpu_transfer is None
        require(
            i == len(rows) < 2 and pcm is x and _engine(model, gpu) is engines[i],
            "cp223_binding",
        )
        decode = reads._decoder(model) if gpu else cpu._decoder(model, slot)
        result = decode(pcm)
        rows.append(result.copy())
        return result

    a, b, stats = pair(*models, read, x, transfer=transfer)
    require(
        transfers == 1
        and transferred
        and attempts == 2
        and type(a) is type(b) is dict
        and rows == [a, b],
        "cp223_pair",
    )
    require(
        type(stats) is dict
        and stats.keys() == {"encode_ns", "transfer_ns", "pair_ns"}
        and all(type(k) is str and _positive(v) for k, v in stats.items())
        and stats["encode_ns"] + stats["transfer_ns"] <= stats["pair_ns"],
        "cp223_timers",
    )
    bound = [dict(key=key, samples=x.size, **r) for r in (a, b)]
    for row in bound:
        reads._check(row, key, x)
    return bound, stats.copy()


def _weights(paths):
    # The caller authenticates the bytes. Recheck the actual flat inventories
    # across loading and acquisition without timing a hash of the checkpoints.
    states = []
    for path in paths:
        cpu._directory(path)
        state = run.bank._snapshot(path)
        require(state[1].keys() == run.export.STOCK.keys(), "cp223_files")
        states.append(state)
    return states


def _acquire(root, pcm, order, pair):
    plan = reads._plan(pcm, order)
    require(
        len(plan) == 22 <= run.BLOCK and all(5120 <= x.size <= 64000 for _, x in plan),
        "cp223_grid",
    )
    paths = root / "assets/models" / run.nbest.MODEL, root / run.export.OUT / "wla2"
    stamps = _weights(paths)
    factor._environment()
    factor._worker()
    telemetry = dict(before=factor._sample(loading=True))
    started = time.perf_counter_ns()
    primary, candidate, offline, slot = _open(*paths)
    load_ns = time.perf_counter_ns() - started
    models = primary, candidate

    def checked():
        factor._environment()
        offline.assert_offline_effective()
        return _engine(primary, True), _engine(candidate, False)

    engines = checked()
    require(_positive(load_ns) and _weights(paths) == stamps, "cp223_load")
    telemetry["ready"] = factor._sample()
    left, right, timers = [], [], []
    for key, x in plan:
        require(pcm.get(key) is x, "cp223_input")
        reads._signal(key, x)
        (a, b), stats = _one(pair, models, engines, slot, key, x)
        reads._signal(key, x)
        require(
            all(e is old for e, old in zip(checked(), engines, strict=True)),
            "cp223_changed",
        )
        left.append(a)
        right.append(b)
        timers.append(stats)
    telemetry["after"] = factor._sample()
    validate_telemetry(telemetry)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(
        _positive(peak)
        and _weights(paths) == stamps
        and all(pcm.get(k) is x for k, x in plan),
        "cp223_changed",
    )
    return dict(
        primary=reads.validate(left, pcm, order),
        candidate=reads.validate(right, pcm, order),
        timers=timers,
        load_ns=load_ns,
        rss_kib=peak,
        telemetry=telemetry,
    )


def acquire(root, pcm, order, pair):
    """Return two complete WT102 tapes or a single opaque failure."""
    try:
        return _acquire(root, pcm, order, pair)
    except Exception:
        pass
    raise Invalid("cp223_acquire") from None
