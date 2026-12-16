"""FA1-R. Produce synthetic factorial reads on GPU 0 or audit a sealed bank on CPU."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import re
import resource
import stat
import struct
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import experiment as exp
import nbest
import numpy as np
import phase_repeat_inputs as strict
import recognize
import solo_island as si
import spanish_inputs as sc
from corpus import FRAME, HZ
from experiment import Invalid, require

PROTOCOL = "0484e8e5590b1f8a70cdb0fb1f3bce22e523d8eb"
PLAN = "a9d23909ecbed4e1072bd6c150bb45e8ed97410a5065766b196a1e2606fbe06a"
READERS = "2ddb0151332f5769f217b62bfa26775ce904e93a88693b1c4493cc7d82bd78d1"
VAD = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
SPLITS = ("tune", "guard", "holdout")
COUNTS = dict(tune=(348, 348), guard=(576, 601), holdout=(280, 281))
VERSIONS = {
    **nbest.PINS,
    "numpy": "2.5.5",
    "onnxruntime": "1.32.0",
    "tokenizers": "0.23.3",
    "av": "19.1.0",
    "soundfile": "0.14.0",
    "psutil": "7.2.2",
}
ENV = dict(
    CUDA_VISIBLE_DEVICES="0",
    CUDA_DEVICE_ORDER="PCI_BUS_ID",
    OMP_NUM_THREADS="2",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
CELLS = tuple(f"{i:03b}" for i in range(8))
SCORES = ("compression_ratio", "avg_logprob", "no_speech_prob")
F32 = struct.Struct("<f")
PAD = 4000
LIMIT = 32 * 2**20


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _source():
    src = si.source()
    files = {k: v for k, v in src["runners"].items() if k.endswith(".py")}
    for module in (sc, nbest, strict):
        p = Path(module.__file__).resolve()
        require(p.parent == exp.LAB, "fa1_reader")
        files[p.relative_to(exp.ROOT).as_posix()] = exp.digest(p)
    require(nbest.fingerprint(files) == READERS, "fa1_readers")
    plan = (exp.LAB / "FACTOR_READS.md").read_bytes()
    require(_sha(plan.partition(b"\n## CLI")[0]) == PLAN, "fa1_plan")
    return dict(
        git=src["git"],
        readers=READERS,
        producer=exp.digest(Path(__file__)),
        protocol=PROTOCOL,
        plan=PLAN,
    )


def _packages():
    require(
        {k: metadata.version(k) for k in VERSIONS} == VERSIONS
        and np.__version__ == VERSIONS["numpy"],
        "fa1_version",
    )
    # VAD is a separate packaged ONNX asset, outside SI1's five Turbo files.
    wheel = metadata.distribution("faster-whisper")
    asset = Path(wheel.locate_file("faster_whisper/assets/silero_vad_v6.onnx"))
    pin = exp.digest(asset)
    require(pin == VAD, "fa1_vad_hash")
    return dict(versions=VERSIONS, vad_sha256=pin)


def _context():
    return dict(
        schema="nexa-synthetic-factor-reads-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=_source(),
        packages=_packages(),
        weights=si.TURBO,
        env=ENV,
        decoder=dict(
            model=nbest.MODEL,
            device="cuda:0",
            precision="float16",
            threads=2,
            workers=1,
            language="es",
            beam=5,
            prompt=None,
            rate=HZ,
            pad_samples=PAD,
            axes="pvh",
            hotwords=recognize.HINTS,
        ),
    )


def _environment():
    require(
        sys.platform == "linux" and all(os.environ.get(k) == v for k, v in ENV.items()),
        "fa1_environment",
    )


def _budget(values, loading):
    require(
        type(values) is list
        and len(values) == 3
        and all(type(n) is int for n in values),
        "fa1_telemetry",
    )
    free, temp, busy = values
    require(
        free >= 1350 and 0 <= temp < 79 and 0 <= busy <= 100,
        "fa1_gpu_budget",
    )
    if loading:
        require(free >= 4096 and temp < 77 and busy < 30, "fa1_preflight")


def _sample(loading=False):
    _environment()
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.free,temperature.gpu,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=4,
        stderr=subprocess.DEVNULL,
        text=True,
    ).strip()
    require(re.fullmatch(r"[0-9]+, *[0-9]+, *[0-9]+", raw), "fa1_telemetry")
    values = [int(v) for v in raw.split(",")]
    _budget(values, loading)
    return values


def _worker():
    sys.path.insert(0, str(exp.ROOT / "workers/nexa-ml/src"))
    try:
        from nexa_ml import whisper_slot
    finally:
        sys.path.pop(0)
    require(
        Path(whisper_slot.__file__).resolve() == exp.ROOT / nbest.WORKER, "fa1_worker"
    )
    return whisper_slot


def _model(root):
    slot = _worker()
    slot.assert_offline_effective()
    import faster_whisper as fw

    slot.assert_offline_effective()
    require(
        exp.digest(Path(fw.__file__).parent / "assets/silero_vad_v6.onnx") == VAD,
        "fa1_vad_hash",
    )
    before = _sample(loading=True)
    start = time.perf_counter_ns()
    model = fw.WhisperModel(
        str(root / "assets" / "models" / nbest.MODEL),
        device="cuda",
        device_index=0,
        compute_type="float16",
        cpu_threads=2,
        num_workers=1,
        local_files_only=True,
    )
    elapsed = _elapsed(start)
    engine = model.model
    require(
        engine.device == "cuda"
        and engine.compute_type == "float16"
        and engine.device_index == [0]
        and engine.is_multilingual,
        "fa1_model",
    )
    return model, dict(before=before, load_ms=elapsed, ready=_sample())


def _options(slot, cell):
    return slot.TranscribeOptions(
        language="es",
        beam_size=5,
        vad_filter=cell[1] == "1",
        initial_prompt=None,
        hotwords=recognize.HINTS if cell[2] == "1" else None,
    )


def _elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def _wire(value):
    require(
        type(value) is float
        and math.isfinite(value)
        and abs(value) <= float(np.finfo(np.float32).max),
        "fa1_float",
    )
    return F32.unpack(F32.pack(value))[0]


def _invoke(model, slot, pcm, cell):
    options = _options(slot, cell)
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    result = slot.transcribe_blocking(model, pcm, options, nbest.MODEL)
    cpu_ms = (time.process_time_ns() - cpu) / 1e6
    times = dict(wall_ms=_elapsed(start), cpu_ms=cpu_ms, worker_ms=result.latency_ms)
    require(result.model_id == nbest.MODEL, "fa1_engine")
    scores = {key: _wire(getattr(result, key)) for key in SCORES}
    return dict(text=result.text, **scores), times


def _order(i):
    return [CELLS[(j + i) % 8] for j in (0, 1, 7, 2, 6, 3, 5, 4)]


def _inputs(root, split):
    cases, cuts, pins = sc.load(root, split)
    require(
        list(cases) == list(cuts)
        and (len(cases), sum(map(len, cuts.values()))) == COUNTS[split],
        "fa1_count",
    )
    return cases, cuts, pins


def _views(cut, index):
    require(
        type(cut.pcm) is bytes
        and len(cut.pcm) == 2 * (cut.end - cut.start)
        and 0 < len(cut.pcm) <= 87 * FRAME * 2
        and len(cut.pcm) % (2 * FRAME) == 0,
        "fa1_pcm",
    )
    original = np.frombuffer(cut.pcm, dtype="<i2").astype("<f4") / np.float32(32768)
    pair = (original, np.pad(original, PAD))
    for pcm in pair:
        require(pcm.dtype == "<f4" and pcm.flags.c_contiguous, "fa1_format")
        pcm.flags.writeable = False
    recipe = dict(
        start=cut.start,
        end=cut.end,
        order=_order(index),
        f32le_sha256=list(map(_sha, pair)),
    )
    return recipe, pair


def _capture(model, cuts, loading):
    slot = _worker()
    zero = np.zeros(HZ, dtype="<f4")
    pre = _sample()
    warm = time.perf_counter_ns()
    for cell in ("000", "111"):
        _invoke(model, slot, zero, cell)
    warm_ms = _elapsed(warm)
    checks = [_sample()]
    memory = [recognize.gpu_mib()]
    rows = []
    index = calls = 0
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    for key, group in cuts.items():
        clips = []
        rows.append(dict(id=key, clips=clips))
        for cut in group:
            spec, pair = _views(cut, index)
            reads, timings = {}, {}
            for cell in spec["order"]:
                pcm = pair[int(cell[0])]
                reads[cell], timings[cell] = _invoke(model, slot, pcm, cell)
                require(_sha(pcm) == spec["f32le_sha256"][int(cell[0])], "fa1_mutation")
                calls += 1
                if calls % 20 == 0:
                    checks.append(_sample())
                    memory.append(recognize.gpu_mib())
            clips.append(dict(spec=spec, reads=reads, timings=timings))
            index += 1
    elapsed, cpu_ms = _elapsed(start), (time.process_time_ns() - cpu) / 1e6
    checks.append(_sample())
    memory.append(recognize.gpu_mib())
    cost = dict(
        loading=loading,
        before_warmup=pre,
        warmup_ms=warm_ms,
        elapsed_ms=elapsed,
        cpu_ms=cpu_ms,
        calls=calls,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_samples=checks,
        process_gpu_mib=memory,
    )
    return rows, cost


def _duration(v):
    return type(v) is float and math.isfinite(v) and v >= 0


def _cost(cost, calls, wall, cpu):
    require(
        type(cost) is dict
        and set(cost)
        == {
            "loading",
            "before_warmup",
            "warmup_ms",
            "elapsed_ms",
            "cpu_ms",
            "calls",
            "peak_rss_kib",
            "gpu_samples",
            "process_gpu_mib",
        }
        and type(cost["calls"]) is int
        and cost["calls"] == calls
        and type(cost["peak_rss_kib"]) is int
        and cost["peak_rss_kib"] > 0
        and all(_duration(cost[k]) for k in ("warmup_ms", "elapsed_ms", "cpu_ms"))
        and cost["elapsed_ms"] + 1e-3 >= wall
        and cost["cpu_ms"] + 1e-3 >= cpu,
        "fa1_cost",
    )
    if (loading := cost["loading"]) is not None:
        require(
            type(loading) is dict
            and set(loading) == {"before", "load_ms", "ready"}
            and _duration(loading["load_ms"]),
            "fa1_loading",
        )
        _budget(loading["before"], True)
        _budget(loading["ready"], False)
    checks, memory = cost["gpu_samples"], cost["process_gpu_mib"]
    require(
        type(checks) is type(memory) is list
        and len(checks) == len(memory) == 2 + calls // 20
        and all(m is None or type(m) is int and m >= 0 for m in memory),
        "fa1_samples",
    )
    _budget(cost["before_warmup"], False)
    for values in checks:
        _budget(values, False)


def _cell(item, times):
    require(
        type(item) is dict
        and set(item) == {"text", *SCORES}
        and type(item["text"]) is str
        and all(_wire(item[k]) == item[k] for k in SCORES),
        "fa1_read",
    )
    item["text"].encode("utf-8")
    require(
        type(times) is dict
        and set(times) == {"wall_ms", "cpu_ms", "worker_ms"}
        and _duration(times["wall_ms"])
        and _duration(times["cpu_ms"])
        and type(times["worker_ms"]) is int
        and 0 <= times["worker_ms"] <= times["wall_ms"] + 1e-3,
        "fa1_timing",
    )


def _validate(rows, cuts, cost):
    require(type(rows) is list and len(rows) == len(cuts), "fa1_rows")
    observations, timings = {}, {}
    index = 0
    wall = cpu = 0.0
    for row, (key, group) in zip(rows, cuts.items(), strict=True):
        require(
            type(row) is dict
            and set(row) == {"id", "clips"}
            and row["id"] == key
            and type(row["clips"]) is list
            and len(row["clips"]) == len(group),
            "fa1_wave",
        )
        observations[key], timings[key] = [], []
        for clip, cut in zip(row["clips"], group, strict=True):
            spec, _ = _views(cut, index)
            require(
                type(clip) is dict
                and set(clip) == {"spec", "reads", "timings"}
                and si.encoded(clip["spec"]) == si.encoded(spec)
                and all(
                    type(clip[k]) is dict and set(clip[k]) == set(CELLS)
                    for k in ("reads", "timings")
                ),
                "fa1_cut",
            )
            reads, times = clip["reads"], clip["timings"]
            for cell in CELLS:
                _cell(reads[cell], times[cell])
                wall += times[cell]["wall_ms"]
                cpu += times[cell]["cpu_ms"]
            observations[key].append(reads)
            timings[key].append(times)
            index += 1
    _cost(cost, 8 * index, wall, cpu)
    return observations, timings


def _paths(root, out):
    require(
        isinstance(root, Path)
        and isinstance(out, Path)
        and root.is_absolute()
        and root.is_dir()
        and out.parent == root
        and re.fullmatch("fa1-[a-z0-9][a-z0-9-]*", out.name)
        and exp.outside(root) == root
        and exp.outside(out) == out,
        "fa1_path",
    )


def _inventory(out):
    require(
        out.is_dir()
        and not out.is_symlink()
        and stat.S_IMODE(out.stat().st_mode) == 0o700,
        "fa1_directory",
    )
    entries = list(out.iterdir())
    known = SPLITS[: len(entries)]
    require(
        {p.name for p in entries} == {s + ".json" for s in known}
        and all(
            not p.is_symlink()
            and p.is_file()
            and p.stat().st_nlink == 1
            and stat.S_IMODE(p.stat().st_mode) == 0o600
            and 0 < p.stat().st_size <= LIMIT
            for p in entries
        ),
        "fa1_inventory",
    )
    return known


def _read(path, seal):
    require(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal), "fa1_seal")
    before = exp.stamps({0: path})
    with open(
        path,
        "rb",
        opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK),
    ) as stream:
        data = stream.read(LIMIT + 1)
    require(
        len(data) <= LIMIT and _sha(data) == seal and exp.stamps({0: path}) == before,
        "fa1_digest",
    )
    record = strict.parse(data)
    require(
        si.encoded(record) == data and set(record) == {"meta", "rows"}, "fa1_canonical"
    )
    return record["meta"], record["rows"]


def _restore(root, out, split, seal, context, *, resume):
    require(type(split) is str and split in _inventory(out), "fa1_split")
    meta, rows = _read(out / (split + ".json"), seal)
    cases, cuts, pins = _inputs(root, split)
    expected = dict(**context, split=split, inputs=pins)
    # A later evaluator can be added in a new commit. All producer and reader
    # fingerprints still have to match. Resuming also requires the same HEAD.
    if not resume:
        git = meta["source"]["git"]
        require(type(git) is str and re.fullmatch("[0-9a-f]{40}", git), "fa1_git")
        expected["source"] = dict(context["source"], git=git)
    require(
        si.encoded(meta) == si.encoded(dict(**expected, cost=meta["cost"])), "fa1_meta"
    )
    require(split != SPLITS[0] or meta["cost"]["loading"] is not None, "fa1_first_load")
    observations, timings = _validate(rows, cuts, meta["cost"])
    return cases, observations, dict(**meta, timings=timings)


def load(root: Path, out: Path, split: str, seal: str) -> tuple[dict, dict, dict]:
    """Regenerate SI1 inputs and audit one external digest without a GPU."""
    try:
        _paths(root, out)
        context = _context()
        si.weights(root)
        return _restore(root, out, split, seal, context, resume=False)
    except Invalid:
        raise
    except Exception:
        raise Invalid("fa1_load") from None


def _publish(path, record):
    data = si.encoded(record)
    require(len(data) <= LIMIT, "fa1_size")
    # Link the fsynced file into the bank exactly once. The private staging
    # file is outside the result directory and cannot become a resume point.
    with tempfile.NamedTemporaryFile(dir=path.parent.parent, prefix=".fa1-") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    require(exp.digest(path) == _sha(data), "fa1_publication")
    return _sha(data)


def _produce(root, out, prefix):
    prior = _inventory(out)
    require(len(prior) == len(prefix) < len(SPLITS), "fa1_prefix")
    context, stamps = _context(), si.weights(root)
    seals = dict(zip(prior, prefix, strict=True))
    for split, seal in seals.items():
        _restore(root, out, split, seal, context, resume=True)

    model = None
    for split in SPLITS[len(prior) :]:
        _, cuts, pins = _inputs(root, split)
        loading = None
        if model is None:
            model, loading = _model(root)
        rows, cost = _capture(model, cuts, loading)
        _, fresh, after = _inputs(root, split)
        require(
            pins == after
            and si.weights(root) == stamps
            and _context() == context
            and _inventory(out) == tuple(seals)
            and all(exp.digest(out / (s + ".json")) == pin for s, pin in seals.items()),
            "fa1_drift",
        )
        _validate(rows, fresh, cost)
        meta = dict(**context, split=split, inputs=pins, cost=cost)
        seals[split] = _publish(out / (split + ".json"), dict(meta=meta, rows=rows))
        print(split, seals[split], flush=True)
    return seals


def run(root: Path, out: Path, *, resume: list[str] | None = None) -> dict[str, str]:
    """Produce all banks. Resume only after authenticating a complete prefix."""
    _paths(root, out)
    _environment()
    if resume is None:
        require(not out.exists(), "fa1_exists")
        out.mkdir(mode=0o700)
    else:
        require(type(resume) is list and out.is_dir(), "fa1_resume")
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _produce(root, out, resume or [])
    finally:
        os.close(fd)


def main(argv=None):
    """Publish only bank names and digests, or fixed errors, to the terminal."""
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("run", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("split", nargs="?", choices=SPLITS)
    parser.add_argument("seal", nargs="?")
    parser.add_argument("--resume", nargs="*")
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            require(args.split is None and args.seal is None, "fa1_arguments")
            run(args.root, args.out, resume=args.resume)
        else:
            require(args.resume is None and args.seal is not None, "fa1_arguments")
            load(args.root, args.out, args.split, args.seal)
            print("verified", args.split, args.seal)
    except Invalid as error:
        code = str(error)
        print(
            code if re.fullmatch("fa1_[a-z_]+", code) else "fa1_invalid",
            file=sys.stderr,
        )
        return 1
    except (Exception, KeyboardInterrupt):
        print("fa1_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
