"""WLA6. Freeze unpadded first intervals once, with a pinned synthetic inventory."""

import os
from pathlib import Path
import re
import resource
import shutil
import time

import experiment as exp
from experiment import require
import factor_reads as gpu
from fresh_bank import publish
from hybrid_run import encode, sha
import profile_stage as stage
import transfer_project as project
import whisper_cache as cache
import whisper_edges_inputs as inputs
from whisper_lateral_run import _times

PLAN = "5e23020fd4911dd26dae749baaa3b228b3d9c0b2367b70c0e800bf39c68b8c63"
ORDER = "afaf13b1e969c0f09708a26766f3be15ba1a9cbc03e4d075bf9cd7e277d9249d"
LAYOUT = "301cb187d15be437de0f9eab1b10cf84dda64830bce211b9bbb1c2b1398ed639"
OVERLAP = "6186f85142c724156c8b9e56bf06d6600531d39553e5413a8605c3e24f5c1f29"
N = 3388
ASSETS = "wla6-enc1"


def _catalog(pcm, layout, overlap):
    keys = list(pcm)
    scheduled = dict.fromkeys(
        row[v]["key"]
        for name in ("ba1", "vd54")
        for row in layout[name]
        for v in inputs.VIEWS
        if row[v] is not None
    )
    require(
        list(scheduled) == keys
        and len(keys) == N
        and sha(encode(keys)) == ORDER
        and sha(encode(layout)) == LAYOUT
        and sha(encode(overlap)) == OVERLAP,
        "wla6_inventory",
    )
    for key, signal in pcm.items():
        require(not signal.flags.writeable and sha(signal) == key, "wla6_signal")
    return keys


def _source():
    require(
        exp.digest(exp.LAB / "WHISPER_EDGES.md") == PLAN
        and all(
            Path(m.__file__).resolve().parent == exp.LAB
            for m in (exp, gpu, stage, project, cache, inputs)
        ),
        "wla6_protocol",
    )
    return project._source()


def _restore(root):
    source = _source()
    pcm, layout, overlap = inputs.load(root)
    keys = _catalog(pcm, layout, overlap)
    require(source == _source(), "wla6_source")
    expected = dict(
        schema="wla6-encoder-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        plan=PLAN,
        order=ORDER,
        layout=LAYOUT,
        overlap=overlap,
        unique=N,
        size=cache.SIZE,
        shape=cache.SHAPE,
        dtype="<f2",
        weights=gpu.si.TURBO,
        packages=gpu._packages(),
        source=source,
    )
    return list(pcm.values()), keys, expected


def _check(obj, expected):
    fields = ("load", "samples", "pins", "latency_ns", "resources")
    require(
        type(obj) is dict
        and set(obj) == set(expected).union(fields)
        and encode({k: obj[k] for k in expected}) == encode(expected),
        "wla6_metadata",
    )
    load, samples, pins, times, cost = (obj[k] for k in fields)
    # Identical features can arise from distinct input bytes. Bind each
    # position to its own digest and check every file, including duplicates.
    require(
        type(load) is dict
        and set(load) == {"before", "ready", "load_ms"}
        and type(load["load_ms"]) in (int, float)
        and 0 < load["load_ms"] < 600000
        and type(samples) is list
        and all(type(r) is list and len(r) == 2 and type(r[0]) is int for r in samples)
        and [r[0] for r in samples] == list(range(0, N, 10)) + [N]
        and type(pins) is list
        and len(pins) == N
        and all(type(p) is str and re.fullmatch(cache.DIGEST, p) for p in pins)
        and type(times) is list
        and len(times) == N
        and all(type(t) is int and t > 0 for t in times)
        and _times(cost)["wall_ns"] >= sum(times),
        "wla6_encoder",
    )
    gpu._budget(load["before"], True)
    gpu._budget(load["ready"], False)
    for _, value in samples:
        gpu._budget(value, False)
    return pins


def _inspect(folder, seal, expected, *, full=True):
    require(type(seal) is str and re.fullmatch(cache.DIGEST, seal), "wla6_pin")
    node = stage.private(folder, folder=True)
    files = {
        name: folder / name
        for name in (cache.HEADER, *(cache._key(i) for i in range(N)))
    }
    require(set(folder.iterdir()) == set(files.values()), "wla6_files")
    before = exp.stamps(files)
    body = stage.locked(folder / cache.HEADER, seal)
    obj = stage.record(body, "wla6_json")
    require(encode(obj) == body, "wla6_canonical")
    pins = _check(obj, expected)
    for i in range(N):
        if full:
            cache.fetch(folder, pins, i)
        else:
            require(
                stage.private(folder / cache._key(i)).st_size == cache.SIZE, "wla6_size"
            )
    require(
        os.path.samestat(node, stage.private(folder, folder=True))
        and set(folder.iterdir()) == set(files.values())
        and before == exp.stamps(files)
        and stage.locked(folder / cache.HEADER, seal) == body,
        "wla6_changed",
    )
    return pins


def authenticated(root, seal):
    _, keys, expected = _restore(root)
    pins = _inspect(root / ASSETS, seal, expected)
    return keys, pins, expected


def run(root):
    folder = root / ASSETS
    require(
        not os.path.lexists(folder)
        and shutil.disk_usage(root).free > N * cache.SIZE + (60 << 30),
        "wla6_capacity",
    )
    pcm, keys, expected = _restore(root)
    stamps = gpu.si.weights(root)
    gpu._environment()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    model, load = gpu._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wla6_mel",
    )
    with stage.pending(root, folder) as tmp:
        try:
            measured = cache._rows(tmp, pcm, model)
            cost = dict(
                wall_ns=time.perf_counter_ns() - start,
                cpu_ns=time.process_time_ns() - cpu,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        finally:
            del model
        require(all(sha(x) == k for k, x in zip(keys, pcm, strict=True)), "wla6_pcm")
        del pcm
        raw = encode(dict(**expected, load=load, resources=cost, **measured))
        seal = sha(raw)
        publish(tmp / cache.HEADER, raw)
        _inspect(tmp, seal, expected)
        require(
            stamps == gpu.si.weights(root) and _restore(root)[1:] == (keys, expected),
            "wla6_drift",
        )
    _inspect(folder, seal, expected, full=False)
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("operation", choices=("inventory", "encode", "verify"))
    parser.add_argument("--seal")
    args = parser.parse_args(argv)
    try:
        if args.operation == "verify":
            require(
                type(args.seal) is str and re.fullmatch(cache.DIGEST, args.seal),
                "wla6_seal",
            )
            authenticated(args.root, args.seal)
            pin = args.seal
        else:
            require(args.seal is None, "wla6_arguments")
            pin = (
                run(args.root)
                if args.operation == "encode"
                else sha(encode(_restore(args.root)[2]))
            )
        print(pin)
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
