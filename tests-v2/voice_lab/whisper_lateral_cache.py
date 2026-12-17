"""WLA3. Reconstruct only the authenticated intersection of BA15 and GR5."""

import argparse
import os
from pathlib import Path
import re
import resource
import shutil
import time

import experiment as exp
import factor_reads as gpu
import granite_inputs as gr
import profile_stage as stage
import whisper_cache as cache
import whisper_lateral_inputs as inputs
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

PLAN = "139b6257d6143d568be850c6e9d1e3f2b6aa293849566d773fd47fe53b2f680d"
CATALOG = "wla3-ba15.json"
ASSETS = "wla3-enc1"
N = gr.COUNT


def plan():
    folder = Path(__file__).resolve().parent
    require(exp.digest(folder / "WHISPER_LATERAL.md") == PLAN, "wla3_plan")
    return folder


def extract(root, *, verify=False):
    """Run with the checkout that produced the BA15 reads first on PYTHONPATH."""
    stage.private(root, folder=True)
    lab = plan()
    require(
        Path(inputs.__file__).resolve().parent
        == lab
        == Path(gr.__file__).resolve().parent,
        "wla3_catalog_path",
    )
    origin = gr.source()
    raw = inputs.catalog(gr.inventory(root))
    require(sha(raw) == gr.INTERVALS and origin == gr.source(), "wla3_catalog")
    if not verify:
        publish(root / CATALOG, raw)
    require(stage.locked(root / CATALOG, gr.INTERVALS) == raw, "wla3_catalog_write")
    return gr.INTERVALS


def _expected(keys, overlap):
    lab = plan()
    require(lab == exp.LAB, "wla3_paths")
    modules = (cache, inputs, gr)
    require(
        all(Path(m.__file__).resolve().parent == lab for m in modules), "wla3_modules"
    )
    return dict(
        schema="wla3-encoder-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        plan=PLAN,
        catalog=gr.INTERVALS,
        acquisition=gr.PRODUCER,
        intervals=N,
        keys=sha(encode(keys)),
        overlap=overlap,
        size=cache.SIZE,
        shape=cache.SHAPE,
        dtype="<f2",
        weights=gpu.si.TURBO,
        packages=gpu._packages(),
        source=cache._source(),
        components={
            k: exp.digest(lab / k)
            for k in (
                "granite_inputs.py",
                "whisper_lateral_inputs.py",
                "whisper_lateral_cache.py",
                "addressed_inputs.py",
                "endpoint_reads.py",
                "whisper_contrast_cache.py",
            )
        },
    )


def _check(obj, expected):
    require(type(obj) is dict, "wla3_header")
    fields = ("load", "samples", "pins", "latency_ns", "resources")
    require(
        set(obj) == set(expected).union(fields)
        and encode({k: obj[k] for k in expected}) == encode(expected),
        "wla3_metadata",
    )
    load, samples, pins, times, cost = (obj[k] for k in fields)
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
        and len(set(pins)) == N
        and type(times) is list
        and len(times) == N
        and all(type(t) is int and t > 0 for t in times)
        and type(cost) is dict
        and set(cost) == {"wall_ns", "cpu_ns", "peak_rss_kib"}
        and all(type(t) is int and t > 0 for t in cost.values())
        and cost["wall_ns"] >= sum(times),
        "wla3_encoder_measurements",
    )
    gpu._budget(load["before"], True)
    gpu._budget(load["ready"], False)
    for _, value in samples:
        gpu._budget(value, False)
    return pins


def _inspect(folder, seal, expected, *, full):
    require(type(seal) is str and re.fullmatch(cache.DIGEST, seal), "wla3_pin")
    node = stage.private(folder, folder=True)
    files = {
        name: folder / name
        for name in (cache.HEADER, *(cache._key(i) for i in range(N)))
    }
    require(set(folder.iterdir()) == set(files.values()), "wla3_files")
    before = exp.stamps(files)
    body = stage.locked(folder / cache.HEADER, seal)
    obj = stage.record(body, "wla3_header_json")
    require(encode(obj) == body, "wla3_canonical")
    pins = _check(obj, expected)
    for i in range(N):
        if full:
            cache.fetch(folder, pins, i)
        else:
            require(
                stage.private(folder / cache._key(i)).st_size == cache.SIZE, "wla3_size"
            )
    require(
        os.path.samestat(node, stage.private(folder, folder=True))
        and set(folder.iterdir()) == set(files.values())
        and before == exp.stamps(files)
        and stage.locked(folder / cache.HEADER, seal) == body,
        "wla3_changed",
    )
    return pins


def _restore(root):
    stage.private(root, folder=True)
    raw = stage.locked(root / CATALOG, gr.INTERVALS)
    pcm, keys, overlap = inputs.restore(root, raw)
    require(
        len(pcm) == len(keys) == N
        and len(set(keys)) == N
        and sum(len(s) for s in pcm) == 22158 * 1280
        and [cache.vp.signal_digest(s) for s in pcm] == list(keys),
        "wla3_signals",
    )
    return pcm, list(keys), _expected(keys, overlap)


def authenticated(root, seal, *, full=True):
    _, keys, expected = _restore(root)
    return keys, _inspect(root / ASSETS, seal, expected, full=full), expected


def run(root):
    folder = root / ASSETS
    pcm, keys, expected = _restore(root)
    require(
        not os.path.lexists(folder)
        and shutil.disk_usage(root).free > N * cache.SIZE + (60 << 30),
        "wla3_capacity",
    )
    stamps = gpu.si.weights(root)
    gpu._environment()
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    model, load = gpu._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wla3_mel",
    )
    with stage.pending(root, folder) as tmp:
        measured = cache._rows(tmp, pcm, model)
        cost = dict(
            wall_ns=time.perf_counter_ns() - start,
            cpu_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        del model
        raw = encode(dict(**expected, load=load, resources=cost, **measured))
        seal = sha(raw)
        publish(tmp / cache.HEADER, raw)
        _inspect(tmp, seal, expected, full=True)
        require(
            stamps == gpu.si.weights(root) and _restore(root)[1:] == (keys, expected),
            "wla3_drift",
        )
    _inspect(folder, seal, expected, full=False)
    return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "operation", choices=("catalog", "catalog-check", "encode", "verify")
    )
    parser.add_argument("--seal")
    args = parser.parse_args(argv)
    try:
        if args.operation == "verify":
            authenticated(args.root, args.seal)
            result = args.seal
        else:
            require(args.seal is None, "wla3_arguments")
            if args.operation == "encode":
                result = run(args.root)
            else:
                result = extract(args.root, verify=args.operation == "catalog-check")
        print(result)
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
