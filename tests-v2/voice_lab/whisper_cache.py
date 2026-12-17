"""WLA1. Freeze only the synthetic Turbo encoder representations for CPU training."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import sys
import time

import numpy as np

import experiment as exp
import factor_reads as fa
import polarity_encoder as vp
import profile_stage as stage
import spanish_adapter_inputs as data
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha

PLAN = "c580491de2f30a1b92032a7411869b42ef5e18673c21dcb9086535de665b1c5c"
TRAIN = "05f57683abd485f744678ddf50c502752ab3d7b52e2bb96900225e2d6e8cf133"
EVAL = "26844022db221b6117a5e90b1dbc753da833e05d145ea57bedceee799d05628f"
LEARN = 2160
TEST = 2119
SHAPE = (1500, 1280)
SIZE = 2 * 1500 * 1280
HEADER = "cache.json"
DIGEST = r"[0-9a-f]{64}"


def inventory(root):
    stage.private(root, folder=True)
    train = data.training(root)
    test = data.evaluation(root)
    overlap = data.overlaps(train, test)
    require(
        len(train[0]) == LEARN
        and len(test.pcm) == TEST
        and sha(encode(train[3])) == TRAIN
        and sha(encode(test.meta)) == EVAL
        and overlap["pcm"] == 0,
        "wla1_inputs",
    )
    return train, test, overlap


def _source():
    paths = (
        "whisper_cache.py",
        "polarity_encoder.py",
        "spanish_adapter_inputs.py",
        "profile_stage.py",
        "WHISPER_TRANSFER.md",
        "polarity_corpus_text.py",
        "q17_inputs.py",
    )
    deps = {name: exp.digest(exp.LAB / name) for name in paths}
    require(deps["WHISPER_TRANSFER.md"] == PLAN, "wla1_protocol")
    return dict(dependencies=deps, **fa._source())


def _destination(root, out):
    stage.private(root, folder=True)
    require(
        out.parent == root and re.fullmatch(r"wla-enc[1-9][0-9]{0,2}", out.name),
        "wla1_path",
    )


def matrix(model, pcm):
    import ctranslate2

    features, _ = vp.prepare(model.feature_extractor(pcm), len(pcm))
    x = ctranslate2.StorageView.from_array(features)
    view = model.model.encode(x, to_cpu=True)
    full = np.asarray(view)
    require(
        full.shape == (1, *SHAPE)
        and full.dtype == np.dtype("<f2")
        and np.isfinite(full).all(),
        "wla1_encoder",
    )
    return full.tobytes()


def _key(index):
    require(type(index) is int and 0 <= index < LEARN + TEST, "wla1_index")
    return f"f{index:04d}.bin"


def _rows(path, signals, model):
    pins = []
    times = []
    meter = []
    for i, x in enumerate(signals):
        if i % 10 == 0:
            sample = fa._sample()
            meter.append([i, sample])
            if sample[1] >= 74:
                time.sleep(0.65)
        original = vp.signal_digest(x)
        t = time.perf_counter_ns()
        raw = matrix(model, x)
        times.append(time.perf_counter_ns() - t)
        require(len(raw) == SIZE and sha(x) == original, "wla1_changed")
        publish(path / _key(i), raw)
        pins.append(sha(raw))
        if not (i + 1) % 250:
            print("wla1_encoded", i + 1, flush=True)
    meter.append([len(pins), fa._sample()])
    return dict(pins=pins, latency_ns=times, samples=meter)


def _contract(train, test, overlap):
    keys = data._keys(train[0]) + test.keys
    require(len(keys) == len(set(keys)) == LEARN + TEST, "wla1_keys")
    return dict(
        schema="wla1-synthetic-cache-v1",
        pcm=sha(encode(keys)),
        train=TRAIN,
        evaluation=EVAL,
        overlap=overlap,
        shape=list(SHAPE),
        dtype="<f2",
        engine=fa.nbest.MODEL,
        weights=fa.si.TURBO,
        plan=PLAN,
        synthetic_only=True,
        production_authorized_by_report=False,
    )


def _check(obj, expected, source, packages):
    meta = obj.copy()
    pins = meta.pop("pins")
    times = meta.pop("latency_ns")
    samples = meta.pop("samples")
    loading = meta.pop("load")
    count = LEARN + TEST
    require(
        encode(meta) == encode(dict(expected, source=source, packages=packages))
        and type(pins) is list
        and type(times) is list
        and len(pins) == len(times) == count
        and all(type(s) is str and re.fullmatch(DIGEST, s) for s in pins)
        and all(type(t) is int and t > 0 for t in times)
        and type(samples) is list
        and all(
            type(row) is list and len(row) == 2 and type(row[0]) is int
            for row in samples
        )
        and [r[0] for r in samples] == list(range(0, count, 10)) + [count]
        and loading.keys() == {"before", "load_ms", "ready"}
        and type(loading["load_ms"]) in (int, float)
        and 0 < loading["load_ms"] < 600000,
        "wla1_record",
    )
    fa._budget(loading["before"], True)
    fa._budget(loading["ready"], False)
    for _, sample in samples:
        fa._budget(sample, False)


def fetch(folder, pins, index):
    path = folder / _key(index)
    raw = stage.locked(path, pins[index])
    require(len(raw) == SIZE, "wla1_size")
    hidden = np.frombuffer(raw, dtype="<f2").reshape(SHAPE)
    require(np.isfinite(hidden).all(), "wla1_hidden")
    return hidden


def _inspect(folder, seal, expected, source, packages, *, full):
    stage.private(folder, folder=True)
    require(
        {p.name for p in folder.iterdir()}
        == {HEADER, *(_key(i) for i in range(LEARN + TEST))},
        "wla1_files",
    )
    body = stage.locked(folder / HEADER, seal)
    obj = stage.record(body, "wla1_json")
    require(encode(obj) == body, "wla1_canonical")
    _check(obj, expected, source, packages)
    if full:
        for i in range(LEARN + TEST):
            fetch(folder, obj["pins"], i)
    require(stage.locked(folder / HEADER, seal) == body, "wla1_header")
    return obj


def from_cache(root, out, seal, producer, *, full=False):
    """CPU path. Authenticate all headers here and each array at its use."""
    _destination(root, out)
    require(
        type(seal) is str
        and re.fullmatch(DIGEST, seal)
        and type(producer) is str
        and re.fullmatch(r"[0-9a-f]{40}", producer),
        "wla1_pin",
    )
    train, test, overlap = inventory(root)
    src = _source()
    src["git"] = producer
    body = _inspect(
        out, seal, _contract(train, test, overlap), src, fa._packages(), full=full
    )
    return train, test, body


def run(root, out, seal=None):
    _destination(root, out)
    source = _source()
    stamps = fa.si.weights(root)
    packages = fa._packages()
    if seal is not None:
        from_cache(root, out, seal, source["git"], full=True)
        return seal
    require(
        not out.exists()
        and not out.is_symlink()
        and shutil.disk_usage(root).free > SIZE * (LEARN + TEST) + (60 << 30),
        "wla1_capacity",
    )
    train, test, overlap = inventory(root)
    expected = _contract(train, test, overlap)
    fa._environment()
    model, load = fa._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wla1_geometry",
    )
    with stage.pending(root, out) as tmp:
        measured = _rows(tmp, train[0] + test.pcm, model)
        raw = encode(
            dict(**expected, source=source, packages=packages, load=load, **measured)
        )
        pin = sha(raw)
        publish(tmp / HEADER, raw)
        _inspect(tmp, pin, expected, source, packages, full=True)
        require(
            stamps == fa.si.weights(root)
            and source == _source()
            and packages == fa._packages()
            and _contract(*inventory(root)) == expected,
            "wla1_drift",
        )
    _inspect(out, pin, expected, source, packages, full=False)
    return pin


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seal")
    args = p.parse_args(argv)
    try:
        print(run(args.root, args.out, args.seal))
    except (
        ImportError,
        Invalid,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        RuntimeError,
        AttributeError,
        OverflowError,
    ):
        print("wla1_cache_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
