"""WLA4. Verify the original WLA3 cache and encode one synthetic silence."""

from pathlib import Path
import re
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import whisper_cache as cache
import whisper_lateral_cache as old

PLAN = "29932fa8c9527f929415ba9c379e002235f4ac5beb54629c25f7413710b49ccc"
SOURCE = "851ce79a082b3d44c1ff298d71a9d1311a9e8c25"
ENCODER = "9c3746d787af26230a96b0b2b58db70b02fc928f3ad9980fbe507638a677e5a9"
REFERENCE = "b4a9c232ca969eaedfe01a8f99ba1788e7644c8c4b93d1f71f3f29939fe1d758"
CHECKED = "1c2a6ffaa21a07f03d03fa5c5b8a0fe3e85926fb6c4c1744542478d632fa9d37"
FOLDER = "wla4-silence1"
KEY = cache._key(0)
DOC = cache.HEADER
SAMPLES = 16000
OLD_CACHE = "8a510463fe4a4f5219dce2f293aa4d07c6cf73242d6bdf61f97b89e2102724d6"
CURRENT_CACHE = "d035cff4a50e0264dbc6fb0c1805d204d93e6197c1a7cd8f15bae9dfe3c9c4c2"


def plan():
    path = Path(__file__).resolve().parent
    require(
        path == old.plan() and exp.digest(path / "WHISPER_RESIDUAL.md") == PLAN,
        "wla4_protocol",
    )
    return path


def historical(metadata):
    # c9876795 only added one CLI exception handler after WLA2 and WLA3.
    # Require the exact old and new bytes. A different edit, even to the
    # same file, needs a separate review. Never change the source on disk.
    path = plan() / "whisper_cache.py"
    current = path.read_bytes()
    marker = b"    except (\n        ImportError,\n        Invalid,"
    prior = current.replace(marker, b"    except (\n        Invalid,", 1)
    deps = metadata["dependencies"].copy()
    require(
        Path(cache.__file__).resolve() == path
        and sha(current) == CURRENT_CACHE
        and deps.get(path.name) == CURRENT_CACHE
        and sha(prior) == OLD_CACHE,
        "wla4_cache_source",
    )
    deps[path.name] = OLD_CACHE
    return dict(metadata, dependencies=deps)


def adapter(root):
    from whisper_lateral_run import TRAINED

    trainer, folder, pin, producer, fit, seal, code = TRAINED["wla2"]
    identity = historical(trainer._identity(root, root / folder, pin, producer, code))
    doc, weights = trainer.read(root, root / fit, seal, identity)
    receipt = dict(
        source=code, seal=seal, sha256=sha(weights), initial=doc["passes"][0]["origin"]
    )
    return receipt, weights


def original(root):
    require(plan() == exp.LAB, "wla4_lab")
    _, keys, expected = old._restore(root)
    # Reconstruct the historical header with the original producer identity.
    # The sealed header authenticates every dependency digest independently
    # of the new driver, which must have its own clean Git revision.
    require(expected["source"]["git"] == exp.source()["git"], "wla4_git")
    prior = dict(expected, source=dict(historical(expected["source"]), git=SOURCE))
    pins = old._inspect(root / old.ASSETS, ENCODER, prior, full=True)
    return keys, pins, prior["overlap"]


def silence():
    p = np.zeros(SAMPLES, dtype="<f4")
    p.flags.writeable = False
    return p


def _metadata():
    lab = plan()
    require(lab == exp.LAB, "wla4_silence_path")
    return dict(
        schema="wla4-silence-v1",
        plan=PLAN,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        encoder=ENCODER,
        recipe=sha(silence()),
        samples=SAMPLES,
        source=cache._source(),
        components={
            k: exp.digest(lab / k)
            for k in (
                "whisper_residual_cache.py",
                "whisper_lateral_cache.py",
                "factor_reads.py",
            )
        },
        packages=old.gpu._packages(),
        weights=old.gpu.si.TURBO,
    )


def _check(obj, expected):
    require(
        type(obj) is dict
        and set(obj) == set(expected) | {"latency_ns", "load", "after", "pins"}
        and encode({k: obj[k] for k in expected}) == encode(expected),
        "wla4_identity",
    )
    load = obj["load"]
    pins = obj["pins"]
    ns = obj["latency_ns"]
    require(
        type(load) is dict
        and set(load) == {"before", "ready", "load_ms"}
        and type(load["load_ms"]) in (float, int)
        and 0 < load["load_ms"] < 600000
        and type(ns) is list
        and len(ns) == 2
        and all(type(n) is int and 0 < n < 10**12 for n in ns)
        and type(pins) is list
        and len(pins) == 2
        and pins[0] == pins[1]
        and type(pins[0]) is str
        and re.fullmatch(cache.DIGEST, pins[0]),
        "wla4_pins",
    )
    old.gpu._budget(load["before"], True)
    old.gpu._budget(load["ready"], False)
    old.gpu._budget(obj["after"], False)
    return pins[:1]


def inspect(root, seal, producer):
    require(
        type(seal) is str
        and re.fullmatch(cache.DIGEST, seal)
        and type(producer) is str
        and re.fullmatch("[0-9a-f]{40}", producer),
        "wla4_seal",
    )
    folder = root / FOLDER
    stage.private(root, folder=True)
    stage.private(folder, folder=True)
    require({x.name for x in folder.iterdir()} == {DOC, KEY}, "wla4_files")
    expected = _metadata()
    expected["source"]["git"] = producer
    raw = stage.locked(folder / DOC, seal)
    info = stage.record(raw, "wla4_header")
    require(encode(info) == raw, "wla4_encoding")
    pins = _check(info, expected)
    cache.fetch(folder, pins, 0)
    require(
        stage.locked(folder / DOC, seal) == raw
        and {x.name for x in folder.iterdir()} == {DOC, KEY},
        "wla4_changed",
    )
    return pins


def generate(root):
    stage.private(root, folder=True)
    directory = root / FOLDER
    require(not directory.is_symlink() and not directory.exists(), "wla4_new")
    expected = _metadata()
    before = old.gpu.si.weights(root)
    old.gpu._environment()
    model, load = old.gpu._model(root)
    require(
        model.model.n_mels == 128 and model.feature_extractor.hop_length == 160,
        "wla4_mel",
    )
    data = []
    ns = []
    for _ in range(2):
        pcs = silence()
        start = time.perf_counter_ns()
        result = cache.matrix(model, pcs)
        ns.append(time.perf_counter_ns() - start)
        require(
            sha(pcs) == expected["recipe"] and len(result) == cache.SIZE,
            "wla4_mutation",
        )
        data.append(result)
    require(data[0] == data[1], "wla4_repeat")
    record = dict(
        **expected,
        pins=list(map(sha, data)),
        latency_ns=ns,
        load=load,
        after=old.gpu._sample(),
    )
    del model
    _check(record, _metadata())
    require(before == old.gpu.si.weights(root), "wla4_weights")
    raw = encode(record)
    seal = sha(raw)
    stage.store_new(root, directory, {DOC: raw, KEY: data[0]})
    inspect(root, seal, expected["source"]["git"])
    return seal
