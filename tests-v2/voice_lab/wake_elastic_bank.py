"""WE2. Authenticate the repeated synthetic OWW inventory before any fit."""

from pathlib import Path
import re

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import wake_contrast as reference
import wake_contrast_fit as contrasts
import wake_contrast_v2 as prior


PLAN = "4a51a3f11e2b1e75dba04d33ef95b7218d13419b0cb54e1e581dacfbff009bbb"
N, STEPS, WIDTH = 1548, 76, 96
BLOCK = N // 3
PARTS = tuple(f"part-{i}.f32le" for i in range(3))
META = "inventory.json"
FILES = (*PARTS, META)


def _source():
    require(exp.digest(exp.LAB / "WAKE_ELASTIC.md") == PLAN, "we2_plan")
    prior_info = prior.source()
    return {
        "git": prior_info["git"],
        "protocol": PLAN,
        "pipeline": {
            k: exp.digest(exp.LAB / k)
            for k in (
                "corpus.py",
                "wake_contrast.py",
                "wake_contrast_v2.py",
                "wake_contrast_fit.py",
                "wake_elastic_bank.py",
                "profile_stage.py",
                "hybrid_run.py",
                "experiment.py",
                "name_controls.py",
            )
        },
    }


def _grid(x, tracks):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.shape == (N, STEPS, WIDTH)
        and np.isfinite(x).all()
        and len(tracks) == N,
        "we2_vectors",
    )
    prior.check_tracks(tracks)
    for t in tracks:
        require(
            type(t) is contrasts.Track
            and type(t.voice) is type(t.item) is type(t.onset) is int
            and 30 * contrasts.FRAME <= t.onset < 31 * contrasts.FRAME
            and type(t.rate) is float
            and 0.84 < t.rate < 1.17,
            "we2_timing",
        )


def _inputs(root):
    stage.private(root, folder=True)
    paths, pins, stamps = reference.fixed_inputs(root / "assets", True)
    return _source(), paths, pins, stamps


def _encode(x, tracks, pcm_hash, source, models):
    import onnxruntime

    _grid(x, tracks)
    require(type(pcm_hash) is str and re.fullmatch("[0-9a-f]{64}", pcm_hash), "we2_pcm")
    parts = {
        k: x[i * BLOCK : (i + 1) * BLOCK].astype("<f4", copy=False).tobytes()
        for i, k in enumerate(PARTS)
    }
    record = dict(
        schema="we2-acoustic-input-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=source,
        models=models,
        origin=contrasts.recipe(),
        pcm=pcm_hash,
        numpy=np.__version__,
        onnxruntime=onnxruntime.__version__,
        tracks=[vars(t) for t in tracks],
        parts={k: sha(b) for k, b in parts.items()},
    )
    return {META: encode(record), **parts}


def freeze(root, out):
    spec = _inputs(root)
    source, paths, pins, _ = spec
    result = contrasts.training_set(paths, reference.session, reference.Stream(paths))
    files = _encode(*result, source, pins)
    require(spec == _inputs(root), "we2_changed")
    stage.store_new(root, out, files)
    return sha(files[META])


def _checked(root, path, seal, git, spec):
    require(
        path.parent == root
        and re.fullmatch("[0-9a-f]{40}", git)
        and re.fullmatch("[0-9a-f]{64}", seal),
        "we2_expected",
    )
    stage.private(path, folder=True)
    require(sorted(p.name for p in path.iterdir()) == sorted(FILES), "we2_inventory")
    raw = stage.locked(path / META, seal)
    record = stage.record(raw, "we2_schema")
    require(
        type(record) is dict
        and type(record.get("tracks")) is list
        and len(record["tracks"]) == N
        and type(record.get("parts")) is dict
        and set(record["parts"]) == set(PARTS),
        "we2_schema",
    )
    try:
        tracks = [contrasts.Track(**t) for t in record["tracks"]]
    except TypeError:
        raise exp.Invalid("we2_schema") from None
    rows = []
    for k in PARTS:
        block = stage.locked(path / k, record["parts"][k])
        require(len(block) == BLOCK * STEPS * WIDTH * 4, "we2_size")
        rows.append(np.frombuffer(block, dtype="<f4").reshape(BLOCK, STEPS, WIDTH))
    x = np.concatenate(rows)
    files = _encode(x, tracks, record.get("pcm"), dict(spec[0], git=git), spec[2])
    require(
        files[META] == raw and stage.locked(path / META, seal) == raw, "we2_mismatch"
    )
    return x, tracks


def load(root: Path, seal: str, git: str):
    spec = _inputs(root)
    a, t = _checked(root, root / "we2-a", seal, git, spec)
    b, u = _checked(root, root / "we2-b", seal, git, spec)
    require(
        a.tobytes() == b.tobytes() and t == u and spec == _inputs(root), "we2_repeat"
    )
    return a, t
