"""RW6. Bind the historical synthetic crop, decoder and local checkout."""

from __future__ import annotations

import json
import os
import platform
import stat
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import numpy as np
import recognize
import sherpa_inputs as sm
from experiment import require
from large_pair_inputs import LARGE, MODEL
from verifier_io import encode, sha

WORKER = exp.ROOT / "workers/nexa-ml/src"
CAPTURE = "29e98e63f94eef0905126e69291c727ada54a5fc6b7e2c68fedf270969bb63f2"
MODEL_BIN = "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"
PROTOCOL = "91c7ec5501fb2fda03780efc78f837a4cb87a067076727c516832fa16cc323af"
MEMBERS = {
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
}
ORDER = (4, 2, 6, 8)
RUNS = (*ORDER, *reversed(ORDER))
WARM = 16


def indices(block):
    return list(range(WARM)) if block < len(ORDER) else list(reversed(range(WARM)))


def select(entries):
    strata = []
    for request, size in [(True, 62), (False, 11)]:
        pool = sorted(
            (m for m in entries if m["request"] is request),
            key=lambda m: (m["samples"], m["row"]),
        )
        require(len(pool) == size, "rw6_counts")
        strata.append([pool[(i * (size - 1) + 3) // 7] for i in range(8)])
    grid = [
        m for pair in zip(strata[0], reversed(strata[1]), strict=True) for m in pair
    ]
    grid.append(next(m for m in entries if m["request"] and m not in grid))
    require(len({m["pcm_sha256"] for m in grid}) == WARM + 1, "rw6_duplicate")
    return grid


def crops(root):
    directory = root / "tune"
    files = sm._Files()
    raw = files.read(directory / "manifest.jsonl", sm.BANKS["tune"])
    cases = sm._cases(raw, "tune", 348)
    capture = files.read(root / "rc25pre2-cur-tune/capture.jsonl", CAPTURE)
    views = sm._native(cases, capture, 29)
    require(
        len(views) == 73 and all(v["kind"] in (1, 5) for v in views.values()),
        "rw6_views",
    )
    bank = sm._Bank(directory, files, raw, cases, views)
    entries, signals = [], {}
    positions = {k: i for i, k in enumerate(cases)}
    for k, (case, i, clip, pcm) in zip(
        views, recognize.bank(bank, sm._Snapshot(capture)), strict=True
    ):
        pin = recognize.pcm_digest(pcm)
        require(
            i == 0
            and case == cases[k]
            and clip == views[k]
            and pin == bank.crops.pop(k)
            and pcm.dtype == np.float32
            and pcm.shape == (clip["end"] - clip["start"],)
            and 0 < len(pcm) <= 12 * 16000
            and np.isfinite(pcm).all(),
            "rw6_crop",
        )
        entries.append(
            dict(
                row=positions[k],
                sha256=case["sha256"],
                kind=clip["kind"],
                request=case["request"],
                start=clip["start"],
                end=clip["end"],
                samples=len(pcm),
                pcm_sha256=pin,
            )
        )
        signals[pin] = np.frombuffer(pcm.tobytes(), dtype=np.float32)
    require(not bank.unseen and not bank.crops, "rw6_bank")
    grid = select(entries)
    return grid, [signals[m["pcm_sha256"]] for m in grid], bank


def model_files(root):
    model = root / "assets/models" / MODEL
    require(
        model == exp.outside(model) and {p.name for p in model.iterdir()} == MEMBERS,
        "rw6_weights",
    )
    files = {name: model / name for name in MEMBERS}
    require(all(stat.S_ISREG(p.lstat().st_mode) for p in files.values()), "rw6_member")
    return files


def weights(files):
    # Same group fingerprint as experiment.fingerprint, reading model.bin once.
    hashes = {name: exp.digest(path) for name, path in files.items()}
    require(
        len(hashes) == LARGE["files"]
        and sha(json.dumps(sorted(hashes.items())).encode()) == LARGE["sha256"]
        and hashes["model.bin"] == MODEL_BIN,
        "rw6_model",
    )
    return hashes


def software():
    require(exp.digest(exp.LAB / "REVIEW_PERF.md") == PROTOCOL, "rw6_protocol")
    paths = [
        exp.LAB / name
        for name in (
            "review_perf.py",
            "review_perf_inputs.py",
            "review_perf_score.py",
            "sherpa_inputs.py",
            "verifier_io.py",
            "rebind_reads.py",
            "large_pair_inputs.py",
            "experiment.py",
            "measure.py",
            "corpus.py",
            "recognize.py",
        )
    ]
    paths += [
        WORKER / "nexa_ml" / name
        for name in (
            "review.py",
            "whisper_slot.py",
            "offline.py",
            "slot.py",
            "observability.py",
            "audio.py",
        )
    ]
    return dict(
        git=exp.source()["git"],
        runners={p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in paths},
        packages={
            k: version(k)
            for k in (
                "faster-whisper",
                "ctranslate2",
                "psutil",
                "numpy",
                "soundfile",
                "tokenizers",
            )
        },
        python=platform.python_version(),
        arch=platform.machine(),
        ticks_per_s=os.sysconf("SC_CLK_TCK"),
    )


def bind(root: Path):
    require(
        root.is_absolute() and root == exp.outside(root) and root.is_dir(), "rw6_root"
    )
    grid, signals, bank = crops(root)
    weights_paths = model_files(root)
    stamps = exp.stamps(weights_paths)
    plan = dict(
        protocol_sha256=PROTOCOL,
        manifest_sha256=sm.BANKS["tune"],
        capture_sha256=CAPTURE,
        weights=weights(weights_paths),
        software=software(),
        order=list(RUNS),
        warm=WARM,
        grid=grid,
    )

    def unchanged():
        bank.check_names()
        for p, (pin, _) in bank.files.seals.items():
            bank.files.bind(p, pin)
        require(exp.stamps(model_files(root)) == stamps, "rw6_changed")

    def verify():
        unchanged()
        bank.files.verify()
        require(
            weights(weights_paths) == plan["weights"]
            and software() == plan["software"],
            "rw6_seals",
        )
        unchanged()

    unchanged()
    return plan, signals, verify, sha(encode(plan))
