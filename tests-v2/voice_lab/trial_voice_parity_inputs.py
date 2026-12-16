"""AC4-S. Bind QD7, Rust activity and the local single-thread worker."""

from __future__ import annotations

import importlib
import io
import os
import platform
import re
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import experiment as exp
import mic_masks_signal as vad
import quiet_reads as qr
import quiet_replay as q3
from corpus import FRAME, HZ
from experiment import require
from hybrid_run import sha
from phase_repeat_inputs import parse

PROTOCOL = "59c73937463513cce4eb3d3ffa310073fe73f9c172048491e112fb2ef8859226"
PRODUCER = "037a94744552de4c103e3bffe632099c71ab7356"
ORIGIN = "rc45qd10r1"
SEAL = "e67001c891ccdaa9e7ea56aef5e9b9c8ebe360b902549905fc217e338754baea"
WORKER = exp.ROOT / "workers/nexa-ml/src"
ROWS = 612
MODEL = Path("vad/silero_vad.onnx")
CAP = 4 << 20
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def checked(path, pin, limit):
    require(exp.outside(path) == path, "ac4_path")
    raw = qr.ep.read(path, limit)
    require(sha(raw) == pin, "ac4_input_sha")
    return raw


@dataclass(frozen=True)
class Bank:
    folder: Path
    models: Path
    entries: tuple
    activity: dict
    meta: dict
    stamps: dict


def load(root):
    require(root.is_absolute() and root == exp.outside(root), "ac4_root")
    entry = qr.inventory(root, [("a", ORIGIN, PRODUCER, SEAL)])["a"]
    folder = root / ORIGIN
    pins = entry["files"]
    checked(folder / "capture.jsonl", pins["capture.jsonl"], qr.ep.LIMIT)
    directory = folder / "waves"
    manifest = directory / "manifest.jsonl"
    rows = {}
    paths = {name: folder / name for name in ("output.pins", *qr.FILES)}
    for line in checked(manifest, qr.MANIFEST, CAP).splitlines():
        row = parse(line)
        name = row["id"]
        samples = row["samples"]
        require(
            row["schema"] == "nexa-synthetic-v1"
            and re.fullmatch(r"(?:tune|guard)-[0-9]+-[0-9]+-[0-9]+", name)
            and name not in rows
            and re.fullmatch(qr.ep.DIGEST, row["sha256"])
            and re.fullmatch(qr.ep.DIGEST, row["pcm_f32le_sha256"])
            and type(samples) is int
            and samples % FRAME == 0
            and 87 * FRAME <= samples <= CAP // 2,
            "ac4_manifest",
        )
        rows[name] = row
        paths[name] = directory / (name + ".wav")
    require(
        len(rows) == ROWS
        and set(directory.iterdir()) == {manifest, *(paths[name] for name in rows)},
        "ac4_inventory",
    )
    activity = q3.indexed(
        checked(folder / "activity.jsonl", qr.ACTIVITY, qr.ep.LIMIT), rows
    )
    models = root / "assets/models"
    model = models / MODEL
    require(
        model == exp.outside(model)
        and model.is_file()
        and exp.digest(model) == vad.MODEL,
        "ac4_model",
    )
    paths["silero"] = model
    return Bank(
        directory,
        models,
        tuple(rows.values()),
        activity,
        dict(**entry, model_sha256=vad.MODEL, cases=ROWS),
        exp.stamps(paths),
    )


def signal(bank: Bank, row):
    name = row["id"]
    blob = checked(bank.folder / (name + ".wav"), row["sha256"], CAP)
    with wave.open(io.BytesIO(blob), "rb") as f:
        require(
            (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes())
            == (1, HZ, 2, row["samples"]),
            "ac4_format",
        )
        pcm = np.frombuffer(f.readframes(row["samples"]), "<i2").astype("<f4")
    pcm /= np.float32(32768)
    require(
        len(pcm) == row["samples"] and sha(pcm.tobytes()) == row["pcm_f32le_sha256"],
        "ac4_pcm",
    )
    rebuilt, rms = q3.wave_bytes(pcm)
    require(rebuilt == blob, "ac4_wav")
    activity = bank.activity[name]
    q3.validate_activity({name: activity}, {name: rms})
    return pcm, activity["activity"]


def references(pairs, frames):
    """Independent per-frame labels from native Silero and verified levels."""
    require(0 < frames <= len(pairs), "ac4_reference_length")
    voiced = strong = longest = run = 0
    voice_gate, level_gate = q3.F32(0.50), q3.F32(0.006)
    for v, level in pairs[:frames]:
        speech = v >= voice_gate
        high = speech and level >= level_gate
        voiced += int(speech)
        strong += int(high)
        run = run + 1 if high else 0
        longest = max(longest, run)
    return frames, voiced, strong, longest


def runtime():
    """No worker import when discovering tests, parsing input or showing help."""
    require(
        sys.platform == "linux"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(os.environ.get(k) == "1" for k in THREADS),
        "ac4_cpu_environment",
    )
    import onnxruntime as ort

    ort.disable_telemetry_events()
    sys.path.insert(0, str(WORKER))
    try:
        worker = importlib.import_module("nexa_ml.trial_voice")
    finally:
        del sys.path[0]
    require(
        Path(worker.__file__).resolve() == WORKER / "nexa_ml/trial_voice.py"
        and Path(sys.modules["nexa_ml"].__file__).resolve()
        == WORKER / "nexa_ml/__init__.py",
        "ac4_worker",
    )
    return worker.TrialVoice, ort


def provenance(ort):
    from numpy._core import _multiarray_umath
    from onnxruntime.capi import onnxruntime_pybind11_state

    protocol = exp.LAB / "TRIAL_VOICE.md"
    require(exp.digest(protocol) == PROTOCOL, "ac4_protocol")
    source = exp.source()
    files = [
        protocol,
        *exp.LAB.glob("trial_voice_parity*.py"),
        *(
            exp.LAB / name
            for name in (
                "quiet_reads.py",
                "quiet_replay.py",
                "endpoint_reads.py",
                "phase_repeat_inputs.py",
                "boundary_audit.py",
                "fresh_bank.py",
                "hybrid_run.py",
                "mic_masks_signal.py",
            )
        ),
        WORKER / "nexa_ml/__init__.py",
        WORKER / "nexa_ml/trial_voice.py",
        exp.ROOT / "crates/nexa-audiod/src/hw/onnx/mod.rs",
        exp.ROOT / "crates/nexa-audiod/src/dsp.rs",
    ]
    source["runners"].update(
        {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in files}
    )
    binding = Path(onnxruntime_pybind11_state.__file__).resolve()
    return dict(
        source=source,
        python=platform.python_version(),
        implementation=platform.python_implementation(),
        numpy=np.__version__,
        onnxruntime=ort.__version__,
        system=platform.system(),
        arch=platform.machine(),
        kernel=platform.release(),
        affinity=sorted(os.sched_getaffinity(0)),
        nice=os.nice(0),
        threads={k: os.environ[k] for k in THREADS},
        binaries=dict(
            python=exp.digest(Path(sys.executable).resolve()),
            numpy=exp.digest(Path(_multiarray_umath.__file__).resolve()),
            ort=exp.digest(binding),
            ort_libraries={
                p.name: exp.digest(p)
                for p in binding.parent.glob("libonnxruntime*.so*")
            },
        ),
    )


def session(engine, ort):
    live = engine._session
    require(isinstance(live, ort.InferenceSession), "ac4_session")
    options = live.get_session_options()
    require(
        live.get_providers() == ["CPUExecutionProvider"]
        and options.intra_op_num_threads == options.inter_op_num_threads == 1,
        "ac4_threading",
    )
    return live
