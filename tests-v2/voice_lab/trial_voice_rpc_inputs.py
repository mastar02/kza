"""AC4-D. Bind the original H90 benchmark and independent local references."""

from __future__ import annotations

import hashlib
import sys
import time
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import experiment as exp
import signal_rpc as sr
from experiment import require
from hybrid_run import encode, sha
from nexa_ml import review, trial_voice

PROTOCOL = "5b1eb20699c4f5457b5c198638b6e89f5b12ef0f7037c9c5193ddefb9c58cd62"
SILERO = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
PROFILES = ("neutral", "peak", "hp100", "half")
COUNT = 112
FIELDS = ("frames", "voiced", "strong", "longest")


def order(i: int) -> str:
    # Alternation inside a crop and across consecutive crops for each view.
    crop, profile = divmod(i, len(PROFILES))
    return "AB" if (crop + profile) % 2 == 0 else "BA"


def prepare(selected: list) -> tuple[list, dict]:
    """Keep archived samples exact and canonicalize half-gain negative zero."""
    require(len(selected) == COUNT, "ac4d_size")
    total = affected = 0
    samples = []
    stamp = hashlib.sha256()
    for i, (name, pcm, archive) in enumerate(selected):
        require(
            name == PROFILES[i % 4]
            and type(pcm) is np.ndarray
            and pcm.flags.c_contiguous
            and (archive is None) == (name == "half")
            and 1280 <= pcm.size <= 112000,
            "ac4d_order",
        )
        units = sr.sv.pcm_units(pcm)
        if name == "half":
            # The previous float-only half-gain simulation may preserve -0.
            # S16 transport cannot. Prove no nonzero value or other bit moved.
            restored = units.astype("<i2").astype("<f4") / np.float32(32768)
            bits = pcm.view("<u4")
            changed = bits != restored.view("<u4")
            require(np.array_equal(changed, bits == 0x80000000), "ac4d_half")
            total += int(changed.sum())
            affected += int(changed.any())
            pcm = restored
        require(trial_voice._canonical(pcm), "ac4d_pcm")
        stamp.update(encode([name, pcm.size, sha(pcm.tobytes())]))
        samples.append((name, pcm, archive))
    return samples, dict(
        input_sha256=stamp.hexdigest(),
        half_negative_zero_samples=total,
        half_negative_zero_windows=affected,
    )


def source() -> dict:
    """Bind the clean checkout, worker modules and preregistered budgets."""
    src = sr.sv.source()
    require(exp.digest(exp.LAB / "TRIAL_VOICE_RPC.md") == PROTOCOL, "ac4d_protocol")
    require(
        tuple(sr.INDICES) == tuple(range(0, 112, 4))
        and sr.PROFILES == PROFILES
        and sr.EPS == 1e-4
        and sr.BANK_ROWS == COUNT
        and sr.server._TRIAL_MODEL == sr.nbest.MODEL
        and sr.server._TRIAL_MAX_SECONDS == 7
        and sr.server._TRIAL_RPC_S == 2.0
        and sr.server._TRIAL_OPTIONS
        == sr.server.TranscribeOptions(
            language="es",
            beam_size=5,
            vad_filter=False,
            initial_prompt=None,
            hotwords=None,
        )
        and review._TRIAL_REPLAY_MAX_S == 0.350
        and review._TRIAL_VOICE_MAX_S == 0.080
        and review._REPLY_MARGIN_S == 0.100
        and trial_voice._MODEL_SHA == SILERO,
        "ac4d_reference",
    )
    worker = sr.WORKER / "nexa_ml"
    paths = [
        exp.LAB / "TRIAL_VOICE_RPC.md",
        *exp.LAB.glob("trial_voice_rpc*.py"),
        *(
            exp.LAB / f"{name}.py"
            for name in (
                "signal_rpc",
                "hybrid_run",
                "fresh_bank",
                "phase_repeat_inputs",
                "trial_voice_parity_score",
            )
        ),
    ]
    for module in (
        sr.runtime,
        sr.server,
        sr.wake_replay,
        sr.whisper_slot,
        sr.pb,
        sr.rpc,
        review,
        trial_voice,
    ):
        require(Path(module.__file__).resolve().is_relative_to(worker), "ac4d_import")
    paths += [
        *worker.glob("*.py"),
        worker / "pb/__init__.py",
        worker / "pb/common_pb2.py",
        worker / "pb/common_pb2_grpc.py",
        worker / "pb/ml_pb2.py",
        worker / "pb/ml_pb2_grpc.py",
    ]
    src["runners"].update(
        {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in paths}
    )
    return src


def versions() -> dict:
    """Bind the numerical and transport packages without importing GPU engines."""
    import onnxruntime as ort
    from onnxruntime.capi import onnxruntime_pybind11_state as binding

    ort.disable_telemetry_events()
    return dict(
        python=sys.version.split()[0],
        packages={
            k: version(k)
            for k in (
                *sr.nbest.PINS,
                "soundfile",
                "psutil",
                "numpy",
                "grpcio",
                "protobuf",
            )
        },
        onnxruntime=ort.__version__,
        ort_binding_sha256=exp.digest(Path(binding.__file__)),
    )


@dataclass
class Bank:
    meta: dict
    selected: list
    models: Path
    stamps: dict


def load(root: Path) -> Bank:
    """Revalidate archived crops, model hashes and local file identity."""
    require(root == exp.outside(root) and root.is_dir(), "ac4d_root")
    args = SimpleNamespace(
        bank=root / "tune",
        assets=root / "assets",
        native=(root / "h90-native-tune/run.json", sr.NATIVE),
        signal=(root / "rc25signal-tune/run.json", sr.SIGNAL),
    )
    src = source()
    options = sr.plain.decoder_options(exp.outside(args.assets), "plain")
    selected, info, views = sr.inputs(args, src, options)
    samples, signal = prepare(selected)
    files, groups = sr.weights(options, info["model"])
    models = options.assets / "models"
    vad = models / "vad/silero_vad.onnx"
    require(vad == exp.outside(vad) and exp.digest(vad) == SILERO, "ac4d_silero")
    files.update(views=views, vad=vad, native=args.native[0], signal=args.signal[0])
    meta = dict(
        source=src,
        versions=versions(),
        models=groups,
        bank_sha256=sr.NATIVE,
        signal_sha256=sr.SIGNAL,
        views_sha256=exp.digest(views),
        wake=sr.wake_replay._PINS,
        silero=SILERO,
        **signal,
    )
    return Bank(meta, samples, models, exp.stamps(files))


def valid(values: tuple, frames: int) -> bool:
    n, voiced, strong, longest = values
    return (
        all(type(k) is int for k in values)
        and n == frames
        and 1 <= n <= 87
        and 0 <= longest <= strong <= voiced <= n
        and strong <= longest * (n - strong + 1)
    )


@dataclass
class Reference:
    profile: str
    pcm: np.ndarray
    archive: dict | None
    peaks: object
    voice: object

    def status(self) -> dict:
        if self.peaks is None:
            wake = "missing"
        elif type(self.peaks) is sr.wake_replay.Peaks and sr.valid_peaks(
            self.peaks, len(self.pcm)
        ):
            wake = "ok"
        else:
            wake = "malformed"
        if self.voice is None:
            voice = "missing"
        elif type(self.voice) is trial_voice.Activity and valid(
            tuple(getattr(self.voice, k) for k in FIELDS), len(self.pcm) // 1280
        ):
            voice = "ok"
        else:
            voice = "malformed"
        return dict(wake=wake, voice=voice)

    def item(self) -> tuple:
        return self.profile, self.pcm, self.archive, self.peaks, 0.0


def _unmeasured(bank):
    replay = sr.wake_replay.WakeReplay(bank.models)
    for name, pcm, archive in bank.selected:
        yield name, pcm, archive, replay.evaluate(pcm), None


def references(bank: Bank, timed: bool) -> tuple[list[Reference], list, str]:
    """Compute both independent CPU references before loading a GPU slot."""
    voice = trial_voice.TrialVoice(bank.models)
    stamp = hashlib.sha256()
    prepared, times = [], []
    results = sr.direct(bank.selected, bank.models) if timed else _unmeasured(bank)
    for i, (name, pcm, archive, peaks, wake_ms) in enumerate(results):
        require(
            i < COUNT
            and name == bank.selected[i][0]
            and pcm is bank.selected[i][1]
            and archive is bank.selected[i][2],
            "ac4d_order",
        )
        start = time.perf_counter_ns() if timed else 0
        value = voice.evaluate(pcm, stop=lambda: False)
        if timed:
            voice_ns = time.perf_counter_ns() - start
            times.append(dict(wake_ns=round(wake_ms * 1_000_000), voice_ns=voice_ns))
        ref = Reference(name, pcm, archive, peaks, value)
        status = ref.status()
        stamp.update(
            encode(
                [
                    name,
                    asdict(peaks) if status["wake"] == "ok" else status["wake"],
                    asdict(value) if status["voice"] == "ok" else status["voice"],
                ]
            )
        )
        prepared.append(ref)
    require(
        len(prepared) == COUNT
        and prepare(bank.selected)[1]
        == dict(
            input_sha256=bank.meta["input_sha256"],
            half_negative_zero_samples=0,
            half_negative_zero_windows=0,
        ),
        "ac4d_changed_reference",
    )
    return prepared, times, stamp.hexdigest()
