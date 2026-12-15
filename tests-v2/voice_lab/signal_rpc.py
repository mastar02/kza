"""Paridad de SIGNAL_TRIAL por UDS local. Solo ajuste sintético H90 fijado."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import contrast_names as plain
import experiment as exp
import grpc
import measure
import name_controls as controls
import nbest
import numpy as np
import rate_views as rate
import signal_views as sv
from experiment import Invalid, require

WORKER = exp.ROOT / "workers/nexa-ml/src"
sys.path.insert(0, str(WORKER))
try:
    from nexa_ml import runtime, server, wake_replay, whisper_slot
    from nexa_ml.config import MlConfig
    from nexa_ml.pb import ml_pb2 as pb
    from nexa_ml.pb import ml_pb2_grpc as rpc
    from nexa_ml.review import REVIEW_MODEL_ID
finally:
    sys.path.pop(0)

NATIVE = "01929f9cedbfa9c95574c4aeed6dd0ab7cd1fa4e1a3a3533911997ef3df9d84c"
SIGNAL = "7a630d8bfd0cae9e08ab04bc0759f25f23a2a2fdd12f509da08ab89945cae24f"
LARGE = {
    "files": 5,
    "sha256": "db12093975db062581a0d41acf8862175cf00b4835cd3aff13db4bc81345e6f0",
}
LARGE_BIN = "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"
BANK_ROWS = 112
INDICES = range(0, BANK_ROWS, 4)
PROFILES = (*sv.VIEWS, "half")
EPS = 1e-4
SCORES = ("compression_ratio", "avg_logprob", "no_speech_prob")


def pinned(pair, expected):
    path, supplied = Path(pair[0]), pair[1]
    require(
        path.name == "run.json"
        and not path.is_symlink()
        and supplied == expected == exp.digest(exp.outside(path)),
        "wrong_pin",
    )
    return path.resolve()


def signals(pcm):
    units = sv.pcm_units(pcm)
    require(len(pcm) <= 7 * 16000, "oversize")
    yield "neutral", pcm, 1.0
    for name in sv.PROFILES:
        yield name, *sv.transform(pcm, name)
    yield "half", np.rint(units * 0.5).astype("<f4") / 32768, 0.5


def inputs(args, source, options):
    require(args.bank.name == "tune", "wrong_bank")
    pinned(args.native, NATIVE)
    index = pinned(args.signal, SIGNAL)
    settings = {k: v for k, v in vars(options).items() if k != "assets"}
    entries, expected, info, _ = rate.reference(args, source, settings)
    run = exp.read_json(index)
    path = index.with_name("views.jsonl")
    protocol = run["protocol"]
    require(
        run["schema"] == sv.SCHEMA
        and run["scope"] == "synthetic_recognition_only"
        and run["state"] == "complete"
        and run["stage"] == "done"
        and run["production_authorized_by_report"] is False
        and run["protocol_sha256"] == nbest.fingerprint(protocol)
        and protocol["reference"] == info
        and protocol["options"] == settings
        and protocol["source"]["dirty"] is False
        and all(
            protocol["source"]["runners"][key] == source["runners"][key]
            for key in (*nbest.RUNNERS, "tests-v2/voice_lab/signal_views.py")
        )
        and run["rows"] == len(expected) == BANK_ROWS
        and not path.is_symlink()
        and exp.digest(path) == run["views_sha256"],
        "unpaired_signal",
    )
    selected = []
    with path.open(encoding="utf8") as rows:
        for i, ((entry, pcm), ref, line) in enumerate(
            zip(entries(), expected, rows, strict=True)
        ):
            row = json.loads(line)
            require(
                entry == ref
                and row.pop("row_sha256") == nbest.fingerprint(row)
                and row["schema"] == sv.SCHEMA
                and row["protocol_sha256"] == run["protocol_sha256"]
                and row["input"] == {k: v for k, v in ref.items() if k != "neutral"}
                and row["views"]["neutral"] == ref["neutral"]
                and set(row["views"]) == set(row["signals"]) == set(sv.VIEWS),
                "unpaired_crop",
            )
            for name, signal_pcm, gain in signals(pcm):
                archived = None
                if name != "half":
                    stats = sv.levels(signal_pcm, gain)
                    require(
                        all(
                            row["signals"][name][k] == stats[k]
                            for k in (
                                "samples",
                                "pcm_f32le_sha256",
                                "pcm16le_sha256",
                                "gain",
                            )
                        ),
                        "view_changed",
                    )
                    archived = rate.check_read(row["views"][name])["read"]
                if i in INDICES:
                    selected.append((name, signal_pcm, archived))
    require(len(selected) == len(INDICES) * len(PROFILES), "selection")
    return selected, info, path


def weights(options, model):
    root = options.assets
    large = SimpleNamespace(engine="large", mode="frozen", assets=root)
    files = exp.artifact_files(options, {}) | exp.artifact_files(large, {})
    for path in files.values():
        exp.outside(path)
    groups = exp.fingerprint(files)
    require(
        groups == {nbest.MODEL: model, "whisper-large-v3": LARGE}
        and exp.digest(files["whisper-large-v3/model.bin"]) == LARGE_BIN,
        "whisper_pin",
    )
    for name, pin in wake_replay._PINS.items():
        folder = "review-models" if name == "probe-12.onnx" else "models/wakeword"
        path = root / folder / name
        require(
            path.absolute() == exp.outside(path) and exp.digest(path) == pin,
            "wake_pin",
        )
        files[name] = path
    return files, groups


def direct(selected, models):
    """A separate, reusable set of CPU sessions, before starting the worker."""
    replay = wake_replay.WakeReplay(models)
    for name, pcm, archived in selected:
        start = time.perf_counter()
        peaks = replay.evaluate(pcm)
        yield name, pcm, archived, peaks, (time.perf_counter() - start) * 1000


def valid_peaks(peaks, size):
    frame = wake_replay._FRAME
    # The two head indices start at one after the excluded warm-up.
    last = (size + frame - 1) // frame + wake_replay._TAIL
    direct = isinstance(peaks, wake_replay.Peaks)
    return (
        peaks.recipe == wake_replay.RECIPE
        and all(
            (direct or peaks.HasField(k))
            and type(getattr(peaks, k)) in (float, int)
            and 0 <= getattr(peaks, k) <= 1
            for k in ("primary_peak", "probe_peak")
        )
        and all(
            type(f) is int and 1 <= f <= last
            for f in (peaks.primary_frame, peaks.probe_frame)
        )
    )


def compare(item, status, response, rpc_ms):
    """Discard all text, signals and per-clip peaks before accumulating results."""
    name, pcm, archived, peaks, elapsed = item
    row = dict(
        profile=name,
        rpc_ms=rpc_ms,
        direct_ms=elapsed,
        status=status,
        direct_missing=peaks is None,
        malformed_direct=peaks is not None and not valid_peaks(peaks, len(pcm)),
        archived=archived is not None,
        malformed_archive=archived is not None
        and not (
            all(
                type(archived.get(k)) in (int, float) and math.isfinite(archived[k])
                for k in SCORES
            )
            and 0 <= archived["no_speech_prob"] <= 1
            and archived.get("model_id") == nbest.MODEL
            and isinstance(archived.get("text"), str)
        ),
    )
    if response is None:
        return row
    row["latency_ms"] = response.latency_ms
    row["invalid_turbo"] = (
        response.model_id != nbest.MODEL
        or not 0 <= response.no_speech_prob <= 1
        or not all(math.isfinite(getattr(response, k)) for k in SCORES)
    )
    if (
        archived is not None
        and not row["malformed_archive"]
        and not row["invalid_turbo"]
    ):
        row["text_mismatch"] = response.text != archived["text"]
        row["score_delta"] = max(
            abs(getattr(response, k) - archived[k]) for k in SCORES
        )
        row["score_mismatch"] = row["score_delta"] > EPS
        row["stt_match"] = not (row["text_mismatch"] or row["score_mismatch"])
    if not response.HasField("wake_replay"):
        row["absent"] = True
    elif not valid_peaks(response.wake_replay, len(pcm)):
        row["malformed"] = True
    elif peaks is not None and not row["malformed_direct"]:
        actual = response.wake_replay
        for head in ("primary", "probe"):
            frame, score = head + "_frame", head + "_peak"
            delta = abs(getattr(actual, score) - getattr(peaks, score))
            row["frame_mismatch_" + head] = getattr(actual, frame) != getattr(
                peaks, frame
            )
            row["peak_mismatch_" + head] = delta > EPS
            row["peak_delta"] = max(row.get("peak_delta", 0), delta)
        row["frame_mismatch"] = (
            row["frame_mismatch_primary"] or row["frame_mismatch_probe"]
        )
        row["peak_mismatch"] = row["peak_delta"] > EPS
        row["wake_match"] = not (row["frame_mismatch"] or row["peak_mismatch"])
    return row


def summarize(rows):
    stats = {
        key: sum(row.get(key, False) for row in rows)
        for key in (
            "archived",
            "invalid_turbo",
            "text_mismatch",
            "score_mismatch",
            "stt_match",
            "direct_missing",
            "malformed_direct",
            "malformed_archive",
            "absent",
            "malformed",
            "frame_mismatch",
            "peak_mismatch",
            "frame_mismatch_primary",
            "frame_mismatch_probe",
            "peak_mismatch_primary",
            "peak_mismatch_probe",
            "wake_match",
        )
    }
    counts = Counter(r["status"] for r in rows)
    stats.update(
        n=len(rows), rpc={k: counts[k] for k in ("ok", "timeout", "rpc_error")}
    )
    for key in ("rpc_ms", "latency_ms", "direct_ms"):
        stats[key] = measure.percentiles([r[key] for r in rows if key in r])
    for key in ("score_delta", "peak_delta"):
        stats[key + "_max"] = max((r[key] for r in rows if key in r), default=None)
    stats["parity"] = (
        len(rows) > 0
        and stats["wake_match"] == len(rows)
        and stats["invalid_turbo"] == 0
        and stats["stt_match"] == stats["archived"]
    )
    return stats


class Diagnostics(logging.Handler):
    """Unpaired aggregate of worker-side replay deadlines, including late RPCs."""

    def __init__(self):
        super().__init__()
        self.statuses = Counter()
        self.times = []

    def emit(self, record):
        if getattr(record, "mode", None) == "signal_trial":
            status = getattr(record, "replay_status", None)
            known = {
                "ok",
                "busy",
                "closing",
                "deadline",
                "unavailable",
                "invalid_output",
                "not_ready",
                "cancelled",
            }
            self.statuses[status if status in known else "other"] += 1
            if type(getattr(record, "replay_ms", None)) is int:
                self.times.append(record.replay_ms)


async def call(stub, pcm, *, warmup=False):
    request = pb.TranscribeRequest(
        pcm_f32le=pcm.astype("<f4", copy=False).tobytes(),
        sample_rate=16000,
        language="es",
        beam_size=1 if warmup else 5,
        mode=pb.STT_MODE_REVIEW if warmup else pb.STT_MODE_SIGNAL_TRIAL,
    )
    start = time.perf_counter()
    try:
        response = await stub.Transcribe(request, timeout=120 if warmup else 2)
        status = "ok"
    except grpc.aio.AioRpcError as error:
        response = None
        status = (
            "timeout"
            if error.code() == grpc.StatusCode.DEADLINE_EXCEEDED
            else "rpc_error"
        )
    return status, response, (time.perf_counter() - start) * 1000


async def run_rpc(items, models):
    model = str(models / nbest.MODEL)
    cfg = MlConfig(
        command_stt_model=model,
        ambient_stt_model=model,
        command_stt_device="cuda:0",
        ambient_stt_device="cuda:0",
        command_stt_compute_type="float16",
        ambient_stt_compute_type="float16",
        ambient_stt_workers=1,
        models_dir=str(models),
        paths_models_dir=str(models),
        offline=True,
        speaker_encoder_device="cpu",
        tts_device="cpu",
    )
    rt = runtime.MlRuntime(cfg, runtime.real_loaders(cfg))
    log = server.logger
    level, propagate = log.level, log.propagate
    diag = Diagnostics()
    log.addHandler(diag)
    log.setLevel(logging.INFO)
    log.propagate = False
    rows = []
    try:
        require(rt.command.slot is rt.ambient.slot, "not_shared")
        # Never call load_all. No TTS, speaker or embedding.
        await rt.command.slot.load()
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="nxrpc-") as tmp:
            sock = Path(tmp) / "s"
            service = await server.start_server(rt, sock)
            try:
                async with grpc.aio.insecure_channel(f"unix:{sock}") as channel:
                    stub = rpc.MlServiceStub(channel)
                    first = items[0][1]
                    status, response, elapsed = await call(stub, first, warmup=True)
                    warm = dict(
                        status=status,
                        rpc_ms=round(elapsed, 2),
                        cpu_model=response is not None
                        and response.model_id == REVIEW_MODEL_ID,
                        replay=response is not None
                        and response.HasField("wake_replay")
                        and valid_peaks(response.wake_replay, len(first)),
                    )
                    for item in items:
                        rows.append(compare(item, *await call(stub, item[1])))
            finally:
                await service.stop(0)
    finally:
        log.removeHandler(diag)
        log.setLevel(level)
        log.propagate = propagate
        rt.close()
        await rt.review.wait_closed()
    total = summarize(rows)
    return dict(
        warmup=warm,
        total=total,
        worker_status=diag.statuses,
        worker_replay_ms=measure.percentiles(diag.times),
        parity=warm["cpu_model"] and warm["replay"] and total["parity"],
        profiles={
            key: summarize([r for r in rows if r["profile"] == key]) for key in PROFILES
        },
    )


def execute(args, run):
    run["stage"] = "inputs"
    src = sv.source()
    for module in (runtime, server, wake_replay, whisper_slot, pb, rpc):
        require(
            Path(module.__file__).resolve().is_relative_to(WORKER.resolve()),
            "unexpected_worker",
        )
    opts = plain.decoder_options(exp.outside(args.assets), "plain")
    selected, info, views = inputs(args, src, opts)
    run["stage"] = "weights"
    files, groups = weights(opts, info["model"])
    files["views"] = views
    stamps = exp.stamps(files)
    run.update(
        git=src["git"],
        native_sha256=NATIVE,
        signal_sha256=SIGNAL,
        models=groups,
        wake_models=wake_replay._PINS,
        views_sha256=exp.digest(views),
        selection=[INDICES.start, INDICES.stop, INDICES.step],
        epsilon=EPS,
        stage="direct",
    )
    models = opts.assets / "models"
    items = list(direct(selected, models))
    run["stage"] = "rpc"
    result = asyncio.run(run_rpc(items, models))
    run["stage"] = "verify"
    require(
        exp.stamps(files) == stamps
        and sv.source() == src
        and exp.digest(views) == run["views_sha256"]
        and inputs(args, src, opts)[1] == info,
        "changed_during_run",
    )
    run["versions"] = dict(
        nbest.PINS,
        python=sys.version.split()[0],
        grpc=grpc.__version__,
        numpy=np.__version__,
        onnxruntime=getattr(sys.modules.get("onnxruntime"), "__version__", None),
    )
    run.update(result, state="complete", stage="done")


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    for key in ("bank", "assets", "output"):
        p.add_argument(key, type=Path)
    for key in ("native", "signal"):
        p.add_argument(
            "--" + key, nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
        )
    args = p.parse_args(argv)
    env, mask = os.environ.copy(), os.umask(0o077)
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            for root in (
                args.bank,
                args.assets,
                Path(args.native[0]).parent,
                Path(args.signal[0]).parent,
            ):
                require(not args.output.is_relative_to(root.resolve()), "overlap")
            args.output.mkdir(mode=0o700)
        except (OSError, Invalid):
            return 2
        run = dict(
            schema="nexa-synthetic-signal-rpc-v1",
            state="error",
            stage="environment",
            scope="synthetic_uds_only",
            production_authorized_by_report=False,
        )
        try:
            require(
                sys.platform == "linux" and env.get("CUDA_VISIBLE_DEVICES") == "0",
                "linux_gpu0_only",
            )
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(clean, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2")
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = error.args[0] if isinstance(error, Invalid) else "failed"
        controls.dump(args.output / "run.json", run)
        print(run["state"], run["stage"], run.get("error", run.get("parity")))
        return 0 if run["state"] == "complete" else 2
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(mask)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
