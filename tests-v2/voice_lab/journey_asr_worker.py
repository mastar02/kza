"""FJ1-R. The production COMMAND lane alone, with the frozen BA1 Turbo bundle."""

import asyncio
import concurrent.futures
import os
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import nbest
import solo_island as si
from experiment import require

WORKER = exp.ROOT / "workers/nexa-ml/src/nexa_ml"
TEMPLATE = exp.ROOT / "config/nexa/nexa.toml"
MODEL = nbest.MODEL
ENV = {
    "CUDA_VISIBLE_DEVICES": "0",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def environment():
    require(ENV.items() <= os.environ.items(), "fj_asr_environment")
    from nexa_ml.offline import assert_offline_effective

    assert_offline_effective()


def sources():
    from nexa_ml import (
        audio,
        config,
        observability,
        offline,
        server,
        slot,
        whisper_slot,
    )
    from nexa_ml.pb import ml_pb2, ml_pb2_grpc

    files = [TEMPLATE, exp.LAB / "journey_asr.py", Path(__file__).resolve()]
    for module in (
        audio,
        config,
        observability,
        offline,
        server,
        slot,
        whisper_slot,
        ml_pb2,
        ml_pb2_grpc,
    ):
        expected = WORKER.joinpath(*module.__name__.split(".")[1:]).with_suffix(".py")
        require(Path(module.__file__).resolve() == expected, "fj_asr_import")
        files.append(expected)
    hashes = {p.relative_to(exp.ROOT).as_posix(): exp.digest(p) for p in files}
    require(hashes[nbest.WORKER] == si.RUNNERS[nbest.WORKER], "fj_asr_decoder")
    return hashes


def inventory(root: Path):
    require(root.is_absolute() and root == exp.outside(root), "fj_asr_root")
    environment()
    versions = {
        k: metadata.version(k)
        for k in (*nbest.PINS, "grpcio", "protobuf", "numpy", "tokenizers")
    }
    require(nbest.PINS.items() <= versions.items(), "fj_asr_packages")
    return dict(
        model_id=MODEL,
        device="cuda:0",
        compute_type="float16",
        weights=dict(si.TURBO),
        environment=dict(ENV),
        packages=versions,
        sources=sources(),
    ), si.weights(root)


def config(root: Path):
    from nexa_ml.config import load_config

    # Only read the checked-out template. No installed service configuration.
    settings = replace(
        load_config(TEMPLATE),
        models_dir=str(root / "assets/models"),
        paths_models_dir=None,
    )
    require(
        settings.offline
        and settings.ambient_stt_workers == 1
        and settings.command_stt_model == settings.ambient_stt_model == MODEL
        and settings.command_stt_device == settings.ambient_stt_device == "cuda:0"
        and settings.command_stt_compute_type
        == settings.ambient_stt_compute_type
        == "float16"
        and not settings.command_vad_filter
        and settings.stt_language == "es",
        "fj_asr_config",
    )
    return settings


def loader(settings):
    from nexa_ml import slot, whisper_slot

    # An alias can fall back to a Hub cache if its directory disappears.
    # The production model id remains on ModelSlot, independent of this path.
    bundle = Path(settings.models_dir) / settings.command_stt_model
    load = whisper_slot.faster_whisper_loader(
        str(bundle),
        settings.command_stt_device,
        settings.command_stt_compute_type,
        models_dir=settings.models_dir,
        offline=settings.offline,
    )

    def checked():
        environment()
        require(
            bundle.is_absolute()
            and bundle.resolve() == bundle
            and all(
                (bundle / name).is_file()
                for name in ("model.bin", "config.json", "tokenizer.json")
            ),
            "fj_asr_bundle",
        )
        model = load()
        try:
            environment()
            engine = model.model
            require(
                engine.device == "cuda"
                and engine.device_index == [0]
                and engine.compute_type == "float16"
                and engine.is_multilingual,
                "fj_asr_backend",
            )
            return model
        except BaseException:
            slot._default_unload(model)
            raise

    return checked


@asynccontextmanager
async def command(root: Path):
    """Keep native work serialized through cancellation, including final unload."""
    identity, stamps = inventory(root)
    settings = config(root)
    from nexa_ml import slot, whisper_slot

    released = concurrent.futures.Future()

    def unload(model):
        # ModelSlot.close() queues its drop after native work and returns early.
        # Do not let the caller advance before that GPU allocation is gone.
        try:
            slot._default_unload(model)
        except BaseException:
            released.set_result(False)
        else:
            released.set_result(True)

    lane = slot.ModelSlot(
        whisper_slot.COMMAND_SLOT_ID,
        settings.command_stt_model,
        settings.command_stt_device,
        loader(settings),
        max_pending=settings.max_pending,
        unloader=unload,
    )
    command_slot = whisper_slot.WhisperSlot(
        lane,
        vad_filter=settings.command_vad_filter,
        default_beam=settings.command_beam_size,
        default_language=settings.stt_language,
        gate=whisper_slot.WhisperPriorityGate(lane, max_pending=settings.max_pending),
    )
    runtime = SimpleNamespace(config=settings, command=command_slot)
    start = time.perf_counter_ns()
    loading = asyncio.create_task(lane.load())
    try:
        await asyncio.shield(loading)
        elapsed = time.perf_counter_ns() - start
        yield (
            runtime,
            dict(
                **identity,
                slot=lane.slot_id,
                max_pending=settings.max_pending,
                vad_filter=settings.command_vad_filter,
                language=settings.stt_language,
                default_beam=settings.command_beam_size,
                max_audio_seconds=settings.max_audio_seconds,
            ),
            elapsed,
        )
    finally:
        # Cancellation of the context must not strand a still-loading model.
        try:
            if not loading.done():
                await asyncio.shield(loading)
        finally:
            lane.close()
        if not loading.cancelled() and loading.exception() is None:
            require(await asyncio.wrap_future(released), "fj_asr_unload")
        require(inventory(root) == (identity, stamps), "fj_asr_drift")
