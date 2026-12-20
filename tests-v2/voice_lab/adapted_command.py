"""WT136-W. One sealed synthetic CT2 bundle behind the native FJ2 COMMAND lane.

The RPC model id names the wire contract. Only the arm, export seal and
per-file hashes in the snapshot identify the actual weights. Even base is
deliberately incompatible with the historical FJ2 identity.
"""

import asyncio
import concurrent.futures
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import ct2_run as ct2
import delivery_signal_runs as runs
import experiment as exp
from experiment import require
import journey_asr as asr
import journey_asr_worker as worker

ARMS = ("base", "wla1", "wla2")
EXPORT = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
_ACTIVE = threading.Lock()


def _bundle(root, arm):
    if arm == "base":
        return root / "assets" / "models" / worker.MODEL
    return root / ct2.export.OUT / arm


def _stamps(root):
    info = ct2.store.private(root, folder=True)
    return (
        (info.st_dev, info.st_ino),
        ct2.export._top(root / ct2.export.OUT),
        {a: ct2.bank._snapshot(_bundle(root, a)) for a in ARMS},
    )


def attest(root: Path, arm: str):
    """Verify all three bundles on CPU. Return a fresh identity and local stamps."""
    require(type(arm) is str and arm in ARMS, "wt136w_arm")
    require(isinstance(root, Path), "wt136w_root")
    before = _stamps(root)
    _, _, bundles = before
    source = runs.journey.source()
    runs.provenance.source(source)
    # This also checks the unmodified FT64 engine and stock group fingerprint.
    original, _ = runs._identity(root, source)
    body, adapted = ct2.export._check(root / ct2.export.OUT, EXPORT)
    hashes = ct2.store.record(body, "wt136w_export")["binaries"]
    stock = ct2.export.STOCK
    require(
        bundles["base"][1].keys() == stock.keys()
        and all(exp.digest(_bundle(root, "base") / k) == v for k, v in stock.items())
        and len(set(hashes.values())) == len(ARMS)
        and adapted == {a: bundles[a] for a in ARMS[1:]}
        and _stamps(root) == before,
        "wt136w_bundles",
    )
    weights = stock | {"model.bin": hashes[arm]}
    return original | dict(arm=arm, export=EXPORT, weights=weights), before


def _environment():
    worker.environment()
    ct2.factor._environment()


def _open(root, arm, stamps):
    # Same engine and VAD asset as ct2_run._open. Own the returned object
    # before checking it so a backend mismatch also unloads on the slot lane.
    from nexa_ml import slot

    _environment()
    import faster_whisper as fw

    _environment()
    require(
        exp.digest(Path(fw.__file__).parent / "assets/silero_vad_v6.onnx")
        == ct2.factor.VAD
        and _stamps(root) == stamps,
        "wt136w_loader",
    )
    model = fw.WhisperModel(str(_bundle(root, arm)), **ct2.ENGINE)
    try:
        _environment()
        ct2.reads._engine(model)
        require(_stamps(root) == stamps, "wt136w_changed")
        return model
    except BaseException:
        slot._default_unload(model)
        raise


async def _drain(job):
    """Finish the protected transition before propagating a caller interruption."""
    interrupted = None
    while not job.done():
        try:
            # Wait for completion without cancelling the job on owner shutdown.
            # Only job.result() should deliver the child's cancellation.
            await asyncio.wait((job,))
        except BaseException as exc:
            if interrupted is None:
                interrupted = exc
    try:
        result = job.result()
    except BaseException as exc:
        # Preserve an earlier interruption even if the native job later fails.
        if interrupted is not None and interrupted is not exc:
            raise interrupted from exc
        raise
    if interrupted is not None:
        raise interrupted
    return result


@asynccontextmanager
async def _command(root, arm):
    from nexa_ml import slot, whisper_slot

    _environment()
    identity, stamps = attest(root, arm)
    settings = worker.config(root)
    # worker.config already fixes the model, device, language and VAD.
    # Also bind the limits from this second template read to the snapshot.
    require(
        settings.max_pending == identity["max_pending"]
        and settings.command_beam_size == identity["default_beam"]
        and settings.max_audio_seconds == identity["max_audio_seconds"],
        "wt136w_config",
    )
    opened = threading.Event()
    released = concurrent.futures.Future()

    def load():
        model = _open(root, arm, stamps)
        opened.set()
        return model

    def unload(model):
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
        load,
        max_pending=settings.max_pending,
        unloader=unload,
    )
    command = whisper_slot.WhisperSlot(
        lane,
        vad_filter=settings.command_vad_filter,
        default_beam=settings.command_beam_size,
        default_language=settings.stt_language,
        gate=whisper_slot.WhisperPriorityGate(lane, max_pending=settings.max_pending),
    )

    async def close():
        # Cancelling load() cannot stop a running _swap. Use the slot's own
        # native completion barrier before close() captures the installed model.
        await lane._idle_event().wait()
        lane.close()
        if opened.is_set():
            require(await asyncio.wrap_future(released), "wt136w_unload")

    start = time.perf_counter_ns()
    loading = asyncio.create_task(lane.load())
    try:
        await _drain(loading)
        elapsed = time.perf_counter_ns() - start
        yield SimpleNamespace(command=command, config=settings), identity, elapsed
    finally:
        try:
            await _drain(asyncio.create_task(close()))
        finally:
            require(attest(root, arm) == (identity, stamps), "wt136w_changed")
            _environment()


@asynccontextmanager
async def serve(root: Path, runtime: Path, arm: str):
    """Serve one warmed COMMAND worker on an empty private FJ2 Unix directory."""
    with asr.directory(runtime) as fd:
        require(_ACTIVE.acquire(blocking=False), "wt136w_busy")
        try:
            async with _command(root, arm) as (target, identity, elapsed):
                service = asr.Service(runtime / "asr.sock", target, identity, elapsed)
                # Register stop even if the owner is interrupted while binding.
                stack = AsyncExitStack()
                try:
                    endpoint = asr.endpoint(service, fd, target.config)
                    await _drain(
                        asyncio.create_task(stack.enter_async_context(endpoint))
                    )
                    await service._warm()
                    yield service
                finally:
                    await _drain(asyncio.create_task(stack.aclose()))
        finally:
            _ACTIVE.release()
