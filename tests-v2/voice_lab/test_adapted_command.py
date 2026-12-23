"""WT136-W. Tiny synthetic CT2 exports, a real slot and a local Unix socket."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import threading
from types import SimpleNamespace as Obj

import grpc
import pytest

import adapted_command as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_export as images
import test_ct2_reads as decode
import test_journey_asr as rpc

trial = images.trial
runtime = rpc.runtime


@pytest.fixture
def setup(trial, monkeypatch):
    h = trial
    w = lab.worker
    monkeypatch.syspath_prepend(str(w.WORKER.parent))
    for k, v in lab.ct2.factor.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(lab.ct2.factor, "sys", Obj(platform="linux"))
    from nexa_ml.pb import ml_pb2 as pb, ml_pb2_grpc

    h.pb = pb
    h.stub = ml_pb2_grpc.MlServiceStub
    h.pin = lab.ct2.export.run(h.root)
    monkeypatch.setattr(lab, "EXPORT", h.pin)
    files = {w.MODEL + "/" + p.name: p for p in h.source.iterdir()}
    monkeypatch.setattr(w.si, "TURBO", lab.exp.fingerprint(files)[w.MODEL])
    versions = Obj(version=lambda name: w.nbest.PINS.get(name, "1.2.3"))
    monkeypatch.setattr(w, "metadata", versions)
    monkeypatch.setattr(lab.runs, "metadata", versions)
    source = dict(
        git="a" * 40,
        dirty=False,
        runners={
            p.relative_to(lab.exp.ROOT).as_posix(): lab.exp.digest(p)
            for p in lab.exp.RUNNERS
        },
    )
    monkeypatch.setattr(lab.exp, "source", lambda: deepcopy(source))
    h.original, _ = w.inventory(h.root)
    h.original.update(
        slot="stt-command",
        max_pending=8,
        vad_filter=False,
        language="es",
        default_beam=1,
        max_audio_seconds=120.0,
    )
    monkeypatch.setattr(lab.runs, "ENGINE", sha(encode(h.original)))
    h.vad = h.root / "assets/silero_vad_v6.onnx"
    h.vad.write_bytes(b"synthetic")
    monkeypatch.setattr(lab.ct2.factor, "VAD", sha(b"synthetic"))
    h.paths = dict(base=h.source, wla1=h.out / "wla1", wla2=h.out / "wla2")
    h.events, h.calls = [], []
    h.started, h.release = threading.Event(), threading.Event()
    h.block = h.fail = None

    def event(kind):
        h.events.append((kind, threading.get_ident()))
        if h.block == kind:
            h.started.set()
            if not h.release.wait(timeout=5):
                raise RuntimeError("timeout")
        if h.fail == kind:
            raise RuntimeError(rpc.SECRET)

    def load(path, **options):
        h.loaded = Path(path)
        h.options = options
        event("load")
        model = decode.Model()
        if h.fail == "backend":
            model.model.device = "cpu"
        model.model.unload_model = lambda: event("unload")

        def transcribe(x, **kwargs):
            event("decode" if x.any() else "warm")
            h.calls.append((sha(x.tobytes()), kwargs))
            return [decode._segment(rpc.SECRET)] if x.any() else [], None

        model.transcribe = transcribe
        return model

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        Obj(__file__=str(h.root / "fixture.py"), WhisperModel=load),
    )
    return h


def _expected(h, arm):
    return h.original | dict(
        weights={p.name: sha(p.read_bytes()) for p in h.paths[arm].iterdir()},
        arm=arm,
        export=h.pin,
    )


def test_cpu_checks_all_files_without_loading_or_cuda(setup, monkeypatch):
    h = setup
    for key in lab.ct2.factor.ENV:
        monkeypatch.delenv(key)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    pins = set()
    for arm in lab.ARMS:
        identity, stamps = lab.attest(h.root, arm)
        assert identity == _expected(h, arm)
        pins.add(identity["weights"]["model.bin"])
        with pytest.raises(Invalid, match="^fj_asr_identity$"):
            lab.runs.provenance.asr(identity, lab.runs.journey.source())
        identity["weights"].clear()
        assert lab.attest(h.root, arm) == (_expected(h, arm), stamps)
    assert len(pins) == 3 and h.events == []


@pytest.mark.parametrize("arm", [None, True, "wla3", "../base", "base/", "WLA1"])
def test_no_free_model_path(setup, arm):
    with pytest.raises(Invalid, match="^wt136w_arm$"):
        lab.attest(setup.root, arm)


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("stock", "si1_weights"),
        ("swap", "wt102e_output"),
        ("unselected", "wt102e_output"),
        ("export", "ac7_seal"),
        ("link", "ac7_outside"),
        ("extra", "wt102e_output"),
        ("engine", "ft64_identity"),
    ],
)
def test_reject_foreign_bundles_before_load(setup, monkeypatch, bad, reason):
    h = setup
    first = h.paths["wla1"] / "model.bin"
    second = h.paths["wla2"] / "model.bin"
    if bad == "stock":
        (h.source / "model.bin").write_bytes(b"other")
    elif bad == "swap":
        a, b = first.read_bytes(), second.read_bytes()
        first.write_bytes(b)
        second.write_bytes(a)
    elif bad == "unselected":
        (h.paths["wla2"] / "tokenizer.json").write_bytes(b"other")
    elif bad == "export":
        monkeypatch.setattr(lab, "EXPORT", "0" * 64)
    elif bad == "link":
        second.unlink()
        second.symlink_to(first)
    elif bad == "extra":
        images._write(h.paths["wla1"] / "other", b"")
    else:
        monkeypatch.setattr(lab.runs, "ENGINE", "0" * 64)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.attest(h.root, "wla1")
    assert not h.events


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", lab.ARMS)
async def test_warm_native_command_only_and_load_only_one_bundle(setup, runtime, arm):
    h = setup
    before = lab.attest(h.root, arm)
    async with lab.serve(h.root, runtime, arm) as service:
        assert h.loaded == h.paths[arm] and h.options == lab.ct2.ENGINE
        assert service.path == runtime / "asr.sock"
        assert stat.S_IMODE(service.path.stat().st_mode) == 0o600
        snapshot = service.snapshot()
        assert snapshot["identity"] == before[0] == _expected(h, arm)
        assert snapshot["load_ns"] > 0 and snapshot["calls"] == []
        assert snapshot["warmup"]["index"] == -1
        assert snapshot["warmup"]["pcm_sha256"] == sha(bytes(64000))
        snapshot["identity"]["weights"].clear()
        async with rpc.client(service) as channel:
            request = rpc.request(h)
            send = h.stub(channel).Transcribe
            answer = await send(request, timeout=2)
            assert answer.model_id == "whisper-v3-turbo" and answer.text == rpc.SECRET
            with pytest.raises(grpc.aio.AioRpcError) as err:
                await send(rpc.request(h, mode=h.pb.STT_MODE_REVIEW), timeout=2)
            assert err.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            snapshot = await rpc.terminal_snapshot(service)
        assert snapshot["calls"][1]["status"] == "INVALID_ARGUMENT"
        assert snapshot["identity"] == before[0]
        assert snapshot["counts"] == dict(ok=1, error=1, pending=0, cancelled=0)
        assert snapshot["calls"][0]["text_sha256"] == sha(rpc.SECRET.encode())
        assert rpc.SECRET not in json.dumps(snapshot, ensure_ascii=False)
        assert h.calls == [
            (sha(bytes(64000)), decode.OPTIONS),
            (sha(request.pcm_f32le), decode.OPTIONS),
        ]
    assert service.snapshot() == snapshot
    assert [name for name, _ in h.events] == ["load", "warm", "decode", "unload"]
    lanes = {tid for _, tid in h.events}
    assert len(lanes) == 1 and threading.get_ident() not in lanes
    assert not list(runtime.iterdir()) and lab.attest(h.root, arm) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["warm", "backend", "unload", "vad", "environment"])
async def test_unload_on_invalid_backend_or_warmup_and_reject_failed_release(
    setup, runtime, monkeypatch, fault
):
    from nexa_ml.slot import SlotUnavailableError

    h = setup
    h.fail = fault
    if fault == "environment":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        failure, message = Invalid, "^fj_asr_environment$"
    elif fault == "vad":
        h.vad.write_bytes(b"changed")
        failure, message = SlotUnavailableError, "load failed"
    elif fault == "backend":
        failure, message = SlotUnavailableError, "load failed"
    elif fault == "warm":
        failure, message = grpc.aio.AioRpcError, "INTERNAL"
    else:
        failure, message = Invalid, "^wt136w_unload$"
    with pytest.raises(failure, match=message):
        async with lab.serve(h.root, runtime, "wla1"):
            assert fault == "unload"
    if fault in ("environment", "vad"):
        assert not h.events
    else:
        assert [k for k, _ in h.events].count("unload") == 1
    assert not list(runtime.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("arm", lab.ARMS)
async def test_substituting_identical_bytes_at_any_arm_is_detected_at_close(
    setup, runtime, arm
):
    h = setup
    target = h.paths[arm] / "model.bin"
    with pytest.raises(Invalid, match="^wt136w_changed$"):
        async with lab.serve(h.root, runtime, "wla2"):
            replacement = h.root / "new"
            images._write(replacement, target.read_bytes())
            os.replace(replacement, target)
    assert [k for k, _ in h.events] == ["load", "warm", "unload"]
    assert not list(runtime.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["load", "warm", "unload"])
async def test_cancellation_drains_native_work_before_giving_up_the_lane(
    setup, runtime, blocked
):
    h = setup
    h.block = blocked

    async def run():
        async with lab.serve(h.root, runtime, "wla1"):
            assert blocked == "unload"

    task = asyncio.create_task(run())
    try:
        assert await asyncio.to_thread(h.started.wait, 2)
        if blocked == "warm":
            assert (runtime / "asr.sock").is_socket()
        for _ in range(2):
            assert task.cancel()
            await asyncio.sleep(0)
            assert lab._ACTIVE.locked() and not task.done()
        if blocked == "warm":
            # The socket closes before the native warmup returns.
            async with asyncio.timeout(2):
                while list(runtime.iterdir()):
                    await asyncio.sleep(0)
        assert not list(runtime.iterdir())
        assert lab._ACTIVE.locked() and not task.done()
        assert h.events[-1][0] == blocked
        with (
            tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as other,
            pytest.raises(Invalid, match="^wt136w_busy$"),
        ):
            async with lab.serve(h.root, Path(other), "base"):
                pytest.fail("overlapping model loads")
    finally:
        h.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    expected = ["load", "unload"] if blocked == "load" else ["load", "warm", "unload"]
    assert [k for k, _ in h.events] == expected
    assert len({tid for _, tid in h.events}) == 1
    assert not lab._ACTIVE.locked() and not list(runtime.iterdir())


@pytest.mark.asyncio
async def test_cancelled_rpc_does_not_release_the_model_or_publish_a_result(
    setup, runtime
):
    h = setup
    h.block = "decode"
    exiting = asyncio.Event()

    async def run():
        async with lab.serve(h.root, runtime, "base") as service:
            async with rpc.client(service) as channel:
                call = h.stub(channel).Transcribe(rpc.request(h), timeout=4)
                assert await asyncio.to_thread(h.started.wait, 2)
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
                async with asyncio.timeout(2):
                    while not service.snapshot()["counts"]["cancelled"]:
                        await asyncio.sleep(0)
                snap = service.snapshot()
                assert snap["inflight"] == 1
                assert all(snap["calls"][0][k] is None for k in lab.asr.RESULT)
            exiting.set()

    task = asyncio.create_task(run())
    try:
        async with asyncio.timeout(3):
            await exiting.wait()
            while list(runtime.iterdir()):
                await asyncio.sleep(0)
        assert not task.done()
        assert [k for k, _ in h.events] == ["load", "warm", "decode"]
    finally:
        h.release.set()
        await task
    assert [k for k, _ in h.events] == ["load", "warm", "decode", "unload"]
    assert len({tid for _, tid in h.events}) == 1


@pytest.mark.asyncio
async def test_asset_replacement_during_native_load_stops_before_warmup(setup, runtime):
    h = setup
    h.block = "load"

    async def start():
        async with lab.serve(h.root, runtime, "wla1"):
            pytest.fail("served a replaced bundle")

    task = asyncio.create_task(start())
    try:
        assert await asyncio.to_thread(h.started.wait, 2)
        target = h.paths["wla1"] / "tokenizer.json"
        replacement = h.root / "identical"
        images._write(replacement, target.read_bytes())
        os.replace(replacement, target)
    finally:
        h.release.set()
    with pytest.raises(Invalid, match="^wt136w_changed$"):
        await task
    assert [k for k, _ in h.events] == ["load", "unload"]
    assert not list(runtime.iterdir())


@pytest.mark.asyncio
async def test_transient_config_change_cannot_be_hidden_by_the_final_snapshot(
    setup, runtime, monkeypatch
):
    expected = lab.worker.config(setup.root)
    readings = iter([expected, replace(expected, max_pending=2), expected])
    monkeypatch.setattr(lab.worker, "config", lambda _: next(readings))
    with pytest.raises(Invalid, match="^wt136w_config$"):
        async with lab.serve(setup.root, runtime, "base"):
            pytest.fail("served unrecorded queue limits")
    assert not setup.events and not list(runtime.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["cancel_load", "interruption"])
@pytest.mark.parametrize("fails", [False, True], ids=["success", "fails"])
async def test_native_load_outlives_its_waiter_without_losing_unload(
    setup, runtime, monkeypatch, fault, fails
):
    from nexa_ml.slot import ModelSlot, SlotUnavailableError

    class Stop(BaseException):
        pass

    h = setup
    h.block = "load"
    if fails:
        h.fail = "load"
    loading = None
    native_load = ModelSlot.load
    interrupted = asyncio.Event()

    async def track(lane):
        nonlocal loading
        loading = asyncio.current_task()
        await native_load(lane)

    class InterruptOnce:
        def __getattr__(self, key):
            return getattr(asyncio, key)

        async def wait(self, jobs):
            if not interrupted.is_set():
                assert await asyncio.to_thread(h.started.wait, 2)
                assert jobs == (loading,)
                interrupted.set()
                raise Stop
            return await asyncio.wait(jobs)

    monkeypatch.setattr(ModelSlot, "load", track)
    if fault == "interruption":
        monkeypatch.setattr(lab, "asyncio", InterruptOnce())

    async def run():
        async with lab.serve(h.root, runtime, "wla2"):
            pytest.fail("served after interruption")

    owner = asyncio.create_task(run())
    try:
        if fault != "interruption":
            assert await asyncio.to_thread(h.started.wait, 2)
            assert loading is not owner and loading.cancel("loading")
            # Observe completion without taking the child's exception from _drain.
            done, _ = await asyncio.wait({loading}, timeout=2)
            assert done and loading.cancelled()
        else:
            async with asyncio.timeout(2):
                await interrupted.wait()
        await asyncio.sleep(0)
        held = lab._ACTIVE.locked() and not owner.done()
    finally:
        h.release.set()
    done, _ = await asyncio.wait({owner}, timeout=2)
    assert done
    with pytest.raises(
        Stop if fault == "interruption" else asyncio.CancelledError
    ) as err:
        await owner
    if fault == "cancel_load":
        assert not owner.cancelling()
        assert err.value.__cause__ is None
        assert err.value.args == ("loading",)
    elif fails:
        assert isinstance(err.value.__cause__, SlotUnavailableError)
    expected = ["load"] if fails else ["load", "unload"]
    assert [kind for kind, _ in h.events] == expected
    assert held and not lab._ACTIVE.locked() and not list(runtime.iterdir())
    assert len({tid for _, tid in h.events}) == 1


@pytest.mark.asyncio
async def test_cancellation_while_stopping_rpc_does_not_interrupt_close(
    setup, runtime, monkeypatch
):
    from nexa_ml.server import BoundServer

    stopping, release = asyncio.Event(), asyncio.Event()
    stopped = False
    stop = BoundServer.stop

    async def delayed(bound, grace):
        nonlocal stopped
        stopping.set()
        try:
            await release.wait()
            stopped = True
        finally:
            await stop(bound, grace)

    async def run():
        async with lab.serve(setup.root, runtime, "base"):
            pass

    monkeypatch.setattr(BoundServer, "stop", delayed)
    task = asyncio.create_task(run())
    try:
        async with asyncio.timeout(2):
            await stopping.wait()
        task.cancel("shutdown")
        await asyncio.sleep(0)
        assert lab._ACTIVE.locked() and not task.done()
        assert [kind for kind, _ in setup.events] == ["load", "warm"]
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError, match="^shutdown$"):
        await task
    assert stopped and not list(runtime.iterdir()) and not lab._ACTIVE.locked()
    assert [kind for kind, _ in setup.events] == ["load", "warm", "unload"]


@pytest.mark.asyncio
async def test_cancel_during_bind_registers_stop_before_releasing_slot(
    setup, runtime, monkeypatch
):
    opening, release = asyncio.Event(), asyncio.Event()
    endpoint = lab.asr.endpoint
    phases = []

    @asynccontextmanager
    async def delayed(*args):
        async with endpoint(*args):
            opening.set()
            await release.wait()
            phases.append("bound")
            yield
        assert lab._ACTIVE.locked() and not list(runtime.iterdir())
        assert [kind for kind, _ in setup.events] == ["load"]
        phases.append("stopped")

    async def run():
        async with lab.serve(setup.root, runtime, "base"):
            pytest.fail("entered after cancellation")

    monkeypatch.setattr(lab.asr, "endpoint", delayed)
    task = asyncio.create_task(run())
    try:
        async with asyncio.timeout(2):
            await opening.wait()
        task.cancel("shutdown")
        await asyncio.sleep(0)
        assert lab._ACTIVE.locked() and not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError, match="^shutdown$"):
        await task
    assert phases == ["bound", "stopped"] and not lab._ACTIVE.locked()
    assert [kind for kind, _ in setup.events] == ["load", "unload"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_owner", [False, True])
async def test_child_cancellation_is_not_an_interruption_of_the_owner(cancel_owner):
    started, release = asyncio.Event(), asyncio.Event()

    async def child():
        started.set()
        await release.wait()
        raise asyncio.CancelledError("child")

    async def drain():
        await lab._drain(asyncio.create_task(child()))

    owner = asyncio.create_task(drain())
    await started.wait()
    if cancel_owner:
        assert owner.cancel("owner")
    release.set()
    with pytest.raises(asyncio.CancelledError) as err:
        await owner
    assert owner.cancelling() == int(cancel_owner)
    if cancel_owner:
        assert err.value.args == ("owner",)
        assert isinstance(err.value.__cause__, asyncio.CancelledError)
        assert err.value.__cause__.args == ("child",)
    else:
        assert err.value.__cause__ is None
        assert err.value.args == ("child",)
