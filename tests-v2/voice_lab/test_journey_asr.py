"""FJ1-R. Live Unix transport and worker, synthetic frames and a fake CT2 engine."""

import asyncio
import json
import os
import stat
import struct
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace as Obj

import grpc
import pytest

import journey_asr as app
import journey_asr_worker as worker
from experiment import Invalid
from verifier_io import sha

SECRET = "centinela-ñ-⏲"
SCORES = (1.123456789, -0.321456789, 0.70000001)


@pytest.fixture()
def runtime():
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as path:
        yield Path(path)


@pytest.fixture()
def harness(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(worker.WORKER.parent))
    for key, value in worker.ENV.items():
        monkeypatch.setenv(key, value)
    from nexa_ml.pb import ml_pb2 as pb, ml_pb2_grpc

    root = tmp_path.resolve()
    bundle = root / "assets/models" / worker.MODEL
    bundle.mkdir(parents=True)
    for name in ("model.bin", "config.json", "tokenizer.json"):
        (bundle / name).touch()
    h = Obj(
        root=root,
        pb=pb,
        stub=ml_pb2_grpc.MlServiceStub,
        lane=[],
        decodes=[],
        loads=0,
        unloads=0,
        weights=0,
        backend="cuda",
        fail=None,
        started=threading.Event(),
        release=threading.Event(),
    )

    def weights(path):
        assert path == root
        h.weights += 1
        return {"checked": 1 if h.fail != "drift" else 2}

    def whisper(path, **options):
        h.loads += 1
        h.lane.append(threading.get_ident())
        if h.fail == "load_block":
            h.started.set()
            if not h.release.wait(timeout=5):
                raise RuntimeError(SECRET)
        assert path == str(root / "assets/models" / worker.MODEL)
        assert options == dict(
            device="cuda",
            device_index=0,
            compute_type="float16",
            download_root=str(root / "assets/models"),
            local_files_only=True,
        )

        def unload():
            h.lane.append(threading.get_ident())
            h.unloads += 1
            if h.fail == "unload":
                raise RuntimeError(SECRET)

        def transcribe(audio, **opts):
            h.lane.append(threading.get_ident())
            h.decodes.append((sha(audio.tobytes()), opts))
            if h.fail == "decode":
                raise RuntimeError(SECRET)
            if h.fail == "block":
                h.started.set()
                if not h.release.wait(timeout=5):
                    raise RuntimeError(SECRET)
            if not audio.any():
                return [], None
            return [
                Obj(
                    text=SECRET,
                    compression_ratio=SCORES[0],
                    avg_logprob=SCORES[1],
                    no_speech_prob=SCORES[2],
                )
            ], None

        return Obj(
            model=Obj(
                device=h.backend,
                device_index=[0],
                compute_type="float16",
                is_multilingual=True,
                unload_model=unload,
            ),
            transcribe=transcribe,
        )

    monkeypatch.setattr(worker.si, "weights", weights)
    monkeypatch.setattr(
        worker, "metadata", Obj(version=lambda k: worker.nbest.PINS.get(k, "test"))
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=whisper))
    return h


def request(h, **kwargs):
    data = dict(
        sample_rate=16000,
        language="es",
        mode=h.pb.STT_MODE_COMMAND,
        pcm_f32le=struct.pack("<fff", 0.5, -0.25, 0.99),
        beam_size=5,
    )
    return h.pb.TranscribeRequest(**(data | kwargs))


def client(service):
    return grpc.aio.insecure_channel(f"unix:{service.path}")


async def terminal_snapshot(service):
    """Wait for the handler's terminal record after the client sees a status."""
    # context.abort can deliver a client error before the handler unwinds.
    # Only wait for accounting, never for a particular verdict or count.
    async with asyncio.timeout(2):
        while True:
            snap = service.snapshot()
            if not snap["counts"]["pending"] and all(
                row["elapsed_ns"] is not None for row in snap["calls"]
            ):
                return snap
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("crash", [False, True], ids=["reject", "internal"])
async def test_client_error_can_precede_server_accounting(
    runtime, harness, monkeypatch, crash
):
    h = harness
    original = app.Service._transcribe
    aborted = asyncio.Event()
    release = asyncio.Event()

    async def delayed(service, payload, context):
        async def abort(*args):
            try:
                await context.abort(*args)
            except grpc.aio.AbortError:
                aborted.set()
                await release.wait()
                raise

        return await original(service, payload, Obj(abort=abort, code=context.code))

    async def fail(request, context):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(app.Service, "_transcribe", delayed)
    async with app.serve(h.root, runtime) as service, client(service) as channel:
        # A direct exception sets INTERNAL before abort, but the timer is
        # only committed in finally. A validation rejection starts PENDING.
        if crash:
            monkeypatch.setattr(service, "_adapter", Obj(Transcribe=fail))
        mode = h.pb.STT_MODE_COMMAND if crash else h.pb.STT_MODE_REVIEW
        code = grpc.StatusCode.INTERNAL if crash else grpc.StatusCode.INVALID_ARGUMENT
        try:
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await h.stub(channel).Transcribe(request(h, mode=mode), timeout=2)
            assert exc.value.code() == code and SECRET not in exc.value.details()
            async with asyncio.timeout(2):
                await aborted.wait()
            early = service.snapshot()
            assert early["counts"]["pending"] == int(not crash)
            assert early["calls"][0]["status"] == ("INTERNAL" if crash else "PENDING")
            assert early["calls"][0]["elapsed_ns"] is None
            # The handler cannot finish before this task yields to the loop.
            release.set()
            snap = await terminal_snapshot(service)
        finally:
            release.set()
        assert snap["counts"] == dict(ok=0, error=1, cancelled=0, pending=0)
        assert snap["calls"][0]["status"] == code.name
        assert snap["calls"][0]["elapsed_ns"] is not None
        assert len(h.decodes) == 1


@pytest.mark.asyncio
async def test_real_uds_two_clients_one_slot_and_no_text(runtime, harness):
    h = harness
    async with app.serve(h.root, runtime) as service:
        path = runtime / "asr.sock"
        info = path.lstat()
        assert service.path == path and stat.S_ISSOCK(info.st_mode)
        assert info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o600
        snap = service.snapshot()
        assert snap["warmup"]["pcm_sha256"] == sha(bytes(16000 * 4))
        assert snap["warmup"]["status"] == "OK" and snap["warmup"]["index"] == -1
        assert snap["calls"] == [] and snap["inflight"] == 0 and snap["load_ns"] > 0
        assert (
            snap["identity"]["model_id"] == worker.MODEL
            and not snap["identity"]["vad_filter"]
        )
        assert snap["identity"]["weights"] == worker.si.TURBO
        for i in range(2):
            async with client(service) as channel:
                req = request(h, pcm_f32le=struct.pack("<ff", 0.25, i / 16))
                answer = await h.stub(channel).Transcribe(req, timeout=3)
                assert answer.text == SECRET and answer.model_id == worker.MODEL
                snapshot = service.snapshot()
                assert snapshot["counts"] == dict(
                    ok=i + 1, error=0, cancelled=0, pending=0
                )
                row = snapshot["calls"][i]
                assert row["status"] == "OK" and row["index"] == i
                assert (
                    row["pcm_bytes"] == 8
                    and row["pcm_sha256"] == sha(req.pcm_f32le) == h.decodes[-1][0]
                )
                assert row["text_sha256"] == sha(answer.text.encode())
                assert row["worker_ms"] == answer.latency_ms and row["elapsed_ns"] > 0
                assert (
                    row["initial_prompt_sha256"] == row["hotwords_sha256"] == sha(b"")
                )
                assert (
                    row["language"] == "es"
                    and row["beam_size"] == 5
                    and row["sample_rate"] == 16000
                )
                assert row["mode"] == h.pb.STT_MODE_COMMAND
                assert tuple(row[k] for k in app.QUALITY) == struct.unpack(
                    "<fff", struct.pack("<fff", *SCORES)
                )
                assert all(row[k] == getattr(answer, k) for k in app.QUALITY)
                assert SECRET not in json.dumps(
                    snapshot, ensure_ascii=False, allow_nan=False
                )
        assert snap["calls"] == []
        snapshot["calls"][0]["status"] = "modified"
        snapshot["identity"]["weights"].clear()
        assert service.snapshot()["calls"][0]["status"] == "OK"
        assert service.snapshot()["identity"]["weights"] == worker.si.TURBO
        for name in ("input.json", "receipts.jsonl"):
            (runtime / name).touch()
    assert sorted(p.name for p in runtime.iterdir()) == ["input.json", "receipts.jsonl"]
    assert h.loads == h.unloads == 1 and h.weights == 2
    assert (
        len(h.decodes) == 3
        and len(set(h.lane)) == 1
        and h.lane[0] != threading.get_ident()
    )
    for _, opts in h.decodes:
        assert (
            opts["language"] == "es"
            and opts["beam_size"] == 5
            and not opts["vad_filter"]
        )
        assert opts["temperature"] == 0.0 and not opts["condition_on_previous_text"]
        assert opts["initial_prompt"] is None and not opts.get("hotwords")


@pytest.mark.asyncio
async def test_only_command_and_bad_inputs_stay_out_of_model(runtime, harness):
    h = harness
    async with app.serve(h.root, runtime) as service, client(service) as channel:
        tx = h.stub(channel).Transcribe
        for kwargs in (
            dict(mode=h.pb.STT_MODE_AMBIENT),
            dict(mode=h.pb.STT_MODE_REVIEW),
            dict(mode=h.pb.STT_MODE_SIGNAL_TRIAL),
            dict(beam_size=0),
            dict(language=SECRET),
            dict(initial_prompt=SECRET),
            dict(hotwords=SECRET),
            dict(include_trial_voice=True),
            dict(include_wake_rates=True),
            dict(sample_rate=8000),
            dict(pcm_f32le=b"a"),
            dict(pcm_f32le=struct.pack("<f", float("nan"))),
        ):
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await tx(request(h, **kwargs), timeout=2)
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        malformed = channel.unary_unary("/nexa.v1.MlService/Transcribe")
        for bad in (b"\xff", request(h).SerializeToString() + b"\xe0\x12\x01"):
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await malformed(bad, timeout=2)
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        reload = channel.unary_unary("/nexa.v1.MlService/ReloadModel")
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await reload(b"", timeout=2)
        assert exc.value.code() == grpc.StatusCode.UNIMPLEMENTED
        snap = await terminal_snapshot(service)
        assert snap["counts"] == dict(ok=0, error=14, cancelled=0, pending=0)
        assert all(
            r["status"] == "INVALID_ARGUMENT" and all(r[k] is None for k in app.RESULT)
            for r in snap["calls"]
        )
        assert len(h.decodes) == 1 and SECRET not in json.dumps(
            snap, ensure_ascii=False
        )


@pytest.mark.asyncio
async def test_transport_failure_does_not_invent_a_score(runtime, harness):
    h = harness
    async with app.serve(h.root, runtime) as service, client(service) as channel:
        h.fail = "decode"
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await h.stub(channel).Transcribe(request(h), timeout=2)
        assert (
            exc.value.code() == grpc.StatusCode.INTERNAL
            and SECRET not in exc.value.details()
        )
        row = (await terminal_snapshot(service))["calls"][0]
        assert row["status"] == "INTERNAL" and all(row[k] is None for k in app.RESULT)
        h.fail = None
        await h.stub(channel).Transcribe(request(h), timeout=2)
        assert service.snapshot()["counts"] == dict(
            ok=1, error=1, cancelled=0, pending=0
        )


@pytest.mark.asyncio
async def test_cancelled_client_does_not_release_the_native_lane(runtime, harness):
    h = harness
    async with app.serve(h.root, runtime) as service, client(service) as channel:
        try:
            h.fail = "block"
            rpc = h.stub(channel).Transcribe(request(h), timeout=4)
            assert await asyncio.to_thread(h.started.wait, 2)
            assert service.snapshot()["counts"]["pending"] == 1
            rpc.cancel()
            with pytest.raises(asyncio.CancelledError):
                await rpc
            async with asyncio.timeout(2):
                while not service.snapshot()["counts"]["cancelled"]:
                    await asyncio.sleep(0.002)
            snap = service.snapshot()
            assert snap["calls"][0]["status"] == "CANCELLED" and snap["inflight"] == 1
            h.fail = None
            second = h.stub(channel).Transcribe(request(h), timeout=2)
            async with asyncio.timeout(1):
                while not service.snapshot()["counts"]["pending"]:
                    await asyncio.sleep(0.002)
            assert len(h.decodes) == 2
        finally:
            h.release.set()
        await second
        assert service.snapshot()["counts"] == dict(
            ok=1, error=0, cancelled=1, pending=0
        )
    assert h.unloads == 1


@pytest.mark.asyncio
async def test_own_path_only_and_empty_directory_required(runtime, harness):
    h = harness
    path = runtime / "asr.sock"
    path.write_text("prior")
    with pytest.raises(Invalid, match="fj_asr_private"):
        async with app.serve(h.root, runtime):
            pytest.fail("accepted pre-existing name")
    assert path.read_text() == "prior" and h.loads == 0
    path.unlink()
    runtime.chmod(0o755)
    with pytest.raises(Invalid, match="fj_asr_private"):
        async with app.serve(h.root, runtime):
            pytest.fail("accepted public directory")
    runtime.chmod(0o700)
    async with app.serve(h.root, runtime):
        path.unlink()
        path.write_text("successor")
    assert path.read_text() == "successor" and list(runtime.iterdir()) == [path]


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["backend", "decode", "unload", "drift"])
async def test_abort_warmup_failure_or_drift_without_leaking_socket(
    runtime, harness, fault
):
    h = harness
    if fault == "backend":
        h.backend = "cpu"
    if fault == "decode":
        h.fail = fault
    from nexa_ml.slot import SlotUnavailableError

    with pytest.raises((SlotUnavailableError, grpc.aio.AioRpcError, Invalid)):
        async with app.serve(h.root, runtime):
            assert fault in ("unload", "drift")
            h.fail = fault
    assert not list(runtime.iterdir()) and h.unloads == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("key", list(worker.ENV))
async def test_offline_and_gpu_flags_required_before_loading(
    runtime, harness, monkeypatch, key
):
    monkeypatch.delenv(key)
    with pytest.raises(Invalid, match="fj_asr_environment"):
        async with app.serve(harness.root, runtime):
            pytest.fail("unsealed environment")
    assert harness.loads == 0 and harness.weights == 0 and not list(runtime.iterdir())


@pytest.mark.asyncio
async def test_cancel_startup_still_unloads_the_gpu_lane(runtime, harness):
    h = harness
    h.fail = "load_block"

    async def start():
        async with app.serve(h.root, runtime):
            pytest.fail("served a cancelled startup")

    task = asyncio.create_task(start())
    try:
        assert await asyncio.to_thread(h.started.wait, 2)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        h.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert h.loads == h.unloads == 1 and not list(runtime.iterdir())


@pytest.mark.asyncio
async def test_never_falls_back_to_cached_hub_name(runtime, harness):
    from nexa_ml.slot import SlotUnavailableError

    (harness.root / "assets/models" / worker.MODEL / "tokenizer.json").unlink()
    with pytest.raises(SlotUnavailableError):
        async with app.serve(harness.root, runtime):
            pytest.fail("loaded missing bundle")
    assert harness.loads == 0 and not list(runtime.iterdir())


def test_check_cli_records_only_a_silent_call(harness, monkeypatch, capsys):
    args = ["journey_asr.py", str(harness.root)]
    monkeypatch.setattr(sys, "argv", [*args, "--preflight"])
    assert app.main() == 0 and harness.loads == 0
    identity = json.loads(capsys.readouterr().out)
    assert identity["weights"] == worker.si.TURBO
    monkeypatch.setattr(sys, "argv", args)
    assert app.main() == 0
    output = capsys.readouterr()
    result = json.loads(output.out)
    assert result["calls"] == [] and result["warmup"]["pcm_bytes"] == 64000
    assert result["identity"]["sources"] == identity["sources"]
    assert (
        harness.loads == harness.unloads == 1 and SECRET not in output.err + output.out
    )


def test_cli_rejects_unpinned_software_before_loading(harness, monkeypatch, capsys):
    monkeypatch.setattr(worker, "metadata", Obj(version=lambda k: SECRET))
    monkeypatch.setattr(
        sys, "argv", ["journey_asr.py", str(harness.root), "--preflight"]
    )
    assert app.main() == 1 and harness.loads == harness.weights == 0
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "FJ1-R ASR fj_asr_packages\n"
