"""Private detector replay with synthetic PCM, fake pinned files and a real gRPC UDS."""

import asyncio
import gc
import hashlib
import os
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
from conftest import GATE_TIMEOUT_S, Harness, pcm

from nexa_ml import wake_replay as wr
from nexa_ml.config import MlConfig
from nexa_ml.observability import InferenceTiming
from nexa_ml.pb import common_pb2, ml_pb2
from nexa_ml.review import ReplayRequest
from nexa_ml.runtime import MlRuntime
from nexa_ml.slot import SlotUnavailableError


class FakeOrt:
    """Record synthetic tensors by reference to check clearing after replay."""

    SessionOptions = SimpleNamespace

    def __init__(self, root: Path):
        self.root = root
        self.files = {
            "melspectrogram.onnx": root / "wakeword/melspectrogram.onnx",
            "embedding_model.onnx": root / "wakeword/embedding_model.onnx",
            "nexa.onnx": root / "wakeword/nexa.onnx",
            "probe-12.onnx": root.parent / "review-models/probe-12.onnx",
        }
        self.loaded = []
        self.names = []
        self.threads = []
        self.indices = {"nexa.onnx": [], "probe-12.onnx": []}
        self.buffers = []
        self.before_load = None
        self.before_run = None
        self.telemetry = True
        self.providers = ["CPUExecutionProvider"]
        self.zero = False
        self.bad = ""
        self.windows = {"nexa.onnx": 16, "probe-12.onnx": 12}

    def disable_telemetry_events(self):
        self.telemetry = False
        if self.before_load:
            self.before_load()

    def InferenceSession(self, data, options, providers):
        assert isinstance(data, bytes)
        name = data.decode()
        assert name in self.files
        assert options.inter_op_num_threads == options.intra_op_num_threads == 1
        assert not (self.telemetry or options.enable_profiling or options.enable_cpu_mem_arena)
        assert providers == ["CPUExecutionProvider"]
        self.loaded.append(name)
        self.threads.append(threading.current_thread().name)
        return SimpleNamespace(
            get_providers=lambda: self.providers,
            get_inputs=lambda: [SimpleNamespace(name=name, shape=[1, self.windows[name], 96])],
            run=lambda outputs, values: [self.run(name, values)],
        )

    def run(self, name, values):
        self.threads.append(threading.current_thread().name)
        self.names.append(name)
        (x,) = values.values()
        self.buffers.append(x)
        if self.before_run:
            self.before_run(name)
        if name == "melspectrogram.onnx":
            assert list(values) == ["input"]
            assert x.shape == (1, 480 + 1280)
            if self.names[-2:-1] != ["embedding_model.onnx"]:
                self.inputs = []
                self.histories = []
            self.inputs.append(x[0].copy())
            self.frames = len(self.inputs)
            start = (self.frames - 1) * 8 * 32
            out = np.arange(start, start + 8 * 32, dtype=np.float32).reshape(1, 1, 8, 32)
        elif name == "embedding_model.onnx":
            assert list(values) == ["input_1"]
            assert x.shape == (1, 76, 32, 1)
            self.histories.append(x[0].copy())
            out = np.full((1, 1, 1, 96), self.frames, dtype=np.float32)
        else:
            assert list(values) == [name]
            window = self.windows[name]
            end = int(x[0, -1, 0])
            assert x.shape == (1, window, 96)
            np.testing.assert_array_equal(x[0, :, 0], np.arange(end - window + 1, end + 1))
            self.indices[name].append(end)
            peak = end in (32, 34) if name == "nexa.onnx" else end == self.frames
            value = 0.0 if self.zero else (0.75 if peak else 0.25)
            return np.array([[np.nan if self.bad == name else value]], dtype=np.float32)
        if self.bad == name:
            out = out[..., :-1].copy()
        self.buffers.append(out)
        return out


@pytest.fixture
def ort(tmp_path, monkeypatch):
    adapter = FakeOrt(tmp_path.resolve() / "models")
    pins = {}
    for name, path in adapter.files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        pins[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(wr, "_PINS", pins)
    monkeypatch.setitem(sys.modules, "onnxruntime", adapter)
    return adapter


@pytest.fixture
def config(ort):
    return MlConfig(
        paths_models_dir=str(ort.root),
        models_dir=str(ort.root / "unrelated"),
        command_stt_device="cuda:0",
        ambient_stt_workers=1,
        ambient_stt_model="whisper-v3-turbo",
    )


@pytest.mark.parametrize("samples", [1, 1280, 1281, 12 * 16000])
def test_exact_frontend_per_head_window_and_first_maximum(ort, samples):
    model = wr.WakeReplay(ort.root)
    assert ort.telemetry and not ort.loaded
    signal = np.resize(np.array([-1.1, -0.5, 0.1, 0.5, 2.0], dtype=np.float32), samples)
    original = signal.copy()
    result = model.evaluate(signal)
    frames = (samples + 1279) // 1280 + 40
    assert result == wr.Peaks(0.75, 0.75, 2, frames - 30)
    assert result.recipe == "oww-p12-v1"
    expected = np.pad(
        np.trunc(np.clip(original, -1, 1) * 32767), (480 + 30 * 1280, 10 * 1280 + (-samples) % 1280)
    )
    assert len(ort.inputs) == frames
    for i, frame in enumerate(ort.inputs):
        np.testing.assert_array_equal(frame, expected[i * 1280 : i * 1280 + 1760])
    np.testing.assert_array_equal(signal, original)
    mel = np.arange(frames * 8 * 32, dtype=np.float32).reshape(-1, 32) / 10 + 2
    history = np.pad(mel, ((76, 0), (0, 0)), constant_values=1)
    slices = np.stack([history[i : i + 76] for i in range(8, len(mel) + 1, 8)])
    np.testing.assert_array_equal(np.stack(ort.histories), slices[..., None])
    for indices in ort.indices.values():
        assert indices == list(range(31, frames + 1))
    assert all(not array.any() for array in ort.buffers)
    ort.zero = True
    assert model.evaluate(np.zeros(1280, np.float32)) == wr.Peaks(0.0, 0.0, 1, 1)
    assert not any(frame.any() for frame in ort.inputs)
    assert len(ort.loaded) == 4


@pytest.mark.skipif(not hasattr(os, "O_PATH"), reason="Linux service directory traversal")
def test_search_only_ancestors_still_allow_verified_model_reads(ort, monkeypatch):
    original = os.open
    opened = []

    def confined_open(path, flags, *args, **kwargs):
        if flags & os.O_DIRECTORY:
            if not flags & os.O_PATH:
                raise PermissionError("directory listings unavailable")
            assert flags & os.O_NOFOLLOW
        else:
            assert flags & os.O_NOFOLLOW and not flags & os.O_PATH
            opened.append(path)
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", confined_open)
    assert wr.WakeReplay(ort.root).evaluate(np.zeros(1280, np.float32)) is not None
    assert opened == list(ort.files)


@pytest.mark.parametrize("case", ["missing", "symlink", "directory_link", "fifo", "relative", "traversal"])
def test_local_pinned_files_only(ort, case):
    root = ort.root
    probe = ort.files["probe-12.onnx"]
    if case == "missing":
        probe.unlink()
    elif case == "symlink":
        real = probe.with_suffix(".real")
        probe.rename(real)
        probe.symlink_to(real)
    elif case == "directory_link":
        real = root.with_name("real")
        root.rename(real)
        root.symlink_to(real, target_is_directory=True)
    elif case == "fifo":
        probe.unlink()
        os.mkfifo(probe)
    elif case == "relative":
        root = Path("relative")
    else:
        root = root / ".." / "models"
    assert wr.WakeReplay(root).evaluate(np.zeros(1280, np.float32)) is None
    assert ort.telemetry and not ort.loaded


@pytest.mark.parametrize("name", list(wr._PINS))
def test_every_hash_is_verified_before_ort_and_failure_is_cached(ort, name):
    replay = wr.WakeReplay(ort.root)
    ort.files[name].write_bytes(b"wrong")
    assert replay.evaluate(np.zeros(1, np.float32)) is None
    ort.files[name].write_bytes(name.encode())
    assert replay.evaluate(np.zeros(1, np.float32)) is None
    assert ort.telemetry and not ort.loaded


def test_rw18_qualification_covers_all_names_and_all_digest_digits():
    assert wr._warmup_qualified(dict(reversed(wr._PINS.items())))
    for name, pin in wr._PINS.items():
        for i, digit in enumerate(pin):
            changed = pin[:i] + ("0" if digit != "0" else "1") + pin[i + 1 :]
            assert not wr._warmup_qualified(wr._PINS | {name: changed})
        renamed = wr._PINS.copy()
        renamed[name + ".other"] = renamed.pop(name)
        assert not wr._warmup_qualified(renamed)


@pytest.mark.parametrize(
    "change", ["one_pin", "swapped_heads", "added_file", "restore_before_read", "restore_during_open"]
)
def test_rw18_new_verified_manifest_keeps_full_replay_only(ort, monkeypatch, change):
    # Independent seal for the synthetic fixture whose files contain their own names.
    monkeypatch.setattr(
        wr, "_WARMUP_MANIFEST_SHA256", "fd23f0555b6f7fb3c8c57aafcc96818a0835a6522b327bc7d2032b8c7f0f70fb"
    )
    qualified = wr._PINS.copy()
    assert wr._Models.open(ort.root, lambda: False)._reuse_warmup
    ort.loaded.clear()

    replacements = {"probe-12.onnx": b"nexa.onnx"}
    if change == "swapped_heads":
        replacements["nexa.onnx"] = b"probe-12.onnx"
    elif change == "added_file":
        replacements = {"extra.onnx": b"extra"}
    elif change == "restore_during_open":
        # Restoring the old pins after verification cannot qualify the new bytes.
        ort.before_load = lambda: wr._PINS.update(qualified)
    for name, data in replacements.items():
        path = ort.files.get(name, ort.root / "wakeword" / name)
        path.write_bytes(data)
        wr._PINS[name] = hashlib.sha256(data).hexdigest()

    def stop():
        if change == "restore_before_read":
            wr._PINS.update(qualified)
        return False

    lane = wr._Models.open(ort.root, stop)
    assert not lane._reuse_warmup
    assert wr.valid_base(lane.evaluate(np.zeros(1280, np.float32), lambda: False), 1280)
    assert ort.names.count("melspectrogram.onnx") == ort.names.count("embedding_model.onnx") == 41
    assert all(not b.any() for b in ort.buffers)

    # The extra file also has to pass verification before any session starts.
    ort.loaded.clear()
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        wr._Models.open(ort.root, lambda: False)
    assert not ort.loaded


def test_ort_receives_same_verified_bytes_even_if_file_is_replaced(ort):
    ort.before_load = lambda: ort.files["nexa.onnx"].write_bytes(b"changed")
    assert wr.WakeReplay(ort.root).evaluate(np.zeros(1280, np.float32)) is not None
    assert ort.loaded == list(ort.files)


@pytest.fixture
def replay_clock(monkeypatch):
    clock = SimpleNamespace(ns=5_000_000_000)
    monkeypatch.setattr(wr, "monotonic_ns", lambda: clock.ns)
    return clock


def fail_sessions(ort, monkeypatch, *failures):
    create = ort.InferenceSession
    attempts = []

    def session(data, options, providers):
        attempts.append(data.decode())
        if len(attempts) in failures:
            raise RuntimeError("private session failure")
        return create(data, options, providers)

    monkeypatch.setattr(ort, "InferenceSession", session)
    return attempts


def test_transient_session_failure_waits_for_another_review(ort, replay_clock, monkeypatch):
    replay = wr.WakeReplay(ort.root)
    signal = np.ones(1280, dtype=np.float32)
    attempts = fail_sessions(ort, monkeypatch, 3)
    first = list(ort.files)[:3]
    assert replay.evaluate(signal) is None
    assert attempts == first and not replay.warm and not ort.names
    replay_clock.ns += 59_999_999_999
    assert replay.evaluate(signal) is None
    assert attempts == first and not replay.warm
    replay_clock.ns += 1
    assert wr.valid_base(replay.evaluate(signal), signal.size)
    assert replay.warm and attempts == first + list(ort.files)
    assert wr.valid_base(replay.evaluate(signal), signal.size)
    assert attempts == first + list(ort.files)


def test_second_session_failure_exhausts_retry_even_after_a_long_wait(ort, replay_clock, monkeypatch):
    replay = wr.WakeReplay(ort.root)
    signal = np.zeros(1280, np.float32)
    attempts = fail_sessions(ort, monkeypatch, 1, 5)
    # Time spent in setup does not count towards the wait after failure.
    ort.before_load = lambda: setattr(replay_clock, "ns", replay_clock.ns + 1_000_000_000)
    assert replay.evaluate(signal) is None
    ort.before_load = None
    replay_clock.ns += 59_000_000_000
    assert replay.evaluate(signal) is None and len(attempts) == 1
    replay_clock.ns += 1_000_000_000
    assert replay.evaluate(signal) is None and len(attempts) == 5
    replay_clock.ns += 3_600_000_000_000
    assert replay.evaluate(signal) is None and len(attempts) == 5
    assert not replay.warm and not ort.names


@pytest.mark.parametrize("name", list(wr._PINS))
def test_retry_verifies_every_pin_before_any_session(ort, replay_clock, monkeypatch, name):
    replay = wr.WakeReplay(ort.root)
    attempts = fail_sessions(ort, monkeypatch, 4)
    signal = np.zeros(1, np.float32)
    assert replay.evaluate(signal) is None and attempts == list(ort.files)
    ort.files[name].write_bytes(b"changed")
    replay_clock.ns += 60_000_000_000
    assert replay.evaluate(signal) is None and attempts == list(ort.files)
    ort.files[name].write_bytes(name.encode())
    replay_clock.ns += 60_000_000_000
    assert replay.evaluate(signal) is None and attempts == list(ort.files)


@pytest.mark.parametrize("cause", ["disk", "assets", "setup", "constructor", "provider", "shape"])
def test_no_session_retry_for_other_load_failures(ort, replay_clock, monkeypatch, cause):
    def failed(*args, **kwargs):
        if cause == "constructor":
            raise ValueError
        if cause == "disk":
            raise OSError
        raise RuntimeError

    replay = wr.WakeReplay(ort.root)
    signal = np.zeros(1280, np.float32)
    with monkeypatch.context() as patch:
        if cause in ("disk", "assets"):
            patch.setattr(wr, "_verified", failed)
        elif cause == "setup":
            patch.setattr(ort, "before_load", failed)
        elif cause == "constructor":
            patch.setattr(ort, "InferenceSession", failed)
        elif cause == "provider":
            patch.setattr(ort, "providers", ["CUDAExecutionProvider"])
        else:
            patch.setitem(ort.windows, "nexa.onnx", 121)
        assert replay.evaluate(signal) is None
    replay_clock.ns += 120_000_000_000
    assert replay.evaluate(signal) is None and not replay.warm and not ort.names


@pytest.mark.parametrize("opened", [1, 3])
def test_interrupted_retry_stays_cold_and_does_not_consume_a_failure(ort, replay_clock, monkeypatch, opened):
    replay = wr.WakeReplay(ort.root)
    attempts = fail_sessions(ort, monkeypatch, 1)
    signal = np.zeros(1280, np.float32)
    assert replay.evaluate(signal) is None
    replay_clock.ns += 60_000_000_000
    # A request already cancelled at admission cannot claim the retry.
    assert replay.evaluate(signal, stop=lambda: True) is None and len(attempts) == 1

    # Cancel another request in the middle of rebuilding all four sessions.
    def cancel_slow_load():
        if len(attempts) != 1 + opened:
            return False
        replay_clock.ns += 61_000_000_000
        return True

    assert replay.evaluate(signal, stop=cancel_slow_load) is None
    partial = list(ort.files)[:1] + list(ort.files)[:opened]
    assert attempts == partial and not replay.warm
    assert replay.evaluate(signal) is None and attempts == partial
    replay_clock.ns += 59_999_999_999
    assert replay.evaluate(signal) is None and attempts == partial
    replay_clock.ns += 1
    assert wr.valid_base(replay.evaluate(signal), signal.size)
    assert replay.warm and attempts == partial + list(ort.files)
    assert replay._retry_at_ns is None


def test_interrupted_setup_can_retry_without_keeping_pcm_or_features(ort):
    replay = wr.WakeReplay(ort.root)
    cancelled = threading.Event()
    ort.before_load = cancelled.set
    signal = np.ones(1280, dtype=np.float32)
    assert replay.evaluate(signal, stop=cancelled.is_set) is None
    assert not ort.loaded
    cancelled.clear()
    ort.before_load = None
    assert replay.evaluate(signal, stop=cancelled.is_set) is not None
    refs = [weakref.ref(x) for x in [signal, *ort.buffers]]
    del signal
    ort.buffers.clear()
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("bad", [*wr._PINS, "wrong_provider", "shape", "missing_runtime"])
def test_no_partial_or_corrupt_peaks(ort, bad, monkeypatch):
    if bad == "wrong_provider":
        ort.providers = ["CUDAExecutionProvider"]
    elif bad == "shape":
        ort.windows["probe-12.onnx"] = 121
    elif bad == "missing_runtime":
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
    else:
        ort.bad = bad
    assert wr.WakeReplay(ort.root).evaluate(np.zeros(1280, np.float32)) is None
    assert all(not array.any() for array in ort.buffers)


def test_reject_improper_pcm_before_loading(ort):
    replay = wr.WakeReplay(ort.root)
    for x in (
        np.array([np.nan], np.float32),
        np.zeros(0, np.float32),
        np.zeros(192001, np.float32),
        np.zeros((1, 12), np.float32),
        np.zeros(1, np.int16),
    ):
        assert replay.evaluate(x) is None
    assert not ort.loaded


def request(mode=ml_pb2.STT_MODE_REVIEW):
    return ml_pb2.TranscribeRequest(pcm_f32le=pcm(0.1), sample_rate=16_000, mode=mode)


async def live(harness):
    for mode in (ml_pb2.STT_MODE_COMMAND, ml_pb2.STT_MODE_AMBIENT):
        result = await harness.stub.Transcribe(request(mode), timeout=1)
        assert not result.HasField("wake_replay")
    health = await harness.stub.GetHealth(common_pb2.Empty(), timeout=1)
    assert health.base.state == common_pb2.HEALTH_STATE_OK
    assert len(health.models) == 4


async def test_retry_only_on_private_review_never_on_trial_or_live(
    harness, ort, replay_clock, monkeypatch, caplog
):
    caplog.set_level("DEBUG", logger="nexa_ml.server")
    review = harness.runtime.review
    attempts = fail_sessions(ort, monkeypatch, 1)
    for _ in range(2):
        result = await harness.stub.Transcribe(request(), timeout=2)
        assert result.text == "review hola mundo" and not result.HasField("wake_replay")
    replay_clock.ns += 60_000_000_000
    await live(harness)
    trial = ReplayRequest(lambda: 1.0)
    signal = np.zeros(1280, np.float32)
    await review.trial_replay(signal, trial)
    assert trial.status == "not_ready" and trial.result is None
    assert review._wake.evaluate_rate(signal, 11, stop=lambda: False) is None
    assert len(attempts) == 1 and not review._permit.locked()
    result = await harness.stub.Transcribe(request(), timeout=2)
    assert result.text == "review hola mundo" and result.HasField("wake_replay")
    assert len(attempts) == 5 and not review._permit.locked()
    assert set(ort.threads) == set(harness.fakes.review.models[0].thread_names)
    assert "private session failure" not in caplog.text


async def test_only_private_success_runs_replay_on_whisper_thread(harness: Harness, ort, caplog):
    caplog.set_level("INFO", logger="nexa_ml.server")
    await live(harness)
    assert not ort.loaded
    harness.fakes.review.hook = lambda: ort.names.append("whisper")
    result = await harness.stub.Transcribe(request(), timeout=2)
    assert result.text == "review hola mundo" and result.HasField("wake_replay")
    observed = [r for r in caplog.records if getattr(r, "mode", None) == "review"]
    assert len(observed) == 1 and observed[0].replay_status == "ok"
    assert 0 <= observed[0].replay_ms <= observed[0].rpc_ms
    assert result.wake_replay == ml_pb2.WakeReplay(
        recipe="oww-p12-v1", primary_peak=0.75, probe_peak=0.75, primary_frame=2, probe_frame=12
    )
    assert ort.names[:2] == ["whisper", "melspectrogram.onnx"]
    assert set(ort.threads) == set(harness.fakes.review.models[0].thread_names)
    assert threading.current_thread().name not in ort.threads
    original = np.frombuffer(request().pcm_f32le, dtype="<f4")
    audio = np.concatenate([frame[480:] for frame in ort.inputs[30:]])
    np.testing.assert_array_equal(audio[: len(original)], np.trunc(original * 32767))
    ort.zero = True
    result = await harness.stub.Transcribe(request())
    assert result.wake_replay.HasField("primary_peak") and result.wake_replay.HasField("probe_peak")
    assert result.wake_replay.primary_peak == 0 and result.wake_replay.primary_frame == 1
    assert "review hola" not in caplog.text and "oww-p12" not in caplog.text
    await live(harness)


@pytest.mark.parametrize("error", ["files", "session", "inference"])
async def test_optional_errors_preserve_stt_and_never_log_payloads(harness, ort, caplog, error):
    def fail(*args):
        raise RuntimeError("private failure marker")

    if error == "files":
        ort.files["probe-12.onnx"].unlink()
    elif error == "session":
        ort.before_load = fail
    else:
        ort.before_run = fail
    for _ in range(2):
        result = await harness.stub.Transcribe(request(), timeout=2)
        assert result.text == "review hola mundo" and not result.HasField("wake_replay")
        assert result.model_id == "whisper-large-v3-int8-cpu"
        assert result.avg_logprob == pytest.approx(-0.2)
    assert "private failure marker" not in caplog.text
    assert all(not array.any() for array in ort.buffers)
    await live(harness)


async def test_optional_output_errors_do_not_lose_transcript(harness: Harness, ort, caplog, monkeypatch):
    caplog.set_level("INFO", logger="nexa_ml.server")
    monkeypatch.delattr(ml_pb2, "WakeReplay")
    result = await harness.stub.Transcribe(request(), timeout=2)
    assert result.text == "review hola mundo" and not result.HasField("wake_replay")
    assert "replay_status=invalid_output" in caplog.text
    assert "review hola" not in caplog.text


async def test_failed_whisper_or_expired_request_never_loads_replay(harness, ort):
    def fail():
        raise RuntimeError

    harness.fakes.review.hook = fail
    with pytest.raises(grpc.aio.AioRpcError):
        await harness.stub.Transcribe(request(), timeout=2)
    harness.fakes.review.hook = None
    review = harness.runtime.review
    options = review.options(language="es", beam_size=1, initial_prompt="", hotwords="")
    audio = np.zeros(1280, np.float32)
    expired = ReplayRequest(lambda: 0.0)
    with pytest.raises(SlotUnavailableError, match="review deadline"):
        await review.transcribe(audio, options, timing=InferenceTiming(), replay=expired)
    assert expired.result is None and expired.status == "deadline"
    short = ReplayRequest(lambda: 0.01)
    result = await review.transcribe(audio, options, timing=InferenceTiming(), replay=short)
    assert result.text and short.result is None
    assert not ort.loaded


@pytest.mark.parametrize("phase", ["stt", "load", "mel", "timeout", "close"])
async def test_cancellation_and_timeout_hold_native_permit_without_more_inference(
    harness, ort, phase, monkeypatch
):
    entered, release = threading.Event(), threading.Event()

    def block(*args):
        entered.set()
        assert release.wait(GATE_TIMEOUT_S)

    if phase == "stt":
        harness.fakes.review.hook = block
    elif phase == "load":
        ort.before_load = block
    else:
        ort.before_run = block
    if phase == "timeout":
        monkeypatch.setattr("nexa_ml.review._REPLAY_MAX_S", 0.1)
    review = harness.runtime.review
    call = harness.stub.Transcribe(request(), timeout=3)
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if phase == "timeout":
            result = await call
            assert result.text and not result.HasField("wake_replay")
        elif phase == "close":
            review.close()
        else:
            assert call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        await live(harness)
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await harness.stub.Transcribe(request(), timeout=1)
        expected = grpc.StatusCode.UNAVAILABLE if phase == "close" else grpc.StatusCode.RESOURCE_EXHAUSTED
        assert exc.value.code() == expected
    finally:
        release.set()
    if phase == "close":
        assert not (await call).HasField("wake_replay")
        await review.wait_closed()
    async with asyncio.timeout(2):
        while review._permit.locked():
            await asyncio.sleep(0.005)
    if phase in ("stt", "load"):
        assert not ort.loaded
    else:
        assert ort.names == ["melspectrogram.onnx"]
    assert all(not array.any() for array in ort.buffers)


def test_no_worker_replay_without_offline_paths(ort, fakes):
    for config in (
        MlConfig(models_dir=str(ort.root)),
        MlConfig(paths_models_dir=str(ort.root), offline=False),
    ):
        runtime = MlRuntime(config, fakes.loaders(config.ambient_stt_workers))
        try:
            assert runtime.review._wake is None
        finally:
            runtime.close()
    assert not ort.loaded
