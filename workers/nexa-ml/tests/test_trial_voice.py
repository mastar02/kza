"""Synthetic, model-free contract checks for the isolated activity diagnostic."""

import gc
import hashlib
import os
import sys
import weakref
from dataclasses import FrozenInstanceError, astuple, fields
from types import SimpleNamespace

import numpy as np
import pytest

from nexa_ml import trial_voice as tv

FRAME = 1280
DATA = b"synthetic-local-export"


def live():
    return False


def signal(n=FRAME):
    return np.full(n, 0.125, np.float32)


class FakeOrt:
    SessionOptions = SimpleNamespace

    def __init__(self, root):
        self.root = root
        self.file = root / "vad/silero_vad.onnx"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(DATA)
        self.inputs = [
            SimpleNamespace(name="input", shape=[None, None]),
            SimpleNamespace(name="sr", shape=[]),
            SimpleNamespace(name="state", shape=[2, None, 128]),
        ]
        self.loads = []
        self.calls = []
        self.buffers = []
        self.telemetry = True
        self.providers = ["CPUExecutionProvider"]
        self.scores = []
        self.alter = None

    def disable_telemetry_events(self):
        self.telemetry = False

    def InferenceSession(self, data, opts, providers):
        self.loads.append((data, opts, providers))
        return self

    def get_inputs(self):
        return self.inputs

    def get_providers(self):
        return self.providers

    def run(self, names, feeds):
        self.buffers.extend(feeds.values())
        window, state, rate = feeds["input"], feeds["state"], feeds["sr"]
        self.calls.append((names, window.copy(), state.copy(), rate.copy()))
        score = self.scores.pop(0) if self.scores else 0.5
        outputs = [np.array([[score]], np.float32), np.full_like(state, state.item(0) + 1)]
        if self.alter:
            outputs = self.alter(outputs)
        self.buffers.extend(outputs)
        return outputs

    def assert_cleared(self):
        assert all(not np.any(a) for a in self.buffers if isinstance(a, np.ndarray))


@pytest.fixture
def ort(tmp_path, monkeypatch):
    fake = FakeOrt(tmp_path.resolve() / "models")
    monkeypatch.setattr(tv, "_MODEL_BYTES", len(DATA))
    monkeypatch.setattr(tv, "_MODEL_SHA", hashlib.sha256(DATA).hexdigest())
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return fake


@pytest.mark.parametrize("shape", [[], [1], [-1], [None], ["batch"]])
def test_chunk_history_rate_cold_restart_and_no_input_alias(ort, shape):
    ort.inputs[1].shape = shape
    lane = tv.TrialVoice(str(ort.root))
    assert lane._session is None and not ort.loads
    n = 4 * FRAME - 1
    pcm = (np.arange(n, dtype=np.float32) + 111) / 32768
    original = pcm.copy()
    pcm.setflags(write=False)
    source = weakref.ref(pcm)
    below = np.nextafter(np.float32(0.5), np.float32(0))
    for _ in range(2):
        ort.calls.clear()
        ort.scores = [0.5, 0.1, below, 0.0, below, 0.1, 0.9]
        result = lane.evaluate(pcm, stop=live)
        assert result == tv.Activity(3, 2, 2, 1, tv.Bounds(1, 3, 1, 3))
        assert [f.name for f in fields(result)] == ["frames", "voiced", "strong", "longest", "bounds"]
        assert [f.name for f in fields(result.bounds)] == ["first", "last", "first_strong", "last_strong"]
        assert all(type(v) is int for v in (*astuple(result)[:-1], *astuple(result.bounds)))
        with pytest.raises(FrozenInstanceError):
            result.frames = 0
        assert len(ort.calls) == 7
        extended = np.concatenate((np.zeros(64, np.float32), pcm))
        for j, (names, window, state, rate) in enumerate(ort.calls):
            assert names == ["output", "stateN"]
            assert window.shape == (1, 576) and window.dtype == np.float32
            np.testing.assert_array_equal(window[0], extended[512 * j : 512 * j + 576])
            assert state.shape == (2, 1, 128) and state.dtype == np.float32
            assert np.all(state == j)
            assert rate.dtype == np.int64 and rate.item() == 16000
            assert rate.shape == ((1,) if shape else ())
        ort.assert_cleared()
        np.testing.assert_array_equal(pcm, original)
    assert lane._session is ort
    ((data, opts, providers),) = ort.loads
    assert data == DATA and providers == ["CPUExecutionProvider"]
    assert opts.inter_op_num_threads == opts.intra_op_num_threads == 1
    assert not (
        ort.telemetry or opts.enable_profiling or opts.enable_mem_pattern or opts.enable_cpu_mem_arena
    )
    assert opts.log_severity_level == 4
    del pcm
    gc.collect()
    assert source() is None


def test_floor_and_odd_frame_pending_samples_are_used_only_for_energy(ort):
    lane = tv.TrialVoice(ort.root)
    pcm = np.zeros(FRAME, np.float32)
    pcm[1024:] = 0.125
    assert lane.evaluate(pcm, stop=live) == tv.Activity(1, 1, 1, 1, tv.Bounds(1, 1, 1, 1))
    assert len(ort.calls) == 2 and all(not c[1].any() for c in ort.calls)
    ort.calls.clear()
    assert lane.evaluate(np.zeros(112_000, np.float32), stop=live) == tv.Activity(
        87, 87, 0, 0, tv.Bounds(1, 87, 0, 0)
    )
    assert len(ort.calls) == 217
    ort.assert_cleared()


def test_f32_rounding_of_rms_counts_exact_threshold_and_both_kinds_of_break(ort):
    # Adjacent sums of squares in S16 units produce the last f32 below
    # 0.006 and the first rounded up to that f32, respectively.
    low = np.zeros(FRAME, np.float32)
    high = low.copy()
    low[:7] = np.array([7034, 29, 4, 2, 1, 1, 1], np.float32) / 32768
    high[:5] = np.array([7034, 29, 4, 2, 2], np.float32) / 32768
    pcm = np.concatenate([high, high, low, high, high, high, high, high])
    # 2,3,2,3,2,3,2,3 windows. A low VAD in the seventh frame breaks the second run.
    ort.scores = [0.5] * 15 + [0.4] * 2 + [0.5, 0.0, 0.0]
    assert tv.TrialVoice(ort.root).evaluate(pcm, stop=live) == tv.Activity(8, 7, 6, 3, tv.Bounds(1, 8, 1, 8))
    assert not ort.scores
    ort.assert_cleared()


def test_all_s16_codes_and_rejection_before_load_including_invalid_tail(ort):
    lane = tv.TrialVoice(ort.root)
    invalid = [
        None,
        [],
        signal(1279),
        signal(112001),
        signal().astype(np.float64),
        signal().astype(np.int16),
        signal().astype(">f4"),
        signal()[None, :],
        signal(FRAME * 2)[::2],
    ]
    for bad in [np.nan, np.inf, -np.inf, -1.5, 1.0, -0.0, 0.1, 1 / 65536]:
        pcm = signal(FRAME + 1)
        pcm[-1] = bad
        invalid.append(pcm)
    for item in invalid:
        assert lane.evaluate(item, stop=live) is None
    assert not ort.loads and ort.telemetry
    pcm = np.arange(-32768, 32768, dtype=np.float32) / 32768
    assert lane.evaluate(pcm, stop=live) == tv.Activity(51, 51, 51, 51, tv.Bounds(1, 51, 1, 51))
    ort.assert_cleared()


@pytest.mark.parametrize(
    "mode", ["pin", "size", "missing", "link", "parent", "root", "dotdot", "uri", "dir", "fifo", "ort"]
)
def test_only_local_verified_bytes(ort, mode, monkeypatch):
    root = ort.root
    if mode in {"link", "parent", "root"}:
        src = {"link": ort.file, "parent": ort.file.parent, "root": root}[mode]
        target = src.rename(src.with_name("elsewhere"))
        src.symlink_to(target)
    elif mode in {"dir", "fifo", "missing"}:
        ort.file.unlink()
        if mode == "dir":
            ort.file.mkdir()
        if mode == "fifo":
            os.mkfifo(ort.file)
    elif mode == "pin":
        ort.file.write_bytes(DATA[::-1])
    elif mode == "size":
        ort.file.write_bytes(DATA + b"!")
    elif mode == "dotdot":
        root = root / ".." / root.name
    elif mode == "uri":
        root = root.as_uri()
    else:
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert tv.TrialVoice(root).evaluate(signal(), stop=live) is None
    assert not ort.loads


def test_session_gets_the_verified_bytes_despite_replacement(ort, monkeypatch):
    monkeypatch.setattr(ort, "disable_telemetry_events", lambda: ort.file.write_bytes(DATA[::-1]))
    assert tv.TrialVoice(ort.root).evaluate(signal(), stop=live) == tv.Activity(
        1, 1, 1, 1, tv.Bounds(1, 1, 1, 1)
    )
    assert ort.loads[0][0] == DATA


@pytest.mark.parametrize("mode", ["provider", "duplicate", "missing", "unknown", "shape", "rank"])
def test_model_contract_before_first_inference(ort, mode):
    if mode == "provider":
        ort.providers.insert(0, "CUDAExecutionProvider")
    elif mode == "duplicate":
        ort.inputs.append(ort.inputs[0])
    elif mode == "missing":
        ort.inputs.pop()
    elif mode == "unknown":
        ort.inputs[0].name = "invalid"
    else:
        ort.inputs[1].shape = [2] if mode == "shape" else [1, 1]
    lane = tv.TrialVoice(ort.root)
    assert lane.evaluate(signal(), stop=live) is None
    assert lane._session is None and not ort.calls


@pytest.mark.parametrize(
    "mode", ["nan", "negative", "high", "dtype", "many", "state", "size", "type", "extra", "throw"]
)
def test_bad_last_call_aborts_all_and_never_logs_or_carries_state(ort, mode, caplog, capsys):
    lane = tv.TrialVoice(ort.root)

    def invalid(outputs):
        if len(ort.calls) < 5:
            return outputs
        if mode == "throw":
            raise RuntimeError("private-error-marker")
        if mode == "extra":
            return [*outputs, np.ones(1, np.float32)]
        if mode == "state":
            outputs[1][0, 0, 0] = np.inf
        elif mode == "type":
            outputs[1] = outputs[1].astype(np.float64)
        elif mode == "size":
            outputs[1] = outputs[1].ravel()[:-1]
        elif mode == "many":
            outputs[0] = np.ones(2, np.float32)
        elif mode == "dtype":
            outputs[0] = outputs[0].astype(np.float64)
        else:
            outputs[0].fill({"nan": np.nan, "negative": -0.1, "high": 1.1}[mode])
        return outputs

    ort.alter = invalid
    pcm = signal(2 * FRAME)
    assert lane.evaluate(pcm, stop=live) is None
    assert len(ort.calls) == 5
    ort.assert_cleared()
    assert not caplog.records and not any(capsys.readouterr())
    ort.alter = None
    assert lane.evaluate(pcm, stop=live) == tv.Activity(2, 2, 2, 2, tv.Bounds(1, 2, 1, 2))
    assert not ort.calls[5][2].any()
    ort.assert_cleared()


def test_cancel_at_each_load_and_run_boundary_even_after_last_inference(ort):
    pcm = signal(2 * FRAME)
    never = 0

    def count():
        nonlocal never
        never += 1
        return False

    assert tv.TrialVoice(ort.root).evaluate(pcm, stop=count) == tv.Activity(2, 2, 2, 2, tv.Bounds(1, 2, 1, 2))
    assert never >= 2 * 5 + 2
    for target in range(1, never + 1):
        lane = tv.TrialVoice(ort.root)

        def stop(target=target):
            nonlocal checks
            checks += 1
            return checks == target

        checks = 0
        assert lane.evaluate(pcm, stop=stop) is None
        assert checks == target
        ort.assert_cleared()
        assert lane.evaluate(pcm, stop=live) == tv.Activity(2, 2, 2, 2, tv.Bounds(1, 2, 1, 2))
    assert np.all(pcm == 0.125)
    ort.assert_cleared()


def test_stop_error_and_cancel_after_construction_do_not_publish(ort, caplog, capsys):
    lane = tv.TrialVoice(ort.root)

    def revoked():
        raise RuntimeError("private-cancel-marker")

    assert lane.evaluate(signal(), stop=revoked) is None
    assert not ort.loads
    assert lane.evaluate(signal(), stop=lambda: bool(ort.loads)) is None
    assert lane._session is None and len(ort.loads) == 1 and not ort.calls
    assert lane.evaluate(signal(), stop=live) == tv.Activity(1, 1, 1, 1, tv.Bounds(1, 1, 1, 1))
    assert not caplog.records and not any(capsys.readouterr())


def test_seeded_parity_against_chunk_end_indices_and_integer_energy(ort):
    rng = np.random.default_rng(20261216)
    lane = tv.TrialVoice(ort.root)
    for n in [1280, 1536, 2559, 2560, 32001, 64768, 112000]:
        frames = n // FRAME
        raw = np.empty(n, np.int16)
        for start in range(0, n, FRAME):
            limit = int(rng.choice([32, 196, 344, 350, 640, 30000]))
            dst = raw[start : start + FRAME]
            dst[:] = rng.integers(-limit, limit + 1, dtype=np.int16, size=dst.size)
        peaks = np.zeros(frames, np.float32)
        ort.calls.clear()
        for end in range(512, frames * FRAME + 1, 512):
            p = rng.choice(np.array([0.1, 0.2, 0.49999, 0.50, 0.9], np.float32))
            ort.scores.append(p)
            index = (end - 1) // FRAME
            peaks[index] = max(peaks[index], p)
        chunks = raw[: frames * FRAME].reshape(frames, FRAME).astype(np.int64)
        levels = (np.sqrt(np.sum(chunks**2, axis=1) / FRAME) / 32768).astype(np.float32)
        voiced = peaks >= np.float32(0.5)
        strong = voiced & (levels >= np.float32(0.006))
        longest = max(map(len, "".join("1" if x else "0" for x in strong).split("0")))

        def bounds(mask):
            indices = np.flatnonzero(mask) + 1
            return (int(indices[0]), int(indices[-1])) if indices.size else (0, 0)

        edges = tv.Bounds(*bounds(voiced), *bounds(strong))
        expected = tv.Activity(frames, int(voiced.sum()), int(strong.sum()), longest, edges)
        assert lane.evaluate(raw.astype(np.float32) / 32768, stop=live) == expected
        assert not ort.scores and len(ort.calls) == frames * FRAME // 512
        ort.assert_cleared()
