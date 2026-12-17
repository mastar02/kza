"""CPU-only doubles for private literal scoring, cancellation and scratch ownership."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from nexa_ml import literal_probe as probe

DATA = b"synthetic-char"
VOCAB = {
    s: i for i, s in enumerate(("<pad>", "<s>", "</s>", "<unk>", *"|'-abcdefghijklmnopqrstuvwxyzáéíñóöúü"))
}
TEXT = "nexa|apaga|la|luz"


def pin(data):
    return len(data), hashlib.sha256(data).hexdigest()


def live():
    return False


def signal(n=8123):
    return ((np.arange(n) % 65536 - 32768) / 32768).astype(np.float32)


class Options:
    def __init__(self):
        self.settings = {}

    def add_session_config_entry(self, key, value):
        self.settings[key] = value


class FakeOrt:
    __version__ = "1.32.0"
    SessionOptions = Options
    ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL=object())

    def __init__(self, directory):
        self.directory = directory
        self.model = directory / "model_int8.onnx"
        self.vocab = directory / "vocab.json"
        directory.mkdir()
        self.model.write_bytes(DATA)
        self.vocab.write_bytes(json.dumps(VOCAB).encode())
        self.inputs = [SimpleNamespace(name="input_values", shape=[None, None], type="tensor(float)")]
        self.outputs = [SimpleNamespace(name="logits", shape=[None, None, 41], type="tensor(float)")]
        self.providers = ["CPUExecutionProvider"]
        self.loads = []
        self.telemetry = self.fallback = True
        self.calls = []
        self.owned = []
        self.text = TEXT
        self.replace = None

    def disable_telemetry_events(self):
        self.telemetry = False

    def InferenceSession(self, data, *, sess_options, providers):
        self.loads.append((data, sess_options, providers))
        return self

    def disable_fallback(self):
        self.fallback = False

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return self.providers

    def run(self, names, feeds):
        assert names == ["logits"] and feeds.keys() == {"input_values"}
        x = feeds["input_values"]
        self.owned.append(x)
        self.calls.append(x.copy())
        n = (x.shape[1] - 400) // 320 + 1
        y = np.full((1, n, 41), -256, np.float32)
        for i in range(n):
            y[0, i, VOCAB[self.text[i]] if i < len(self.text) else 0] = 0
        result = self.replace(y) if self.replace else [y]
        for a in result if isinstance(result, list | tuple) else (result,):
            if type(a) is np.ndarray:
                self.owned.append(a)
        return result

    def assert_zero(self):
        assert all(not np.any(x) for x in self.owned)


@pytest.fixture
def ort(tmp_path, monkeypatch):
    fake = FakeOrt(tmp_path.resolve() / "char")
    monkeypatch.setattr(probe, "_MODEL", pin(DATA))
    monkeypatch.setattr(probe, "_TOKENS", pin(fake.vocab.read_bytes()))
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    return fake


@pytest.mark.parametrize("n", [5120, 5121, 5519, 5520, 5521, 65536, 111999, 112000])
def test_lazy_pinned_cpu_contract_real_extent_and_no_history(ort, n):
    lane = probe.LiteralProbe(str(ort.directory))
    assert not ort.loads and not ort.calls
    x = signal(n)
    saved = x.copy()
    x.flags.writeable = False
    enough = (n - 400) // 320 + 1 >= len(TEXT)
    result = lane.evaluate(x, stop=live)
    assert result == probe.LiteralReading(n, 2 if enough else 0, 3 if enough else 0)
    assert np.array_equal(saved, x)
    expected = (saved - saved.mean()) / np.sqrt(saved.var() + np.float32(1e-7))
    assert np.array_equal(ort.calls[0], expected[None, :])
    assert not np.shares_memory(x, ort.owned[0])
    ort.text = ""
    assert lane.evaluate(np.zeros_like(x), stop=live) == probe.LiteralReading(n, 0, 0)
    assert not ort.calls[-1].any()
    assert not ort.telemetry and not ort.fallback
    ((data, opts, providers),) = ort.loads
    assert data == DATA and providers == ["CPUExecutionProvider"]
    assert opts.intra_op_num_threads == 2 and opts.inter_op_num_threads == 1
    assert opts.execution_mode is ort.ExecutionMode.ORT_SEQUENTIAL
    assert not (opts.enable_cpu_mem_arena or opts.enable_profiling or opts.enable_mem_pattern)
    assert opts.log_severity_level == 4
    assert opts.settings == {"session.intra_op.allow_spinning": "0", "session.inter_op.allow_spinning": "0"}
    ort.assert_zero()


def test_exact_f64_softmax_f32_posteriors_and_tail_are_wiped(ort, monkeypatch):
    x = signal()[::-1]
    saved = x.copy()
    y = np.random.default_rng(22).standard_normal((1, (len(x) - 400) // 320 + 1, 41)).astype("<f4")
    ref = y[0].astype(np.float64)
    ref -= ref.max(axis=1, keepdims=True)
    np.exp(ref, out=ref)
    ref /= ref.sum(axis=1, keepdims=True)
    ort.replace = lambda _: [y]
    matrices = []

    def verify(p, *, stop):
        matrices.append(p)
        assert np.array_equal(ref.astype("<f4"), p)
        assert p.flags.c_contiguous
        return (0.0, 0.0, 0.0, 0.125)

    monkeypatch.setattr(probe, "_masses", verify)
    assert probe.LiteralProbe(ort.directory).evaluate(x, stop=live) == probe.LiteralReading(len(x), 4, 3)
    assert len(matrices) == 1 and not matrices[0].any()
    assert np.array_equal(x, saved)
    ort.assert_zero()


@pytest.mark.parametrize("tail", [np.nan, np.inf, -np.inf, -0.0, 1.0, -1.1, 1 / 65536])
def test_bad_last_sample_rejected_before_loading(ort, tail):
    x = signal(112000)
    x[-1] = tail
    assert probe.LiteralProbe(ort.directory).evaluate(x, stop=live) is None
    assert not ort.loads


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        signal(5119),
        signal(112001),
        signal().astype(np.float64),
        signal()[None, :],
        signal().astype(">f4"),
    ],
)
def test_noncanonical_shapes_rejected(ort, bad):
    assert probe.LiteralProbe(ort.directory).evaluate(bad, stop=live) is None
    assert not ort.loads


@pytest.mark.parametrize("value", [True, None, 0, np.bool_(False)])
def test_non_explicit_permission_never_opens_assets(ort, value, monkeypatch):
    opened = []
    monkeypatch.setattr(probe, "_open", lambda *a: opened.append(a))
    assert probe.LiteralProbe(ort.directory).evaluate(signal(), stop=lambda: value) is None
    assert not ort.loads and not opened


@pytest.mark.parametrize(
    "mode",
    [
        "relative",
        "parent",
        "remote",
        "intermediate",
        "directory",
        "model",
        "tokens",
        "changed",
        "tokens_changed",
        "size",
        "fifo",
        "version",
        "wrong_vocab",
    ],
)
def test_regular_local_files_exact_bytes_and_runtime(ort, mode, monkeypatch):
    root = ort.directory
    if mode == "relative":
        root = "char"
    elif mode == "parent":
        root = root / ".." / "char"
    elif mode == "remote":
        root = "https://invalid.invalid/char"
    elif mode == "intermediate":
        link = root.parent / "alias"
        link.symlink_to(root.parent, target_is_directory=True)
        root = link / "char"
    elif mode == "directory":
        link = root.parent / "alias"
        link.symlink_to(root, target_is_directory=True)
        root = link
    elif mode in ("model", "tokens"):
        path = ort.model if mode == "model" else ort.vocab
        path.symlink_to(path.rename(path.with_suffix(".copy")))
    elif mode == "changed":
        ort.model.write_bytes(b"x" * len(DATA))
    elif mode == "tokens_changed":
        ort.vocab.write_bytes(b"x" * ort.vocab.stat().st_size)
    elif mode == "size":
        ort.model.write_bytes(DATA + b"x")
    elif mode == "fifo":
        ort.model.unlink()
        os.mkfifo(ort.model)
    elif mode == "version":
        ort.__version__ = "1.24.3"
    elif mode == "wrong_vocab":
        ort.vocab.write_bytes(json.dumps({**VOCAB, "x": VOCAB["y"], "y": VOCAB["x"]}).encode())
        monkeypatch.setattr(probe, "_TOKENS", pin(ort.vocab.read_bytes()))
    assert probe.LiteralProbe(root).evaluate(signal(), stop=live) is None
    assert not ort.loads


def test_replacement_after_verification_cannot_change_loaded_model(ort):
    ort.disable_telemetry_events = lambda: ort.model.write_bytes(b"x" * len(DATA))
    assert probe.LiteralProbe(ort.directory).evaluate(signal(), stop=live) is not None
    assert ort.loads[0][0] == DATA


@pytest.mark.parametrize("mode", ["cuda", "tokens", "shape", "dtype", "input", "multiple"])
def test_wrong_model_api_prevents_inference(ort, mode):
    if mode == "cuda":
        ort.providers = ["CUDAExecutionProvider"]
    elif mode == "tokens":
        ort.outputs[0].name = "tokens"
    elif mode == "shape":
        ort.outputs[0].shape[-1] = 42
    elif mode == "dtype":
        ort.outputs[0].type = "tensor(double)"
    elif mode == "input":
        ort.inputs[0].name = "audio"
    elif mode == "multiple":
        ort.inputs *= 2
    assert probe.LiteralProbe(ort.directory).evaluate(signal(), stop=live) is None
    assert not ort.calls


@pytest.mark.parametrize(
    "alter",
    [
        lambda x: [x, x.copy()],
        lambda x: [],
        lambda x: x,
        lambda x: [None],
        lambda x: [x[0]],
        lambda x: [x[:, :-1]],
        lambda x: [x[:, :, :40]],
        lambda x: [x.astype(np.float64)],
        lambda x: [np.full_like(x, np.nan)],
        lambda x: [np.full_like(x, np.inf)],
    ],
)
def test_bad_inference_output_is_absent(ort, alter):
    ort.replace = alter
    assert probe.LiteralProbe(ort.directory).evaluate(signal(), stop=live) is None
    ort.assert_zero()


def test_deadline_during_cold_load_preserves_only_validated_session(ort):
    lane = probe.LiteralProbe(ort.directory)
    assert lane.evaluate(signal(), stop=lambda: bool(ort.loads)) is None
    assert len(ort.loads) == 1 and not ort.calls
    ort.model.unlink()
    assert lane.evaluate(signal(), stop=live) == probe.LiteralReading(8123, 2, 3)
    assert len(ort.loads) == len(ort.calls) == 1
    ort.assert_zero()


def test_cancel_every_gate_including_ctc_and_after_cleanup(ort):
    def attempt(target):
        calls = 0

        def expired():
            nonlocal calls
            calls += 1
            return calls >= target

        result = probe.LiteralProbe(ort.directory).evaluate(signal(), stop=expired)
        ort.assert_zero()
        return result, calls

    ok, total = attempt(1000)
    assert ok is not None and total >= 8
    for i in range(1, total + 1):
        assert attempt(i) == (None, i)


@pytest.mark.parametrize("during", ["open", "run", "stop", "masses"])
def test_optional_failure_never_emits_or_logs(ort, monkeypatch, during, capsys, caplog):
    def fail(*a, **kw):
        raise RuntimeError("test-sensitive-detail")

    stop = live
    if during == "open":
        ort.InferenceSession = fail
    elif during == "run":
        ort.replace = fail
    elif during == "stop":
        stop = fail
    elif during == "masses":
        monkeypatch.setattr(probe, "_masses", fail)
    assert probe.LiteralProbe(ort.directory).evaluate(signal(), stop=stop) is None
    ort.assert_zero()
    assert not caplog.records and capsys.readouterr() == ("", "")


def test_base_exception_propagates_after_cleanup(ort):
    class Halt(BaseException):
        pass

    def fail(_):
        raise Halt

    ort.replace = fail
    with pytest.raises(Halt):
        probe.LiteralProbe(ort.directory).evaluate(signal(), stop=live)
    ort.assert_zero()
