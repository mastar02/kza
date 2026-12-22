"""VK663. Compare the incremental path to the existing batch frontend with CPU doubles."""

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from p12_frame import Reader
import wake_contrast as wake

F = 1280
MEL, EMBED, HEAD = "melspectrogram.onnx", "embedding_model.onnx", "probe-12.onnx"


class Session:
    """Keep byte witnesses only in the test. Every result depends on the input."""

    def __init__(self, name):
        self.name = name
        self.calls = []
        key, shape = {
            MEL: ("input", [1, 1760]),
            EMBED: ("input_1", [1, 76, 32, 1]),
            HEAD: ("probe", [1, 12, 96]),
        }[name]
        self.node = SimpleNamespace(name=key, shape=shape, type="tensor(float)")

    def get_inputs(self):
        return [self.node]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, outputs, feed):
        assert outputs is None and list(feed) == [self.node.name]
        x = feed[self.node.name]
        assert list(x.shape) == self.node.shape and x.dtype == np.float32
        self.calls.append(x.tobytes())
        if self.name == MEL:
            return [x[0, np.linspace(0, 1759, 256, dtype=int)].reshape(1, 1, 8, 32)]
        if self.name == EMBED:
            return [x[0, [0, 36, 75], :, 0].reshape(1, 1, 1, 96)]
        return [np.array([[0.5 + (x[0, 0, 0] + x[0, -1, -1]) / 16384]], "<f4")]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder = root / "assets/models/wakeword"
    folder.mkdir(parents=True)
    paths = {name: folder / name for name in (MEL, EMBED, HEAD)}
    for name, path in paths.items():
        data = name.encode()
        path.write_bytes(data)
        pin = hashlib.sha256(data).hexdigest()
        if name == HEAD:
            monkeypatch.setattr(wake, "P12", pin)
        else:
            monkeypatch.setitem(wake.FRONT, name, pin)

    opened = []

    def session(path, sess_options, providers):
        assert providers == ["CPUExecutionProvider"]
        assert (
            sess_options.intra_op_num_threads == sess_options.inter_op_num_threads == 1
        )
        assert not sess_options.enable_profiling
        assert Path(path) == paths[Path(path).name]
        opened.append(Session(Path(path).name))
        return opened[-1]

    ort = SimpleNamespace(
        disable_telemetry_events=lambda: None,
        SessionOptions=SimpleNamespace,
        InferenceSession=session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return SimpleNamespace(root=root, paths=paths, opened=opened, ort=ort)


def pcm(raw):
    result = np.asarray(raw, dtype="<f4") / np.float32(32768)
    result.setflags(write=False)
    return result


def test_full_s16_domain_matches_every_batch_tensor_and_score_bit(lab):
    raw = np.arange(-32768, 32768, dtype=np.int32)
    signal = pcm(np.pad(raw, (0, -len(raw) % F)))
    before = signal.tobytes()
    vectors = wake.Stream(lab.paths)(signal)
    head = wake.detector(lab.paths[HEAD])
    expected = [0.0] * 11 + [
        head(vectors[i - 11 : i + 1]) for i in range(11, len(vectors))
    ]
    step = Reader(lab.root).start()
    actual = [step(frame) for frame in signal.reshape(-1, F)]
    assert all(type(score) is float for score in actual)
    assert np.array(actual).tobytes() == np.array(expected).tobytes()
    assert len(set(actual[11:])) > 10 and actual[:11] == [0.0] * 11
    assert signal.tobytes() == before and not signal.flags.writeable
    assert [t.name for t in lab.opened] == [MEL, EMBED, HEAD] * 2
    for batch, incremental in zip(lab.opened[:3], lab.opened[3:], strict=True):
        assert batch.calls == incremental.calls
    assert [len(s.calls) for s in lab.opened[3:]] == [52, 52, 41]


def test_interleaved_steps_and_restart_share_sessions_only(lab):
    reader = Reader(lab.root)
    first = reader.start()
    a = pcm(np.repeat(np.arange(100, 116), F)).reshape(-1, F)
    b = pcm(np.full(F, -32768))
    mel, embed, head = lab.opened
    got = [first(frame) for frame in a[:11]]
    assert got == [0.0] * 11 and not head.calls
    other = reader.start()
    other_scores = []
    for frame in a[11:]:
        other_scores.append(other(b))
        got.append(first(frame))
    assert other_scores == [0.0] * 5
    assert len(head.calls) == 5 and got[11] > 0
    assert mel.calls[11][: 480 * 4] == bytes(480 * 4)
    assert np.all(np.frombuffer(embed.calls[11], "<f4")[: 68 * 32] == 1)
    assert head.calls[0][96 * 4 :] == head.calls[1][: -96 * 4]
    again = reader.start()
    assert [again(frame) for frame in a] == got
    assert len(lab.opened) == 3


@pytest.mark.parametrize("name", [MEL, EMBED, HEAD])
def test_reject_changed_weights_before_any_load(lab, name):
    lab.paths[name].write_bytes(b"changed")
    with pytest.raises(Invalid, match="vk663_models"):
        Reader(lab.root)
    assert not lab.opened


def test_reject_identical_bytes_replaced_during_load(lab, monkeypatch):
    original = lab.ort.InferenceSession

    def replace(path, **options):
        session = original(path, **options)
        if session.name == HEAD:
            mel = lab.paths[MEL]
            copy = mel.with_suffix(".copy")
            copy.write_bytes(mel.read_bytes())
            copy.replace(mel)
        return session

    monkeypatch.setattr(lab.ort, "InferenceSession", replace)
    with pytest.raises(Invalid, match="vk663_models"):
        Reader(lab.root)
    assert len(lab.opened) == 3


def test_no_links_relative_paths_or_model_overrides(lab):
    target = lab.paths[HEAD]
    source = target.rename(target.with_suffix(".copy"))
    target.symlink_to(source)
    for root in (lab.root, Path("."), target, str(lab.root)):
        with pytest.raises(Invalid):
            Reader(root)
    assert not lab.opened


def test_invalid_input_does_not_reach_mel(lab):
    reader = Reader(lab.root)
    clean = pcm(np.zeros(F))
    invalid = [
        clean.copy(),
        clean.tolist(),
        clean.reshape(1, F),
        clean[:0],
        clean[:-1],
        pcm(np.zeros(F + 1)),
        pcm(np.zeros(2 * F))[::2],
    ]
    for dtype in (">f4", "<f8", "<i2"):
        frame = clean.astype(dtype)
        frame.setflags(write=False)
        invalid.append(frame)
    for value in (-0.0, 1.0, -1.1, 1 / 65536, np.nan, np.inf, -np.inf):
        frame = clean.copy()
        frame[-1] = value
        frame.setflags(write=False)
        invalid.append(frame)
    for frame in invalid:
        with pytest.raises(Invalid):
            reader.start()(frame)
    assert not any(s.calls for s in lab.opened)


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("fault", ["exception", "dtype", "nonfinite", "size"])
def test_no_leaks_or_resuming_a_partial_update(lab, monkeypatch, stage, fault):
    reader = Reader(lab.root)
    frame = pcm(np.arange(F))
    step = reader.start()
    assert [step(frame) for _ in range(11)] == [0.0] * 11
    session = lab.opened[stage]
    run = session.run

    def invalid(*args):
        if fault == "exception":
            raise RuntimeError("sensitive")
        (value,) = run(*args)
        if fault == "nonfinite":
            return [np.full_like(value, np.nan)]
        if fault == "dtype":
            return [value.astype("<f8")]
        return [value.reshape(-1)[:-1]]

    with monkeypatch.context() as patch:
        patch.setattr(session, "run", invalid)
        with pytest.raises(Invalid, match="^vk663_frame$"):
            step(frame)
    with pytest.raises(Invalid, match="^vk663_aborted$"):
        step(frame)
    assert reader.start()(frame) == 0.0


def test_expose_exact_head_values_without_thresholding_or_retrying(lab, monkeypatch):
    step = Reader(lab.root).start()
    frame = pcm(np.zeros(F))
    expected = np.array([-0.0, 0.375, 0.9, 1.0], dtype="<f4")
    values = iter([*expected, np.nextafter(np.float32(1), np.float32(2))])
    monkeypatch.setattr(lab.opened[2], "run", lambda *_: [np.array([next(values)])])
    assert [step(frame) for _ in range(11)] == [0.0] * 11
    actual = np.array([step(frame) for _ in expected])
    assert actual.tobytes() == expected.astype("<f8").tobytes()
    with pytest.raises(Invalid):
        step(frame)
