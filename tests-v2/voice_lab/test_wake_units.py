"""FT60-G. Only generated S16 values, small local blobs and numeric CPU doubles."""

import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import wake_contrast as contrast
import wake_units as w

F = 1280
MEL, EMBED, HEAD = "melspectrogram.onnx", "embedding_model.onnx", "nexa.onnx"


class Tensor:
    def __init__(self, name):
        self.name = name
        self.calls = []
        key, self.shape = {
            MEL: ("input", (1, 1760)),
            EMBED: ("input_1", (1, 76, 32, 1)),
            HEAD: ("primary", (1, 16, 96)),
        }[name]
        self.input = SimpleNamespace(name=key, shape=self.shape, type="tensor(float)")
        self.output = SimpleNamespace(type="tensor(float)")

    def get_inputs(self):
        return [self.input]

    def get_outputs(self):
        return [self.output]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, outputs, feed):
        assert outputs is None and list(feed) == [self.input.name]
        x = feed[self.input.name]
        assert x.dtype == np.float32 and x.shape == self.shape
        self.calls.append(x.copy())
        # Carry the first unit in each frame into the final score.
        if self.name == MEL:
            return [np.full((1, 1, 8, 32), x[0, 480] * 10, np.float32)]
        if self.name == EMBED:
            return [np.full((1, 1, 1, 96), x[0, -1, 0, 0] - 2, np.float32)]
        return [np.array([[(32768 + x[0, -1, 0]) / 65536]], np.float32)]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder = root / "assets/models/wakeword"
    folder.mkdir(parents=True)
    worker = w._worker()
    assert w.PINS == {name: worker._PINS[name] for name in (HEAD, MEL, EMBED)}
    for name in (MEL, EMBED, HEAD):
        data = name.encode()
        (folder / name).write_bytes(data)
        monkeypatch.setitem(w.PINS, name, w.sha(data))
        monkeypatch.setitem(worker._PINS, name, w.sha(data))
    opened = []

    def session(blob, sess_options, providers):
        assert type(blob) is bytes and providers == ["CPUExecutionProvider"]
        assert (
            sess_options.intra_op_num_threads == sess_options.inter_op_num_threads == 1
        )
        assert not sess_options.enable_profiling
        opened.append(Tensor(blob.decode()))
        return opened[-1]

    ort = SimpleNamespace(
        __version__="1.24.3",
        SessionOptions=SimpleNamespace,
        disable_telemetry_events=lambda: None,
        InferenceSession=session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return SimpleNamespace(root=root, folder=folder, opened=opened, ort=ort)


def _pcm(raw):
    x = raw.astype("<f4") / np.float32(32768)
    x.setflags(write=False)
    return x


def test_every_s16_code_and_all_overlaps_are_exact(lab):
    codes = np.arange(-32768, 32768, dtype=np.int32)
    raw = np.pad(codes, (0, -len(codes) % F)).astype("<i2")
    pcm = _pcm(raw)
    before = pcm.tobytes()
    scores = w.Reader(lab.root).read(pcm)
    assert pcm.tobytes() == before and not pcm.flags.writeable
    mel, embed, head = lab.opened
    assert [s.name for s in lab.opened] == [MEL, EMBED, HEAD]
    count = len(raw) // F
    assert len(mel.calls) == len(embed.calls) == 2 * count
    assert len(head.calls) == 2 * (count - 15)
    exact = raw.astype("<f4")
    # Native truncation loses one magnitude unit, including negative zero at -1.
    native = np.copysign(np.maximum(np.abs(exact) - 1, 0), exact)
    assert np.signbit(native[32767])
    for arm, target in enumerate((native, exact)):
        values = target[::F].tolist()
        assert scores[arm] == (0.0,) * 15 + tuple(
            (v + 32768) / 65536 for v in values[15:]
        )
        for i in range(count):
            a, b = i * F, (i + 1) * F
            overlap = target[a - 480 : a] if i else np.zeros(480, "<f4")
            observed = mel.calls[arm * count + i][0]
            assert observed[:480].tobytes() == overlap.tobytes()
            assert observed[480:].tobytes() == target[a:b].tobytes()
    assert scores.native != scores.exact


def test_warmup_history_full_sliding_window_and_reset_match_contrast(lab):
    raw = np.repeat(np.arange(1, 19, dtype="<i2"), F)
    pcm = _pcm(raw)
    reader = w.Reader(lab.root)
    first = reader.read(pcm)
    mel, embed, head = lab.opened
    baseline = w.qd.native(pcm)
    for arm, units in enumerate((baseline, raw.astype("<f4"))):
        # Reuse QD5's independent interception of the existing contrast frontend.
        stream = SimpleNamespace(
            mel=w.qd.MelInput(Tensor(MEL), baseline, units), embed=Tensor(EMBED)
        )
        vectors = contrast.Stream.__call__(stream, pcm)
        assert stream.mel.start == pcm.size
        for i, history in enumerate(stream.embed.calls):
            np.testing.assert_array_equal(embed.calls[arm * 18 + i], history)
        assert (embed.calls[arm * 18][0, :-8] == 1).all()
        for step in range(3):
            np.testing.assert_array_equal(
                head.calls[arm * 3 + step][0], vectors[step : step + 16]
            )
    assert reader.read(pcm[: 2 * F]) == w.Scores((0.0, 0.0), (0.0, 0.0))
    assert len(mel.calls) == len(embed.calls) == 40 and len(head.calls) == 6
    assert reader.read(pcm) == first


def test_invalid_and_partial_pcm_never_reach_mel(lab):
    reader = w.Reader(lab.root)
    clean = np.zeros(F, "<f4")
    invalid = [
        clean.tolist(),
        clean.astype(">f4"),
        clean.astype("<f8"),
        clean.reshape(1, -1),
        np.zeros(F * 2, "<f4")[::2],
        clean[:0],
        clean[:-1],
        np.zeros(313 * F, "<f4"),
    ]
    for sample in (-0.0, 1.0, -1.1, 1 / 65536, np.nan, np.inf, -np.inf):
        x = clean.copy()
        x[-1] = sample
        invalid.append(x)
    for x in invalid:
        with pytest.raises(Invalid):
            reader.read(x)
    assert not any(s.calls for s in lab.opened)


@pytest.mark.parametrize("name", [MEL, EMBED, HEAD])
def test_all_assets_pinned_before_first_session_and_no_links(lab, name):
    model = lab.folder / name
    target = model.rename(model.with_suffix(".real"))
    model.symlink_to(target)
    with pytest.raises(Invalid, match="ft60g_models"):
        w.Reader(lab.root)
    model.unlink()
    model.write_bytes(target.read_bytes() + b"drift")
    with pytest.raises(Invalid, match="ft60g_models"):
        w.Reader(lab.root)
    assert lab.opened == []


@pytest.mark.parametrize(
    "issue", ["provider", "runtime", "input", "output", "window", "embedding", "mel"]
)
def test_sessions_must_meet_cpu_and_model_contract(lab, monkeypatch, issue):
    init = Tensor.__init__

    def mutate(self, name):
        init(self, name)
        if issue == "input":
            self.input.name = "wrong"
        if issue == "output":
            self.output.type = "tensor(double)"
        if name == HEAD and issue == "window":
            self.input.shape = (1, 12, 96)
        if name == EMBED and issue == "embedding":
            self.input.shape = (1, 75, 32, 1)
        if name == MEL and issue == "mel":
            self.input.shape = (1, F)

    monkeypatch.setattr(Tensor, "__init__", mutate)
    if issue == "provider":
        monkeypatch.setattr(
            Tensor, "get_providers", lambda _: ["CUDAExecutionProvider"]
        )
    if issue == "runtime":
        lab.ort.__version__ = "1.32.0"
    with pytest.raises(Invalid):
        w.Reader(lab.root)


@pytest.mark.parametrize(
    "name,shape,value",
    [
        (MEL, (32, 8), 1),
        (MEL, (8, 32), np.nan),
        (MEL, (8, 32, 1), 1),
        (EMBED, (2, 48), 1),
        (EMBED, (96,), np.inf),
        (HEAD, (2,), 0.5),
        (HEAD, (1,), -1),
        (HEAD, (1,), 1.01),
        (HEAD, (1,), np.nan),
    ],
)
def test_reject_bad_model_shapes_and_values(lab, name, shape, value):
    reader = w.Reader(lab.root)
    model = next(s for s in lab.opened if s.name == name)
    model.run = lambda *_: [np.full(shape, value, "<f4")]
    with pytest.raises(Invalid):
        reader.read(np.zeros(16 * F, "<f4"))


def test_runtime_errors_and_ambiguous_outputs_fail_closed(lab):
    def fail(*_):
        raise RuntimeError("synthetic path")

    reader = w.Reader(lab.root)
    for run in (fail, lambda *_: [np.ones((8, 32))], lambda *_: [None, None]):
        lab.opened[0].run = run
        with pytest.raises(Invalid, match="^ft60g_(read|output)$"):
            reader.read(np.zeros(F, "<f4"))


def _frames(values):
    return tuple(w.acoustic.Frame(0.75, x, 0.875, 0.25) for x in values)


def test_diagnose_counts_signed_zero_and_the_largest_absolute_difference():
    scores = w.Scores((0.0, 0.5, 0.125), (0.0, 0.25, 0.875))
    assert w.diagnose(scores, _frames((-0.0, 0.5, 0.75))) == dict(
        frames=3, mismatches=2, max_abs=0.625
    )
    for invalid in ((0.0,), (0.0, 0.5, True), (0.0, 0.5, 0.1), (0.0, 0.5, np.nan)):
        with pytest.raises(Invalid):
            w.diagnose(scores, _frames(invalid))
        with pytest.raises(Invalid):
            w.diagnose(scores._replace(exact=invalid), _frames(scores.native))


@pytest.fixture
def bank(lab, monkeypatch):
    # Reduce only the two sealed inventories. Keep the real BA1 WAV reader,
    # descriptor verification, ONNX byte verifier and two fresh reader instances.
    cases, frames = {}, {}
    for i, (split, level) in enumerate((("holdout", 5), ("guard", 7))):
        key = f"{split}-0-00{i}-0"
        n = 17 + i
        target = lab.root / split / (key + ".wav")
        target.parent.mkdir()
        with wave.open(str(target), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
            out.writeframes(np.full(n * F, level, "<i2").tobytes())
        cases[key] = dict(
            id=key,
            split=split,
            samples=n * F,
            sha256=w.sha(target.read_bytes()),
            onset=1,
            end=n * F,
        )
        expected = (32768 + level - 1) / 65536
        frames[key] = _frames([0.0] * 15 + [expected] * (n - 15))
    monkeypatch.setattr(w.transfer, "_ledger", lambda rows: tuple(rows))
    monkeypatch.setattr(w.journey, "bank", lambda _: cases)
    monkeypatch.setattr(w.acoustic, "_FRAMES", 35)
    monkeypatch.setattr(w.acoustic, "load", lambda _: frames)
    return cases, frames


def test_two_fresh_passes_in_reverse_order_and_only_complete_results(lab, bank):
    cases, frames = bank
    result = w.load(lab.root)
    assert list(result) == list(cases)
    assert [s.name for s in lab.opened] == [MEL, EMBED, HEAD] * 2
    observed = [[int(x[0, 480]) for x in mel.calls] for mel in lab.opened[::3]]
    a = [4] * 17 + [5] * 17
    b = [6] * 18 + [7] * 18
    assert observed == [a + b, b + a]
    for key, row in result.items():
        assert row.native == tuple(f.primary for f in frames[key])
        assert row.exact[-1] - row.native[-1] == 1 / 65536


@pytest.mark.parametrize(
    "issue", ["order", "missing", "frame", "signed_zero", "wav", "exact", "ledger"]
)
def test_no_result_on_mismatch_or_changed_second_pass(lab, bank, monkeypatch, issue):
    cases, frames = bank
    key = next(iter(cases))
    if issue == "order":
        frames[key] = frames.pop(key)
    if issue == "missing":
        del frames[key]
    if issue == "frame":
        frames[key] = frames[key][:-1] + _frames([1.0])
    if issue == "signed_zero":
        frames[key] = _frames([-0.0]) + frames[key][1:]
    if issue == "wav":
        target = lab.root / cases[key]["split"] / (key + ".wav")
        target.write_bytes(target.read_bytes()[:-2] + b"\0\0")
    if issue == "exact":
        read = w.Reader.read

        def changed(reader, pcm):
            row = read(reader, pcm)
            if len(lab.opened) > 3:
                return row._replace(exact=row.exact[:-1] + (-0.0,))
            return row

        monkeypatch.setattr(w.Reader, "read", changed)
    if issue == "ledger":
        receipts = iter(("before", "after"))
        monkeypatch.setattr(w.transfer, "_ledger", lambda _: next(receipts))
    with pytest.raises(Invalid):
        w.load(lab.root)
