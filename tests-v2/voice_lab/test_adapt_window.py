"""SC2 timing, buffering and shape invariants with small synthetic doubles."""

from types import SimpleNamespace

import pytest

import adapt_window as w
from experiment import Invalid

np = pytest.importorskip("numpy")


class Detector:
    def __init__(self, scores=()):
        self.scores = iter(scores)
        self.states = []
        self.chunks = []

    def run(self, outputs, values):
        assert outputs == ["output", "stateN"] and set(values) == {
            "input",
            "sr",
            "state",
        }
        assert values["sr"].shape == () and values["sr"].item() == 16000
        block = values["input"]
        assert block.shape == (1, 576)
        self.chunks.append(block[0].copy())
        self.states.append(values["state"][0, 0, 0])
        return np.array([[next(self.scores, 0.0)]], np.float32), values["state"] + 1


def sound(n):
    return ((np.arange(n * w.FRAME) % 3072 - 1450) / 32768).astype(np.float32)


def test_causal_chunking_reset_and_partial_tail():
    vad = Detector()
    x = sound(6)
    assert w.first(vad, x) == w.Window(None, None)
    assert vad.states == list(range(15))
    assert len(vad.chunks) == 15
    np.testing.assert_array_equal(
        np.concatenate([a[w.CONTEXT :] for a in vad.chunks]), x
    )
    for i, c in enumerate(vad.chunks):
        if i == 0:
            assert not c[:64].any()
        else:
            np.testing.assert_array_equal(c[:64], vad.chunks[i - 1][-64:])
    assert w.first(vad, x[:1279]) == w.Window(None, None)
    assert len(vad.chunks) == 15
    assert w.first(vad, x[:1280]) == w.Window(None, None)
    assert vad.states[-2:] == [0, 1]
    assert not vad.chunks[-2][:64].any()


@pytest.mark.parametrize(
    "chunks,frame", [(0, 0), (1, 0), (2, 1), (4, 1), (5, 2), (7, 3), (15, 6), (35, 14)]
)
def test_exact_anchor_no_lookahead(chunks, frame):
    x = sound(50)
    model = Detector([0.2] * chunks + [0.35])
    w1 = w.first(model, x)
    assert w1 == w.Window(frame, frame + 15)
    assert len(model.states) == (frame + 1) * w.FRAME // w.BLOCK
    p = w.prefix(x, w1)
    assert p.shape == (20 * w.FRAME,) and not p.flags.writeable
    assert not p[: max(0, (5 - frame) * w.FRAME)].any()
    assert np.array_equal(
        p[-15 * w.FRAME :], x[frame * w.FRAME : (frame + 15) * w.FRAME]
    )
    x[(frame + 15) * w.FRAME :] = 0.99
    np.testing.assert_array_equal(p, w.prefix(x, w1))


def test_do_not_fill_missing_future_or_reuse_a_failed_anchor():
    x = sound(25)
    x[: w.FRAME] = 0
    probe = [0.9, 0.99, 0.35] + [0.1] * 3
    a = w.first(Detector(probe), x[: 16 * w.FRAME - 1])
    assert a == w.Window(1, None) and not a.valid
    with pytest.raises(Invalid):
        w.prefix(x, a)
    assert w.first(Detector(probe), x[: 16 * w.FRAME]) == w.Window(1, 16)
    assert w.first(Detector([0.3499] * 4), x) == w.Window(None, None)


@pytest.mark.parametrize("value", [np.nan, -1.1, 1, np.inf])
def test_bad_pcm_or_vad_scores_are_rejected(value):
    x = sound(30)
    x[21] = value
    with pytest.raises(Invalid):
        w.first(Detector(), x)
    with pytest.raises(Invalid):
        w.first(Detector([value if value != 1 else 1.01]), sound(3))


def test_no_encoder_call_without_complete_window():
    for x, expected in [
        (sound(7), w.Window(0, None)),
        (np.zeros(w.FRAME * 15, np.float32), w.Window(None, None)),
    ]:
        enc = SimpleNamespace(silero=Detector([1.0]))
        t, f = w.Encoder.window(enc, x)
        assert t == expected and f.shape == w.SHAPE and not f.any()


def test_graph_only_exposes_fixed_named_layers():
    names = [f"/layers.{i}/norm_out/LayerNormalization_output_0" for i in (7, 12, 16)]
    nodes = [SimpleNamespace(output=[n], op_type="LayerNormalization") for n in names]
    public = SimpleNamespace(name="logprobs")
    g = SimpleNamespace(node=nodes, output=[public])
    model = SimpleNamespace(graph=g)
    helpers = SimpleNamespace(
        make_tensor_value_info=lambda name, t, shape: SimpleNamespace(
            name=name, shape=shape
        )
    )
    assert w.expose(model, helpers) == names
    assert g.node == nodes and g.output[0] is public
    assert [e.shape for e in g.output[1:]] == [[None, None, 512]] * 3
    with pytest.raises(Invalid):
        w.expose(model, helpers)
    g.output = [public]
    nodes[0].op_type = "Add"
    with pytest.raises(Invalid):
        w.expose(model, helpers)


@pytest.mark.parametrize("bad", ["nan", "size", "dtype", "layers", "none"])
def test_feature_contract_and_layer_order(monkeypatch, bad):
    targets = ["7", "12", "16"]

    def run(names, values):
        assert names == targets and values["length"].tolist() == [160]
        x = [np.full((1, 20, 512), int(n), np.float32) for n in names]
        if bad == "nan":
            x[1][0, 0, 0] = np.nan
        if bad == "size":
            x[0] = x[0][:, :19]
        if bad == "dtype":
            x[2] = x[2].astype(np.float64)
        if bad == "layers":
            x.pop()
        return x

    monkeypatch.setattr(
        w.frontend, "features", lambda k, o, p: np.ones((1, 80, 160), np.float32)
    )
    enc = SimpleNamespace(
        silero=Detector([0.4]),
        knf=None,
        opts=None,
        targets=targets,
        body=SimpleNamespace(run=run),
    )
    if bad != "none":
        with pytest.raises(Invalid):
            w.Encoder.window(enc, sound(25))
    else:
        t, out = w.Encoder.window(enc, sound(25))
        assert t == w.Window(0, 15)
        assert out.shape == (3, 20, 512) and out[:, 1, 0].tolist() == [7, 12, 16]
