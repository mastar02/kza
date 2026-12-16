"""Checks for TD1's fixed format and synthetic-only selection."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tdt_engine as t
from experiment import Invalid
from hybrid_run import encode, sha


def sample():
    return np.frombuffer(
        np.linspace(-0.9, 0.9, 48640, dtype=np.float32).tobytes(), dtype="<f4"
    )


def test_cut_is_immutable_and_padding_is_symmetric():
    pcm = sample()
    original = sha(pcm)
    wave = t.padded(pcm, original)
    assert wave.shape == (1, 48640 + 10240)
    assert not wave[0, :5120].any() and not wave[0, -5120:].any()
    assert sha(wave[0, 5120:-5120]) == original
    wave.fill(0)
    assert sha(pcm) == original


@pytest.mark.parametrize(
    "kind", ["short", "mutable", "drift", "nan", "big", "rate", "int", "row", "stride"]
)
def test_bad_inputs_rejected_before_onnx(kind):
    x = sample()
    if kind in ("nan", "big"):
        a = x.copy()
        a[0] = np.nan if kind == "nan" else 1.01
        x = np.frombuffer(a.tobytes(), dtype=np.float32)
    pcm = {
        "mutable": x.copy(),
        "short": x[:-1280],
        "rate": x[1:],
        "int": x.view("<i4"),
        "stride": x[::2],
        "row": x[None, :],
    }.get(kind, x)
    with pytest.raises(Invalid, match="td1_pcm"):
        t.padded(pcm, sha(x) if kind != "drift" else "0" * 64)


def test_predictor_shape_and_finite_memory():
    state = np.zeros((2, 1, 640), np.float32)
    scores = np.zeros((1, 1, 1, 8198), np.float32)
    token, duration, pair = t._joint(scores, state, state)
    assert token.shape == (8193,) and duration.shape == (5,) and pair[0] is state
    for values in [
        (scores.squeeze(), state, state),
        (scores, state[0], state),
        (scores, state, state + np.inf),
    ]:
        with pytest.raises(Invalid, match="td1_state"):
            t._joint(*values)


@pytest.mark.parametrize("size", [-1, 0, 6])
def test_invalid_encoded_length(size):
    with pytest.raises(Invalid, match="td1_encoder"):
        t._outputs(np.ones((1, 1024, 5), np.float32), 1024, np.array([size], np.int64))


def test_vocabulary_preserves_boundary_and_rejects_repeated_ids(monkeypatch, tmp_path):
    path = Path(tmp_path) / "vocab.txt"
    monkeypatch.setattr(t, "VOCAB", 3)
    monkeypatch.setattr(t, "BLANK", 2)
    path.write_text("x 1\n▁A 0\n<blk> 2\n")
    assert t.vocabulary(path) == (" A", "x", "<blk>")
    for data in [
        "a 0\nb 0\n<blk> 2",
        "a 0\nb 1\nc 2",
        "a 0\n<blk> 2",
        "a 0\nb 3\n<blk> 2",
    ]:
        path.write_text(data)
        with pytest.raises(Invalid, match="td1_vocabulary"):
            t.vocabulary(path)


def test_same_interval_cannot_have_two_bases_or_escape_selection(monkeypatch):
    clip = dict(kind=5, index=7, shadow="")
    rows = tuple(dict(suite="lab", cur=[], h90=[]) for _ in range(1144))
    rows[0].update(cur=[clip], h90=[dict(clip)])
    pcm = sample()
    data = SimpleNamespace(
        rows=rows, pcm=(pcm,) * 2119, keys=(sha(pcm),) * 2119, meta={}
    )
    monkeypatch.setattr(t, "META", sha(encode({})))
    monkeypatch.setattr(t, "SIZES", {"lab": (1, 1, 1)})
    assert t.inventory(data) == {7: ""}
    rows[0]["h90"][0]["shadow"] = "x"
    with pytest.raises(Invalid, match="td1_reuse"):
        t.inventory(data)
    rows[0]["h90"].clear()
    with pytest.raises(Invalid, match="td1_population"):
        t.inventory(data)


def test_mock_network_maps_state_and_vocabulary_without_conditioning():
    seen = []

    class Joint:
        def run(self, names, inputs):
            assert names == ["outputs", "output_states_1", "output_states_2"]
            seen.append(int(inputs["targets"].item()))
            assert inputs["targets"].dtype == np.int32
            assert inputs["encoder_outputs"].shape == (1, 1024, 1)
            scores = np.full((1, 1, 1, 8198), -10, np.float32)
            scores[0, 0, 0, len(seen)] = 100
            scores[0, 0, 0, 8194] = 100
            return scores, inputs["input_states_1"], inputs["input_states_2"]

    model = t.Network.__new__(t.Network)
    model.decoder = Joint()
    model.vocab = ("", " an", "other", " word")
    text, signature, cost = model.recognize(np.ones((3, 1024), np.float32), False)
    assert text == "another word" and cost > 0
    assert seen == [8192, 1, 2] and signature["calls"] == 3 and signature["tokens"] == 3
