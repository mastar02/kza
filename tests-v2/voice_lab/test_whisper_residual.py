"""No Torch, weights, model files or audio are needed for these decoding checks."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import whisper_greedy as original
import whisper_residual as w


class Tensor(np.ndarray):
    device = SimpleNamespace(type="cpu")

    def float(self):
        return self.astype(np.float32)

    def argmax(self, *, dim, keepdim):
        return np.asarray(self).argmax(axis=dim, keepdims=keepdim).view(Tensor)


def matrix(value):
    return np.full((1, *w.cache.SHAPE), value, dtype=np.float16).view(Tensor)


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setattr(w.cache, "SHAPE", (3, 4))
    monkeypatch.setattr(w.model, "D", 4)
    monkeypatch.setattr(w.model, "VOCAB", 10)
    monkeypatch.setattr(w.model, "END", 7)


class Net:
    # NumPy's float16 stands in for the input and hidden-state dtype.
    torch = SimpleNamespace(
        tensor=lambda x, dtype: np.array(x, dtype=dtype).view(Tensor),
        long=np.int64,
        float32=np.float32,
        bfloat16=np.float16,
        is_tensor=lambda x: isinstance(x, Tensor),
        isfinite=np.isfinite,
        equal=np.array_equal,
        no_grad=nullcontext,
        inf=np.inf,
    )
    suppressed = (3,)
    begin = (6, 7)

    def __init__(self, *, equal_weights=False):
        self.adapter = SimpleNamespace(active=False)
        self.trace = []
        self.equal_weights = equal_weights

    def decoder(self, *, input_ids, encoder_hidden_states, use_cache, cache):
        assert use_cache is True
        adapted = self.adapter.active
        source = encoder_hidden_states
        ids = input_ids.tolist()[0]
        if cache is None:
            assert ids == list(w.model.PREFIX)
            cache = SimpleNamespace(adapted=adapted, source=source, tokens=[])
        else:
            assert cache.adapted is adapted and cache.source is source
            assert len(ids) == 1
            cache.tokens.extend(ids)
        self.trace.append((cache, tuple(ids)))
        hidden = np.zeros((1, len(ids), w.model.D), dtype=np.float16).view(Tensor)
        hidden[0, -1, :] = (
            source[0, 0, 0],
            int(adapted and not self.equal_weights),
            len(cache.tokens),
            ids[-1] if cache.tokens else 0,
        )
        return SimpleNamespace(cache=cache, last_hidden_state=hidden)

    def output(self, hidden):
        source, adapted, step, last = hidden[0]
        scores = np.zeros((1, w.model.VOCAB), dtype=np.float16).view(Tensor)
        scores[0, [3, 9]] = 100  # Suppressed or above EOS.
        if not step:
            scores[0, [6, 7]] = 90  # Suppressed only on the first step.
            if adapted:
                scores[0, [1, 2, 4]] = (9, 4, 7) if source else (12, 2, 2)
            else:
                scores[0, [1, 2, 4]] = (1, 6, 3) if source else (1, 3, 3)
            if source == 2:
                scores[0, 5] = 20
        elif step == 1:
            scores[0, 6 if last == 4 else 5] = 4
        else:
            scores[0, 7] = 8
        return scores


@pytest.mark.parametrize("active", [True, False])
def test_residual_follows_one_prefix_with_three_disjoint_caches(active):
    net, h, s = Net(), matrix(1), matrix(0)
    net.adapter.active = active
    # Adapted real, adapted silence and neutral silence have first maxima
    # 1, 1 and 2. Their residual has scores (-2, 5, 8) at tokens (1, 2, 4).
    assert w.greedy(net, h, s, "residual") == [4, 6, 7]
    assert net.adapter.active is active
    assert [ids for _, ids in net.trace] == [w.model.PREFIX] * 3 + [(4,)] * 3 + [
        (6,)
    ] * 3
    states = [state for state, _ in net.trace]
    assert len({id(state) for state in states}) == 3
    assert [state.adapted for state in states] == [True, True, False] * 3
    assert all(st.source is x for st, x in zip(states, [h, s, s] * 3, strict=True))
    assert h.tobytes() == matrix(1).tobytes() and s.tobytes() == matrix(0).tobytes()


@pytest.mark.parametrize(("arm", "adapted"), [("base", False), ("wla2", True)])
@pytest.mark.parametrize("signal", [0, 1, 2])
def test_anchors_equal_original_greedy(arm, adapted, signal):
    net, h = Net(), matrix(signal)
    assert w.greedy(net, h, matrix(0), arm) == original.greedy(Net(), h, adapted)
    assert len(net.trace) == 3 and all(s.adapted is adapted for s, _ in net.trace)


def test_reversed_arms_and_inputs_repetition_and_no_state_between_utterances():
    net = Net()
    h, s = matrix(1), matrix(0)
    rows = [h, matrix(2), h, s]
    forward = list(w.predict(net, rows, s))
    reverse = list(w.predict(net, reversed(rows), s, reverse=True))
    assert forward == reverse[::-1]
    assert all(tuple(d) == w.ARMS for d in forward)
    assert all(tuple(d) == w.ARMS[::-1] for d in reverse)
    assert forward[0] == forward[2] != forward[1]
    assert forward[0] == dict(base=[2, 5, 7], wla2=[1, 5, 7], residual=[4, 6, 7])
    assert forward[3]["residual"] == forward[3]["base"]
    assert len({id(st) for st, _ in net.trace}) == 2 * len(rows) * (1 + 1 + 3)


def test_equal_weights_preserve_each_neutral_path():
    net = Net(equal_weights=True)
    for result in w.predict(net, map(matrix, [0, 1, 2]), matrix(0)):
        assert result["base"] == result["residual"] == result["wla2"]


def test_subtracts_the_fp32_shift_before_masking_without_reassociation():
    signal, adapted, neutral = (
        np.zeros((1, w.model.VOCAB), dtype=np.float32).view(Tensor) for _ in range(3)
    )
    signal[0, :4] = [4, 1, 17, 7]
    adapted[0, :4] = [9, 2.0**30, 14, 0]
    neutral[0, :4] = [3, 2.0**30, 0, 2]
    result = w._subtract(Net.torch, signal, adapted, neutral)
    assert result.dtype == np.float32
    # In the second slot, subtracting 2**30 before adding it back
    # would lose the entire signal. Slot 3 is suppressed only later.
    assert result[0, :4].tolist() == [-2.0, 1.0, 3.0, 9.0]


@pytest.mark.parametrize("tie", [True, False])
def test_silence_identity_survives_even_extreme_cancellation_and_argmax_ties(tie):
    net = Net()
    original_output = net.output

    def huge(hidden):
        scores = original_output(hidden).float()
        if not hidden[0, 2]:
            if net.adapter.active:
                scores[0, [1, 2]] = 2.0**120
            else:
                scores[0, [1, 2]] = (4, 4 if tie else 5)
        return scores

    net.output = huge
    result = next(w.predict(net, [matrix(0)], matrix(0)))
    assert result["residual"] == result["base"] == [1 if tie else 2, 5, 7]


def test_limit_does_not_invent_eos():
    net = Net()
    net.output = lambda _: np.zeros((1, w.model.VOCAB), dtype=np.float16).view(Tensor)
    assert w.greedy(net, matrix(1), matrix(0), "residual") == [0] * w.model.LIMIT


@pytest.mark.parametrize("arm", ["", "wla1", 0, None, ["residual"]])
def test_unknown_arm(arm):
    net = Net()
    with pytest.raises(Invalid, match="^wla4_arm$"):
        w.greedy(net, matrix(0), matrix(0), arm)
    assert not net.trace


def test_reverse_is_an_explicit_boolean():
    with pytest.raises(Invalid, match="^wla4_order$"):
        list(w.predict(Net(), [matrix(1)], matrix(0), reverse=1))


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize(
    "bad", ["shape", "batch", "dtype", "device", "array", "missing", np.nan, -np.inf]
)
def test_invalid_encoder_state_is_rejected_before_any_forward_call(slot, bad):
    net = Net()
    matrices = [matrix(1), matrix(0)]
    item = matrices[slot]
    if bad == "shape":
        matrices[slot] = item[:, :-1, :]
    elif bad == "batch":
        matrices[slot] = item.repeat(2, axis=0)
    elif bad == "dtype":
        matrices[slot] = item.float()
    elif bad == "device":
        item.device = SimpleNamespace(type="cuda")
    elif bad == "array":
        matrices[slot] = np.asarray(item)
    elif bad == "missing":
        matrices[slot] = None
    else:
        item[0, 0, 0] = bad
    with pytest.raises(Invalid, match="^wla4_input$"):
        w.greedy(net, *matrices, "residual")
    assert not net.trace


@pytest.mark.parametrize("lane", [1, 2, 3])
@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("shape", "logits"),
        ("nan", "logits"),
        ("inf", "logits"),
        ("state", "state"),
        ("width", "state"),
        ("cache", "cache"),
        ("adapter", "adapter"),
    ],
)
def test_failure_in_any_lane_restores_adapter_even_on_suppressed_logit(
    lane, fault, reason
):
    net = Net()
    net.adapter.active = lane == 3
    active = net.adapter.active
    decode, output = net.decoder, net.output

    def broken(**kwargs):
        out = decode(**kwargs)
        if len(net.trace) == lane:
            if fault == "state":
                out.last_hidden_state[0, 0, 1] = np.nan
            elif fault == "width":
                out.last_hidden_state = out.last_hidden_state[..., :-1]
            elif fault == "cache":
                out.cache = None
        return out

    def projection(hidden):
        scores = output(hidden)
        if len(net.trace) == lane:
            if fault == "shape":
                return scores[:, :-1]
            if fault in {"nan", "inf"}:
                scores[0, 3] = float(fault)
            if fault == "adapter":
                net.adapter.active = not net.adapter.active
        return scores

    net.decoder, net.output = broken, projection
    with pytest.raises(Invalid, match=f"^wla4_{reason}$"):
        w.greedy(net, matrix(1), matrix(0), "residual")
    assert net.adapter.active is active and len(net.trace) == lane


def test_aliased_lane_cache_is_rejected():
    net = Net()
    decoder = net.decoder

    def reused(**kwargs):
        out = decoder(**kwargs)
        out.cache = net.trace[0][0]
        return out

    net.decoder = reused
    with pytest.raises(Invalid, match="^wla4_cache$"):
        w.greedy(net, matrix(1), matrix(0), "residual")
    assert not net.adapter.active and len(net.trace) == 2


def test_fp32_overflow_rejected_before_suppression():
    net = Net()

    def projection(_):
        values = np.zeros((1, w.model.VOCAB), dtype=np.float32).view(Tensor)
        values[0, 3] = (0, 2.0**127, -(2.0**127))[len(net.trace) - 1]
        return values

    net.output = projection
    with np.errstate(over="ignore"), pytest.raises(Invalid, match="^wla4_residual$"):
        w.greedy(net, matrix(1), matrix(0), "residual")
    assert not net.adapter.active
