"""WIC1. Synthetic, in-memory tests only. Torch is optional on the Mac."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_intent_net as net


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(net, "LEARN", 6)
    monkeypatch.setattr(net, "BATCH", 3)
    monkeypatch.setattr(net, "TEST", 5)
    rng = np.random.default_rng(52)
    xs = tuple(rng.standard_normal((n, 1280)).astype("<f4") for n in [3, 8, 5, 7, 4, 6])
    for i, x in enumerate(xs):
        x[0, 0] = i
        x.flags.writeable = False
    return xs, (0, 2, 1, 2, 1, 0)


def test_fixed_dimensions_and_inclusive_step_bounds_with_isolated_padding():
    assert (net.LEARN, net.TEST, net.BATCH, net.EPOCHS) == (2160, 2119, 24, 8)
    short = np.arange(3 * 1280, dtype="<f4").reshape(3, 1280)[::-1]
    long = np.broadcast_to(np.float32(7), (1500, 1280))
    net._sequences((short, long), 2)
    batch, lengths = net._batch((short, long), [1, 0])
    assert batch.shape == (2, 1500, 1280) and batch.dtype == np.dtype("<f4")
    assert lengths.dtype == np.int64 and lengths.tolist() == [1500, 3]
    assert np.array_equal(batch[0], long) and np.array_equal(batch[1, :3], short)
    assert not batch[1, 3:].any()
    assert not np.shares_memory(short, batch) and not np.shares_memory(long, batch)


@pytest.mark.parametrize("label", [False, 0.0, np.int32(0), -1, 3, 2])
def test_invalid_or_imbalanced_labels_fail_before_initialization(small, label):
    xs, ys = small
    with pytest.raises(Invalid, match="^wic1_labels$"):
        net.train(None, xs, (label, *ys[1:]))


def test_counts_and_container_types_safeguard_training_and_inference(small):
    xs, ys = small
    for broken in (xs[:-1], list(xs)):
        with pytest.raises(Invalid, match="^wic1_count$"):
            net.train(None, broken, ys)
    for broken in (ys[:-1], list(ys)):
        with pytest.raises(Invalid, match="^wic1_labels$"):
            net.train(None, xs, broken)
    with pytest.raises(Invalid, match="^wic1_count$"):
        net.infer(None, None, xs, False)
    with pytest.raises(Invalid, match="^wic1_order$"):
        net.infer(None, None, xs[:5], 1)


@pytest.mark.parametrize(
    "issue", ["short", "long", "wide", "rank", "half", "be", "nan", "inf", "object"]
)
def test_malformed_last_sequence_stops_both_paths_before_torch(small, issue):
    xs, ys = small
    x = xs[-1].copy()
    if issue == "short":
        x = x[:2]
    elif issue == "long":
        x = np.broadcast_to(x[0], (1501, 1280))
    elif issue == "wide":
        x = x[:, :-1]
    elif issue == "rank":
        x = x.reshape(-1)
    elif issue in ("half", "be"):
        x = x.astype("<f2" if issue == "half" else ">f4")
    elif issue == "object":
        x = None
    else:
        x[-1, -1] = float(issue)
    with pytest.raises(Invalid, match="^wic1_sequence$"):
        net.train(None, (*xs[:-1], x), ys)
    with pytest.raises(Invalid, match="^wic1_sequence$"):
        net.infer(None, None, (*xs[:4], x), True)


def test_raw_model_layout_is_explicit_not_dict_order_or_pickle():
    shapes = {
        "project.weight": (96, 1280),
        "project.bias": (96,),
        "conv.weight": (96, 96, 3),
        "conv.bias": (96,),
        "attention.weight": (4, 96),
        "attention.bias": (4,),
        "head.weight": (3, 480),
        "head.bias": (3,),
    }
    values = np.arange(152551, dtype="<f4")
    state = {}
    offset = 0
    for key, shape in shapes.items():
        n = int(np.prod(shape))
        state[key] = np.asfortranarray(values[offset : offset + n].reshape(shape))
        offset += n
    assert offset == len(values)

    def tensors():
        return {
            k: SimpleNamespace(numpy=lambda v=v: v) for k, v in reversed(state.items())
        }

    model = SimpleNamespace(state_dict=tensors)
    assert net.export(model) == values.tobytes()
    bias = state.pop("head.bias")
    with pytest.raises(Invalid, match="^wic1_state$"):
        net.export(model)
    for bad in (bias[:, None], bias.astype("<f8"), np.full(3, np.nan, "<f4")):
        state["head.bias"] = bad
        with pytest.raises(Invalid, match="^wic1_weights$"):
            net.export(model)


@pytest.mark.parametrize("reverse", [True, False])
def test_inference_restores_latency_and_logits_and_times_only_forward(
    small, monkeypatch, reverse
):
    sequences = small[0][:5]
    clock = SimpleNamespace(t=0, active=False)
    monkeypatch.setattr(net, "time", SimpleNamespace(perf_counter_ns=lambda: clock.t))

    @contextmanager
    def inference_mode():
        clock.active = True
        try:
            yield
        finally:
            clock.active = False

    def convert(x):
        clock.t += 900
        return x

    class Stub:
        def eval(self):
            self.order = []

        def __call__(self, x, n):
            assert clock.active
            i = int(x[0, 0, 0])
            assert n.tolist() == [len(sequences[i])] and x.shape[0] == 1
            assert np.array_equal(x[0], sequences[i])
            self.order.append(i)
            clock.t += 10 + i
            return SimpleNamespace(
                numpy=lambda: convert(np.array([[i, -i, 0]], dtype="<f4"))
            )

    model = Stub()
    torch = SimpleNamespace(inference_mode=inference_mode, from_numpy=convert)
    logits, elapsed = net.infer(torch, model, sequences, reverse)
    assert model.order == (list(range(4, -1, -1)) if reverse else list(range(5)))
    assert not clock.active and elapsed == [10, 11, 12, 13, 14]
    assert logits.dtype == np.dtype("<f4") and logits.shape == (5, 3)
    assert logits.tolist() == [[i, -i, 0] for i in range(5)]


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(3, "<f4"),
        np.zeros((1, 3), "<f8"),
        np.array([[0, np.inf, 2]], "<f4"),
        np.array([[0, 1, np.nan]], "<f4"),
    ],
)
def test_reject_bad_last_output_without_partial_result(small, bad):
    calls = []

    class Stub:
        def eval(self):
            pass

        def __call__(self, x, lengths):
            calls.append(int(x[0, 0, 0]))
            row = bad if len(calls) == 5 else np.zeros((1, 3), dtype="<f4")
            return SimpleNamespace(numpy=lambda: row)

    torch = SimpleNamespace(inference_mode=nullcontext, from_numpy=lambda x: x)
    with pytest.raises(Invalid, match="^wic1_output$"):
        net.infer(torch, Stub(), small[0][:5], True)
    assert calls == [4, 3, 2, 1, 0]


@pytest.fixture
def cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    enabled = torch.are_deterministic_algorithms_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(77)
            yield torch
        finally:
            torch.use_deterministic_algorithms(enabled)
            torch.set_num_threads(previous)


def test_mask_skips_projected_padding_and_its_gradients(cpu, small):
    xs, _ = small
    x, lengths = net._batch(xs, [0, 1, 2])
    lengths = cpu.from_numpy(lengths)
    clean = cpu.from_numpy(x)
    padded = clean.clone()
    pad = cpu.arange(x.shape[1])[None, :] >= lengths[:, None]
    padded[pad] = cpu.finfo(cpu.float32).max
    padded.requires_grad_()
    model = net.build(cpu).eval()
    with cpu.no_grad():
        # Zero hidden states still yield nonzero projected padding without a mask.
        model.project.bias.fill_(0.75)
    logits = model(padded, lengths)
    assert cpu.isfinite(logits).all() and cpu.equal(logits, model(clean, lengths))
    logits.sum().backward()
    assert not padded.grad[pad].count_nonzero()
    assert padded.grad[~pad].count_nonzero()
    with cpu.no_grad():
        for i, n in enumerate(lengths.tolist()):
            single = model(clean[i : i + 1, :n], lengths[i : i + 1])
            cpu.testing.assert_close(logits[i], single[0], rtol=2e-5, atol=2e-6)
    for invalid in (
        lengths.float(),
        lengths[:, None],
        lengths[:1],
        cpu.tensor([2, 8, 5]),
        cpu.tensor([3, 9, 5]),
    ):
        with pytest.raises(Invalid, match="^wic1_batch$"):
            model(clean, invalid)


def test_reference_unpadded_convolution_and_attention_heads(cpu, small):
    model = net.build(cpu).eval()
    assert model.dropout.p == 0.1
    assert len(net.export(model)) == 610204
    with cpu.no_grad():
        x = cpu.from_numpy(small[0][1].copy())
        n = len(x)
        result = model(x[None], cpu.tensor([n]))
        normalized = (x - x.mean(1, keepdim=True)) / cpu.sqrt(
            x.var(1, correction=0, keepdim=True) + 1e-5
        )
        gelu = cpu.nn.functional.gelu
        p = gelu(normalized @ model.project.weight.T + model.project.bias)
        edges = cpu.nn.functional.pad(p, (0, 0, 1, 1))
        local = sum(edges[k : k + n] @ model.conv.weight[:, :, k].T for k in range(3))
        states = p + gelu(local + model.conv.bias)
        pooled = [
            (states @ w + b).softmax(0) @ states
            for w, b in zip(model.attention.weight, model.attention.bias, strict=True)
        ]
        vector = cpu.cat([*pooled, states.mean(0)])
        expected = model.head.weight @ vector + model.head.bias
        cpu.testing.assert_close(result[0], expected, rtol=2e-5, atol=2e-6)


def test_two_fresh_fits_two_batches_and_independent_inference_orders(cpu, small):
    xs, ys = small
    progress = []

    def report(epoch):
        progress.append(epoch)
        cpu.rand(19)  # Progress reporting cannot change the dropout trajectory.

    cpu.manual_seed(20261217)
    initial = sha(net.export(net.build(cpu)))
    state = cpu.get_rng_state().clone()
    first, log = net.train(cpu, xs, ys, progress=report)
    assert cpu.equal(state, cpu.get_rng_state())
    cpu.manual_seed(3)
    second, repeated = net.train(cpu, xs, ys)
    assert net.export(first) == net.export(second)
    assert log == repeated and log.keys() == {"origin", "final", "epochs"}
    assert log["origin"] == initial != log["final"] == sha(net.export(first))
    assert progress == list(range(1, 9)) and len(log["epochs"]) == 8
    rng = cpu.Generator(device="cpu").manual_seed(20261217)
    for epoch in log["epochs"]:
        order = cpu.randperm(6, generator=rng).reshape(2, 3).tolist()
        assert epoch.keys() == {"order", "loss", "max_grad"}
        assert epoch["order"] == sha(encode(order))
        for k in ("loss", "max_grad"):
            assert type(epoch[k]) is float and np.isfinite(epoch[k]) and epoch[k] >= 0
    assert max(row["max_grad"] for row in log["epochs"]) > 1
    first.train()
    a, time_a = net.infer(cpu, first, xs[:5], False)
    b, time_b = net.infer(cpu, second, xs[:5], True)
    assert a.tobytes() == b.tobytes() and np.isfinite(a).all()
    assert all(type(t) is int and t > 0 for t in time_a + time_b)
    assert net.export(first) == net.export(second)
