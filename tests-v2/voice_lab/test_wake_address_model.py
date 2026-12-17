"""WN4-M. Artificial feature matrices only. Torch tests also run in the CPU lab."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import wake_address_model as model


def _cases(n, seed=6):
    rng = np.random.default_rng(seed)
    return [(rng.random((76, 24), dtype=np.float32), int(i % 3 != 0)) for i in range(n)]


def test_population_training_scales_and_clipped_diagnostic():
    rows = model._rows(_cases(3), 3)
    for r in rows:
        r.x[:, 2] = 2
        r.x.flags.writeable = False
    params = model.base.estimate(rows)
    population = np.vstack([r.x for r in rows]).astype(np.float64)
    np.testing.assert_array_equal(params[0], population.mean(0).astype("<f4"))
    np.testing.assert_array_equal(
        params[1], np.maximum(population.std(0), 1e-6).astype("<f4")
    )
    x, y = model._inputs(rows, params)
    assert x.dtype == np.float32 and x.shape == (3, 76, 24)
    assert not x[:, :, 2].any() and y.dtype == np.int64 and y.tolist() == [0, 1, 1]
    held = np.full((76, 24), 100, dtype="<f4")
    held[0] *= -1
    check, _ = model._inputs(model._rows([(held, 1)], 1), params)
    assert (check[0, 0] == -6).all() and (check[0, 1:] == 6).all()
    assert not np.shares_memory(check, held)


def test_recipe_and_batch_order_keep_the_last_partial_without_extra_copies():
    assert (model.SEED, model.BATCH, model.EPOCHS) == (2026121704, 64, 16)
    x = np.arange(129)
    order = np.random.default_rng(model.SEED).permutation(len(x))
    parts = list(model._batches((x, x % 2), order))
    assert [len(b) for b, _ in parts] == [64, 64, 1]
    np.testing.assert_array_equal(np.concatenate([b for b, _ in parts]), order)
    np.testing.assert_array_equal(np.concatenate([y for _, y in parts]), order % 2)


@pytest.mark.parametrize("value", [None, "1", True, np.int32(1), -1, 2, 1.0])
def test_labels_fail_before_any_training(value):
    valid = _cases(1)
    bad = [(valid[0][0], value)]
    for a, b in ((bad, valid), (valid, bad)):
        with pytest.raises(Invalid, match="wn4m_label"):
            model.learn(None, a, b)


def test_empty_oversized_or_malformed_inputs_and_no_partial_window():
    ok = _cases(1)
    x, _ = ok[0]
    for bad in ([], None, ok * 5833, [(x,)], [(x, 0, 1)]):
        with pytest.raises(Invalid):
            model.learn(None, bad, ok)
    with pytest.raises(Invalid):
        model.learn(None, ok, ok * 325)
    for bad in (
        None,
        x[:-1],
        x.T,
        x[None],
        x.astype("f8"),
        x * np.inf,
        np.full_like(x, np.nan),
    ):
        with pytest.raises(Invalid, match="wn4m_window"):
            model.learn(None, ok, [(bad, 1)])
        with pytest.raises(Invalid, match="wn4m_window"):
            model.classify(None, None, None, bad)
    for bad in (None, (x,), (x[0], x[0, :-1]), (x[0], np.full(24, 1e-7, dtype="<f4"))):
        with pytest.raises(Invalid):
            model.classify(None, None, bad, x)


def test_loss_per_example_not_per_sum_of_weights():
    labels = np.array([1, 0, 1], dtype=np.int64)

    def ce(logits, y, *, reduction):
        assert reduction == "none" and y is labels
        return logits

    fake = SimpleNamespace(
        nn=SimpleNamespace(functional=SimpleNamespace(cross_entropy=ce))
    )
    assert model.loss(fake, np.array([1.0, 3.0, 2.0]), labels) == 3
    with pytest.raises(Invalid, match="wn4m_loss"):
        model.loss(fake, np.array([1.0, np.nan, 2.0]), labels)


def test_weight_packet_rejects_bad_size_nonfinite_and_small_scales_before_torch():
    assert model.SIZE == 442312
    raw = np.ones(model.SIZE // 4, dtype="<f4")
    for bad in (None, bytearray(raw), raw.tobytes()[:-4], raw.tobytes() + bytes(4)):
        with pytest.raises(Invalid, match="wn4m_size"):
            model.restore(None, bad)
    for k, value in (
        (0, np.nan),
        (47, np.inf),
        (-1, -np.inf),
        (24, 0),
        (27, 9e-7),
        (32, -1),
    ):
        broken = raw.copy()
        broken[k] = value
        with pytest.raises(Invalid):
            model.restore(None, broken.tobytes())


def test_tensor_double_checks_layout_endianness_and_all_bytes(monkeypatch):
    class Tensor:
        def __init__(self, x):
            self.x, self.shape = x, x.shape

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.x

    class Net:
        def load_state_dict(self, state, *, strict):
            assert strict
            self.state = state

        def eval(self):
            self.evaluated = True

        def state_dict(self):
            return self.state

    monkeypatch.setattr(model, "network", lambda torch: Net())
    raw = np.arange(110578, dtype="<f4")
    params, net = model.restore(SimpleNamespace(from_numpy=Tensor), raw.tobytes())
    assert net.evaluated and len(net.state) == 30
    np.testing.assert_array_equal(params[0], raw[:24])
    np.testing.assert_array_equal(params[1], raw[24:48])
    assert net.state["stem.0.weight"].x[0, 0, 0] == 48
    assert net.state["blocks.3.3.weight"].shape == (64, 64, 1)
    np.testing.assert_array_equal(net.state["head.bias"].x, raw[-2:])
    assert model.dump(params, net) == raw.tobytes()
    net.state["head.weight"].x.flat[1] = np.nan
    with pytest.raises(Invalid):
        model.dump(params, net)
    net.state.pop("head.weight")
    with pytest.raises(Invalid, match="wn4m_layout"):
        model.dump(params, net)


@pytest.fixture
def cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(16)
            yield torch
    finally:
        torch.set_num_threads(previous)


def test_forward_matches_centered_residual_reference_and_backward(cpu):
    net = model.network(cpu)
    state = net.state_dict()
    assert sum(p.numel() for p in net.parameters()) == 110530
    functions = cpu.nn.functional

    def affine(key):
        return state[key + ".weight"], state[key + ".bias"]

    batch = cpu.randn(3, 76, 24)
    x = functions.conv1d(batch.transpose(1, 2), *affine("stem.0"), padding=3)
    x = functions.gelu(functions.group_norm(x, 8, *affine("stem.1")))
    for i, d in enumerate((1, 2, 4, 8)):
        block = f"blocks.{i}."
        z = functions.conv1d(x, *affine(block + "0"), padding=2 * d, dilation=d)
        z = functions.gelu(functions.group_norm(z, 8, *affine(block + "1")))
        x = functions.gelu(x + functions.conv1d(z, *affine(block + "3")))
    pooled = cpu.cat([x.mean(2), x.amax(2)], dim=1)
    expected = functions.linear(pooled, *affine("head"))
    actual = net(batch)
    cpu.testing.assert_close(actual, expected)
    assert actual.shape == (3, 2)
    y = cpu.tensor([0, 1, 0])
    loss = model.loss(cpu, actual, y)
    logp = cpu.log_softmax(actual, dim=1)
    cpu.testing.assert_close(loss, -(2 * logp[0, 0] + logp[1, 1] + 2 * logp[2, 0]) / 3)
    loss.backward()
    assert all(
        p.grad is not None and cpu.isfinite(p.grad).all() for p in net.parameters()
    )
    with pytest.raises(Invalid, match="wn4m_batch"):
        net(batch[:, :75])


def test_class_one_softmax_without_threshold_and_invalid_logits(cpu):
    x, _ = _cases(1)[0]
    params = (np.zeros(24, dtype="<f4"), np.ones(24, dtype="<f4"))

    def feed(z):
        assert cpu.is_inference_mode_enabled()
        cpu.testing.assert_close(z[0], cpu.from_numpy(x))
        return cpu.tensor([[0.0, math.log(3)]])

    p = model.classify(cpu, feed, params, x)
    assert type(p) is float and p == pytest.approx(0.75)
    for bad in (
        None,
        cpu.zeros(2),
        cpu.zeros(1, 2, dtype=cpu.float64),
        cpu.zeros(1, 3),
        cpu.tensor([[0.0, float("-inf")]]),
    ):
        with pytest.raises(Invalid, match="wn4m_logits"):
            model.classify(cpu, lambda z: bad, params, x)


def test_two_batches_repeat_and_diagnostic_cannot_change_fit(cpu, monkeypatch):
    monkeypatch.setattr(model, "EPOCHS", 2)
    train, held = _cases(65), _cases(3, 4)
    events = []
    saved = model.loss
    calls = []

    def loss(torch, logits, y):
        measured = saved(torch, logits, y)
        calls.append((len(y), measured.item()))
        return measured

    monkeypatch.setattr(model, "loss", loss)
    raw, history = model.learn(
        cpu, train, held, progress=lambda *args: events.append(args)
    )
    assert [n for n, _ in calls] == [64, 1, 3] * 2
    assert events == [(i, *pair) for i, pair in enumerate(history, 1)]
    for epoch in range(2):
        first, tail, check = calls[epoch * 3 : epoch * 3 + 3]
        assert history[epoch] == [(first[1] * 64 + tail[1]) / 65, check[1]]
    again, repeat = model.learn(cpu, train, held)
    assert (raw, history) == (again, repeat)
    other, diagnostic = model.learn(cpu, train, _cases(4, 99))
    assert raw == other and history != diagnostic
    assert [pair[0] for pair in history] == [pair[0] for pair in diagnostic]
    params, restored = model.restore(cpu, raw)
    assert not restored.training and model.dump(params, restored) == raw
    p = model.classify(cpu, restored, params, held[0][0])
    assert math.isfinite(p) and 0 <= p <= 1
    other_params, other_net = model.restore(cpu, again)
    assert p == model.classify(cpu, other_net, other_params, held[0][0])


def test_fixed_optimizer_schedule_without_torch(monkeypatch):
    from contextlib import nullcontext

    events = []
    order = []
    train, held = _cases(65), _cases(2, 17)

    def optimizer(parameters, **options):
        assert parameters is net and options == dict(
            lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False
        )
        return SimpleNamespace(
            zero_grad=lambda *, set_to_none: events.append(("zero", set_to_none)),
            step=lambda: events.append("step"),
        )

    def clip(parameters, maximum, *, error_if_nonfinite, foreach):
        assert parameters is net and maximum == 5 and error_if_nonfinite and not foreach
        events.append("clip")

    class Net:
        def parameters(self):
            return self

        def train(self):
            self.training = True

        def eval(self):
            self.training = False

        def __call__(self, x):
            return self.training

    def loss(torch, training, y):
        if training:
            order.extend(y.tolist())
        return SimpleNamespace(
            item=lambda: 0.5 if training else 0.75,
            backward=lambda: events.append("backward"),
        )

    net = Net()
    fake = SimpleNamespace(
        manual_seed=events.append,
        optim=SimpleNamespace(AdamW=optimizer),
        nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=clip)),
        from_numpy=lambda v: v,
        inference_mode=nullcontext,
    )
    monkeypatch.setattr(model, "network", lambda t: net)
    monkeypatch.setattr(model, "loss", loss)
    monkeypatch.setattr(model, "dump", lambda params, n: b"final")
    raw, history = model.learn(fake, train, held)
    assert raw == b"final" and history == [[0.5, 0.75]] * 16
    assert events == [2026121704] + [("zero", True), "backward", "clip", "step"] * 32
    rng = np.random.default_rng(2026121704)
    assert order == [train[i][1] for _ in range(16) for i in rng.permutation(65)]
