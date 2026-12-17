"""WN5-M. Generated matrices only, plus the real Torch path in the CPU lab."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import wake_complete_model as m


def _cases(n=3, seed=17):
    rng = np.random.default_rng(seed)
    return [
        (rng.standard_normal((4 * (1 + i % 3), 24), dtype=np.float32), m.LABELS[i % 3])
        for i in range(n)
    ]


def _params():
    return np.zeros(24, np.float32), np.ones(24, np.float32)


def test_exact_population_scales_batch_shapes_and_permutation():
    assert (m.SEED, m.BATCH, m.EPOCHS) == (2026121705, 64, 18)
    assert m.LABELS == ("on", "off", "reject")
    raw = _cases(129)
    for x, _ in raw:
        x[:, 1] = 7
        x.flags.writeable = False
    rows = m._rows(raw, 129)
    params = m.base.estimate(rows)
    population = np.concatenate([x for x, _ in raw]).astype("f8")
    np.testing.assert_array_equal(params[0], population.mean(0).astype("f4"))
    np.testing.assert_array_equal(
        params[1], np.maximum(population.std(0), 1e-6).astype("f4")
    )
    order = np.random.default_rng(m.SEED).permutation(len(rows))
    batches = list(m._batches(rows, order, params))
    assert [len(y) for _, _, y in batches] == [64, 64, 1]
    offset = 0
    for x, lengths, y in batches:
        assert x.shape == (len(y), max(lengths), 24)
        assert x.dtype == np.float32 and lengths.dtype == y.dtype == np.int64
        for padded, n, label in zip(x, lengths, y, strict=True):
            index = order[offset]
            original = raw[index][0]
            assert n == len(original) and label == index % 3
            np.testing.assert_array_equal(padded[:n], m.base.standard(original, params))
            assert not padded[n:].any()
            offset += 1
    assert offset == len(raw)
    hold = np.full((424, 24), np.finfo(np.float32).max, dtype=np.float32)
    hold[0] *= -1
    out = m._scaled(hold, params)
    assert (out[0] == -6).all() and (out[1:] == 6).all()


@pytest.mark.parametrize(
    "label", [None, True, 1, "ON", " off", "no", np.str_("off"), ["reject"]]
)
def test_label_requires_literal_python_string_in_both_sets(label):
    ok = _cases(1)
    bad = [(ok[0][0], label)]
    for a, b in ((bad, ok), (ok, bad)):
        with pytest.raises(Invalid, match="wn5m_label"):
            m.learn(None, a, b)


def test_invalid_populations_windows_and_scales_fail_before_torch():
    ok = _cases(1)
    x = ok[0][0]
    for bad in (None, (), [], ok * 8857, [(x,)], [(x, "on", 1)], [None]):
        with pytest.raises(Invalid):
            m.learn(None, bad, ok)
    with pytest.raises(Invalid, match="wn5m_rows"):
        m.learn(None, ok, ok * 541)
    with pytest.raises(Invalid, match="wn5m_progress"):
        m.learn(None, ok, ok, progress=False)
    for bad in (
        None,
        x[:0],
        x[:-1],
        x[None],
        x.T,
        np.resize(x, (6, 24)),
        np.resize(x, (428, 24)),
        x.astype("f8"),
        x.astype("i2"),
        np.full_like(x, np.nan),
        np.full_like(x, np.inf),
    ):
        with pytest.raises(Invalid, match="wn5m_window"):
            m.learn(None, ok, [(bad, "on")])
        with pytest.raises(Invalid, match="wn5m_window"):
            m.classify(None, None, None, bad)
    for bad in (None, (), (x[0], x[0, :2]), (x[0], np.full(24, 1e-7, "f4"))):
        with pytest.raises(Invalid):
            m.classify(None, None, bad, x)


def test_fixed_f32le_packet_rejects_bad_size_scale_and_nonfinite():
    assert m.SIZE == 643020
    raw = np.ones(160755, dtype="<f4")
    for bad in (None, bytearray(raw), raw.tobytes()[:-1], raw.tobytes() + b"\0"):
        with pytest.raises(Invalid, match="wn5m_size"):
            m.restore(None, bad)
    for i, value in (
        (0, np.nan),
        (25, 0),
        (47, -1),
        (29, 9e-7),
        (48, -np.inf),
        (-1, np.inf),
    ):
        broken = raw.copy()
        broken[i] = value
        with pytest.raises(Invalid):
            m.restore(None, broken.tobytes())


class _Tensor(np.ndarray):
    """Array adapter for exercising masks and flat I/O on a host without Torch."""

    @property
    def device(self):
        return SimpleNamespace(type="cpu")

    def to(self, dtype):
        return self.astype(dtype)

    def sum(self, dim):
        return np.asarray(self).sum(axis=dim).view(_Tensor)

    def amax(self, dim):
        return np.asarray(self).max(axis=dim).view(_Tensor)

    def masked_fill(self, mask, value):
        return np.where(mask, value, self).view(_Tensor)

    def unsqueeze(self, i):
        return np.expand_dims(self, i)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _arrays():
    return SimpleNamespace(
        is_tensor=lambda x: isinstance(x, _Tensor),
        isfinite=np.isfinite,
        float32=np.float32,
        int64=np.int64,
        arange=lambda n, device: np.arange(n, dtype=np.int64).view(_Tensor),
        from_numpy=lambda a: a.view(_Tensor),
        inference_mode=nullcontext,
        softmax=lambda x, dim: np.exp(x) / np.exp(np.asarray(x)).sum(axis=dim),
    )


def test_masked_pool_excludes_absent_zeros_even_for_all_negative_steps():
    lengths = np.array([4, 76, 80, 424], dtype=np.int64).view(_Tensor)
    batch = np.zeros((4, 424, 24), np.float32).view(_Tensor)
    mask = m._mask(_arrays(), batch, lengths)
    z = -np.arange(1, 425, dtype=np.float32)[None, None, ::-1]
    z = np.broadcast_to(z, (4, 64, 424)).view(_Tensor).masked_fill(mask, 0)
    for n in (76, 424):
        mean, peak = m._pool(z[:, :, :n], mask[:, :, :n])
        for i, steps in enumerate(lengths):
            actual = np.asarray(z[i, :, : min(n, steps)])
            np.testing.assert_array_equal(mean[i], actual.mean(1))
            np.testing.assert_array_equal(peak[i], actual.max(1))
            assert np.all(peak[i] < 0)


def test_packet_order_reload_and_tampered_state(monkeypatch):
    class Net:
        def load_state_dict(self, state, strict):
            assert strict
            self.state = state

        def eval(self):
            self.evaluated = True

        def state_dict(self):
            return self.state

    monkeypatch.setattr(m, "network", lambda torch: Net())
    raw = np.arange(160755, dtype="<f4")
    net, params = m.restore(_arrays(), raw.tobytes())
    assert net.evaluated and len(net.state) == 42
    np.testing.assert_array_equal(params[0], raw[:24])
    np.testing.assert_array_equal(params[1], raw[24:48])
    assert net.state["stem.0.weight"][0, 0, 0] == 48
    assert net.state["blocks.5.3.weight"].shape == (64, 64, 1)
    assert net.state["head.weight"].shape == (3, 256)
    np.testing.assert_array_equal(net.state["head.bias"], raw[-3:])
    assert m.dump(params, net) == raw.tobytes()
    net.state["head.bias"][1] = np.inf
    with pytest.raises(Invalid):
        m.dump(params, net)
    net.state.pop("head.bias")
    with pytest.raises(Invalid, match="wn5m_layout"):
        m.dump(params, net)


def test_single_complete_utterance_and_closed_probability_order():
    arrays = _arrays()
    x = np.full((424, 24), 10, np.float32)

    def feed(batch, lengths):
        assert batch.shape == (1, 424, 24) and lengths.tolist() == [424]
        assert (batch == 6).all()
        return arrays.from_numpy(np.log(np.array([[2, 3, 5]], np.float32)))

    p = m.classify(arrays, feed, _params(), x)
    assert type(p) is tuple and all(type(v) is float for v in p)
    assert p == pytest.approx((0.2, 0.3, 0.5))
    for out in (
        None,
        np.full((1, 3), np.nan, "f4"),
        np.zeros((1, 2), "f4"),
        np.zeros((1, 3), "f8"),
    ):
        with pytest.raises(Invalid, match="wn5m_logits"):
            m.classify(
                arrays,
                lambda a, b: None if out is None else arrays.from_numpy(out),
                _params(),
                x,
            )
    arrays.softmax = lambda x, dim: np.ones(3)
    with pytest.raises(Invalid, match="wn5m_probability"):
        m.classify(arrays, feed, _params(), x)


def test_fixed_schedule_no_weighting_or_diagnostic_update(monkeypatch):
    train, held = _cases(65), _cases(5, 99)
    calls, steps, events = [], [], []

    class Net:
        def parameters(self):
            return self

        def train(self):
            self.training = True

        def eval(self):
            self.training = False

        def __call__(self, batch, lengths):
            assert batch.shape[:2] == (len(lengths), max(lengths))
            return self.training

    net = Net()

    def ce(training, y, *, reduction):
        assert reduction == "mean" and training is net.training
        calls.append((training, y.tolist()))
        return SimpleNamespace(
            item=lambda: float(len(y)), backward=lambda: steps.append("backward")
        )

    def adam(params, **kw):
        assert params is net and kw == dict(
            lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False
        )
        return SimpleNamespace(
            zero_grad=lambda *, set_to_none: steps.append(("zero", set_to_none)),
            step=lambda: steps.append("step"),
        )

    def clip(params, n, *, error_if_nonfinite, foreach):
        assert params is net and n == 5 and error_if_nonfinite and not foreach
        steps.append("clip")

    arrays = _arrays()
    arrays.get_num_threads = lambda: 2
    arrays.are_deterministic_algorithms_enabled = lambda: True
    arrays.manual_seed = lambda seed: steps.append(seed)
    arrays.nn = SimpleNamespace(
        functional=SimpleNamespace(cross_entropy=ce),
        utils=SimpleNamespace(clip_grad_norm_=clip),
    )
    arrays.optim = SimpleNamespace(AdamW=adam)
    monkeypatch.setattr(m, "network", lambda torch: net)

    def export(params, model):
        assert model is net and not net.training
        for p, expected in zip(
            params, m.base.estimate(m._rows(train, 65)), strict=True
        ):
            np.testing.assert_array_equal(p, expected)
        return b"last"

    monkeypatch.setattr(m, "dump", export)
    raw, history = m.learn(
        arrays, train, held, progress=lambda *args: events.append(args)
    )
    assert raw == b"last" and history == [[(64 * 64 + 1) / 65, 5.0]] * 18
    assert events == [(i, *row) for i, row in enumerate(history, 1)]
    assert steps == [m.SEED] + [("zero", True), "backward", "clip", "step"] * (18 * 2)
    rng = np.random.default_rng(m.SEED)
    expected = []
    for _ in range(18):
        labels = (rng.permutation(65) % 3).tolist()
        expected.extend(
            [(True, labels[:64]), (True, labels[64:]), (False, [0, 1, 2, 0, 1])]
        )
    assert calls == expected
    arrays.nn.functional.cross_entropy = lambda *a, **kw: np.array(float("nan"))
    with pytest.raises(Invalid, match="wn5m_loss"):
        m.loss(arrays, None, None)
    arrays.are_deterministic_algorithms_enabled = lambda: False
    with pytest.raises(Invalid, match="wn5m_cpu"):
        m.learn(arrays, train, held)


@pytest.fixture
def cpu():
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            yield torch
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)
        torch.set_num_threads(threads)


def _unbatched_reference(torch, params, x):
    """Independent, unpadded execution with no mask or lengths."""
    fn = torch.nn.functional

    def affine(name):
        return params[name + ".weight"], params[name + ".bias"]

    def encode(y, key, d):
        z = fn.conv1d(
            y, *affine(key + ".0"), dilation=d or 1, padding=2 * d if d else 3
        )
        z = fn.layer_norm(z.transpose(1, 2), (64,), *affine(key + ".1"))
        return fn.gelu(z).transpose(1, 2)

    h = encode(x.T.unsqueeze(0), "stem", 0)
    for i, dilation in enumerate((1, 2, 4, 8, 16, 32)):
        key = f"blocks.{i}"
        z = encode(h, key, dilation)
        h = fn.gelu(h + fn.conv1d(z, *affine(key + ".3")))
    prefix = h[:, :, :76]
    pooled = torch.cat([h.mean(2), h.amax(2), prefix.mean(2), prefix.amax(2)], 1)
    return fn.linear(pooled, *affine("head"))[0]


def test_full_masked_network_matches_unpadded_reference_and_gradients(cpu):
    net = m.network(cpu)
    assert sum(p.numel() for p in net.parameters()) == 160707
    lengths = cpu.tensor([4, 72, 76, 80, 424], dtype=cpu.int64)
    x = cpu.randn(len(lengths), 424, 24, requires_grad=True)
    logits = net(x, lengths)
    assert logits.shape == (5, 3)
    mask = cpu.arange(424)[None, :] >= lengths[:, None]
    with cpu.no_grad():
        altered = x.masked_fill(mask[:, :, None], -1e6)
        assert cpu.equal(logits, net(altered, lengths))
        for i, n in enumerate(lengths.tolist()):
            ref = _unbatched_reference(cpu, net.state_dict(), x[i, :n])
            solo = net(x[i : i + 1, :n], lengths[i : i + 1])[0]
            cpu.testing.assert_close(logits[i], ref, rtol=2e-5, atol=3e-5)
            cpu.testing.assert_close(logits[i], solo, rtol=2e-5, atol=3e-5)
    y = cpu.tensor([0, 1, 2, 2, 2])
    ce = m.loss(cpu, logits, y)
    cpu.testing.assert_close(ce, -cpu.log_softmax(logits, 1)[cpu.arange(5), y].mean())
    ce.backward()
    assert cpu.isfinite(x.grad).all() and x.grad[~mask].abs().sum() > 0
    assert not x.grad[mask].count_nonzero().item()
    assert all(
        p.grad is not None and cpu.isfinite(p.grad).all() for p in net.parameters()
    )


def test_tensor_contract_and_bad_lengths(cpu):
    net = m.network(cpu)
    x = cpu.randn(1, 8, 24)
    for lengths in (
        cpu.tensor([4.0]),
        cpu.tensor([True]),
        cpu.tensor(8),
        cpu.tensor([4, 8]),
        cpu.tensor([0]),
        cpu.tensor([5]),
        cpu.tensor([-4]),
        cpu.tensor([12]),
    ):
        with pytest.raises(Invalid, match="wn5m_batch"):
            net(x, lengths)
    for bad in (
        x.double(),
        x[0],
        x[:, :7],
        x[:, :, :20],
        cpu.full_like(x, float("nan")),
    ):
        with pytest.raises(Invalid, match="wn5m_batch"):
            net(bad, cpu.tensor([4]))


def test_repeatable_optimization_and_no_leak_from_changed_held(cpu, monkeypatch):
    # The full schedule is checked without Torch above. Use two epochs to
    # detect influence of the diagnostic on *subsequent* optimization.
    monkeypatch.setattr(m, "EPOCHS", 2)
    train, held = _cases(65), _cases(4, 47)
    raw, history = m.learn(cpu, train, held)
    assert m.learn(cpu, train, held) == (raw, history)
    variant = [(np.full((76, 24), 1e3, np.float32), "off")]
    other, trajectory = m.learn(cpu, train, variant)
    assert other == raw and trajectory != history
    assert [v[0] for v in history] == [v[0] for v in trajectory]
    net, params = m.restore(cpu, raw)
    assert not net.training and m.dump(params, net) == raw
    p = m.classify(cpu, net, params, held[0][0])
    assert len(p) == 3 and sum(p) == pytest.approx(1.0)
    assert p == m.classify(cpu, *m.restore(cpu, other), held[0][0])
