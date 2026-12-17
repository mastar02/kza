"""WN6-M tests use only generated probability arrays, never audio or text."""

from contextlib import nullcontext
from itertools import product
import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import wake_posterior_model as m


def _path(*tokens):
    return np.eye(41, dtype=np.float32)[list(tokens)]


def _cases(n, seed=17):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = rng.random((1 + i % 15, 41), dtype=np.float32)
        x /= x.sum(1, keepdims=True)
        rows.append((x, m.LABELS[i % 3]))
    return rows


def test_exact_contract_and_batch_permutation():
    assert (m.SEED, m.BATCH, m.EPOCHS) == (2026121706, 64, 18)
    assert m.LABELS == ("on", "off", "reject") and m.BANDS == 41
    assert m.INITIAL == tuple(range(6)) and m.SENSE == tuple(range(3, 16))
    assert m.ENDING == tuple(range(7, -1, -1))
    pairs = _cases(129)
    for x, _ in pairs:
        x.flags.writeable = False
    rows = m._rows(pairs, 129)
    order = np.random.default_rng(m.SEED).permutation(len(rows))
    batches = list(m._batches(rows, order))
    assert [len(y) for _, _, y in batches] == [64, 64, 1]
    offset = 0
    for b, lengths, y in batches:
        assert b.dtype == np.float32 and b.shape == (len(y), max(lengths), 41)
        assert y.dtype == lengths.dtype == np.int64
        for x, n, label in zip(b, lengths, y, strict=True):
            index = order[offset]
            assert label == index % 3 and len(pairs[index][0]) == n
            np.testing.assert_array_equal(x[:n], pairs[index][0])
            assert not x[n:].any()
            offset += 1
    assert offset == 129


@pytest.mark.parametrize(
    "invalid", [1, True, None, np.str_("on"), "on ", "OFF", "blank", []]
)
def test_rejects_bad_labels_in_either_split_before_torch(invalid):
    ok = _cases(1)
    bad = [(ok[0][0], invalid)]
    for a, b in ((ok, bad), (bad, ok)):
        with pytest.raises(Invalid, match="wn6m_label"):
            m.learn(None, a, b)


def test_shape_probability_bounds_sum_and_c_contiguity():
    x = _path(0, 40, 1)
    for valid in (x, _path(40), _path(*([0] * 512)), x * 0.999981):
        m._window(valid)
    negative = x.copy()
    negative[0, 2] = -1e-7
    excessive = x.copy()
    excessive[0, 0] += 1e-7
    drift = x.copy()
    drift[1, 0] = 2.1e-5
    for bad in (
        None,
        x[0],
        x[None],
        x.T,
        np.asfortranarray(x),
        x[:0],
        x[:, 1:],
        x[::-1],
        _path(*([0] * 513)),
        x.astype("f8"),
        x.astype("i4"),
        np.full_like(x, np.nan),
        np.full_like(x, np.inf),
        negative,
        excessive,
        drift,
        x * 0.999979,
    ):
        with pytest.raises(Invalid, match="wn6m_window"):
            m.learn(None, _cases(1), [(bad, "reject")])
        with pytest.raises(Invalid, match="wn6m_window"):
            m.classify(None, None, (), bad)


def test_population_and_param_limits():
    a = _cases(1)
    for bad in (None, (), [], a * 8857, [(a[0][0],)], [(None, None, None)]):
        with pytest.raises(Invalid):
            m.learn(None, bad, a)
    with pytest.raises(Invalid, match="wn6m_rows"):
        m.learn(None, a, a * 541)
    with pytest.raises(Invalid, match="wn6m_progress"):
        m.learn(None, a, a, progress=1)
    for params in (None, [], (0,), (_path(1),)):
        with pytest.raises(Invalid, match="wn6m_params"):
            m.classify(None, None, params, a[0][0])


class _Array(np.ndarray):
    """Small adapter to test the actual clock and slot operations without Torch."""

    @property
    def device(self):
        return SimpleNamespace(type="cpu")

    def masked_fill(self, mask, value):
        return np.where(mask, value, self).view(_Array)

    def clamp(self, a, b):
        return self.clip(a, b)

    def clamp_min(self, a):
        return np.maximum(self, a)

    def clamp_max(self, b):
        return np.minimum(self, b)

    def abs(self):
        return np.abs(self)

    def flip(self, dims):
        return np.flip(self, axis=dims)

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
        cat=lambda xs, dim: np.concatenate(xs, axis=dim).view(_Array),
        int64=np.int64,
        float64=np.float64,
        arange=lambda n, device, dtype=np.int64: np.arange(n, dtype=dtype).view(_Array),
        tensor=lambda xs, dtype, device: np.array(xs, dtype=dtype).view(_Array),
        bmm=np.matmul,
        log1p=np.log1p,
        zeros_like=np.zeros_like,
        from_numpy=lambda x: x.view(_Array),
        inference_mode=nullcontext,
        is_tensor=lambda x: isinstance(x, _Array),
        float32=np.float32,
        isfinite=np.isfinite,
        softmax=lambda x, dim: np.exp(x) / np.exp(x).sum(axis=dim),
    )


def test_unequal_rows_padding_cannot_emit_or_shift_the_end():
    t = _arrays()
    x = t.from_numpy(np.stack([_path(0, 1, 2, 4, 5), _path(1, 0, 1, 0, 1)]))
    lengths = t.from_numpy(np.array([3, 5], np.int64))
    x[0, 3:] = np.nan
    p, missing = m._present(t, x, lengths)
    assert missing.sum() == 2 and not p[missing].any()
    q, _, right = m._clocks(t, p)
    slots = m._slots(t, p, q, right, m.ENDING)
    np.testing.assert_array_equal(slots[0], _trace([0, 1, 2])[3])
    np.testing.assert_array_equal(slots[1], _trace([1, 0, 1, 0, 1])[3])
    with pytest.raises(Invalid, match="wn6m_batch"):
        m._present(t, x, lengths + np.array([1, 0]))


def test_expected_counts_match_enumeration_of_all_ctc_paths():
    # Independent CTC draws. A repeated character after a blank starts again.
    p = np.array(
        [[0.2, 0.5, 0.3], [0, 0.6, 0.4], [1, 0, 0], [0.1, 0.7, 0.2]], np.float32
    )
    x = np.zeros((4, 41), np.float32)
    x[:, :3] = p
    expected = np.zeros(len(x))
    for path in product(range(3), repeat=len(x)):
        mass = math.prod(float(p[t, k]) for t, k in enumerate(path))
        for t, k in enumerate(path):
            if k and (t == 0 or k != path[t - 1]):
                expected[t] += mass
    q, u, v = m._clocks(_arrays(), x[None].view(_Array))
    np.testing.assert_allclose(q[0], expected, atol=5e-7)
    np.testing.assert_allclose(u[0], np.cumsum(expected) - expected, atol=5e-7)
    np.testing.assert_allclose(
        v[0], np.cumsum(expected[::-1])[::-1] - expected, atol=5e-7
    )


def _trace(tokens):
    torch = _arrays()
    x = _path(*tokens)[None].view(_Array)
    q, u, v = m._clocks(torch, x)

    def branch(clock, ranks):
        return m._slots(torch, x, q, clock, ranks)[0].numpy()

    return q[0].numpy(), branch(u, m.INITIAL), branch(u, m.SENSE), branch(v, m.ENDING)


def test_repetition_blank_reset_soft_confidence_and_single_step():
    q, prefix, _, ending = _trace([0, 2, 2, 0, 2, 4, 4])
    np.testing.assert_array_equal(q, [0, 1, 0, 0, 1, 1, 0])
    np.testing.assert_array_equal(prefix[:3, :-1], _path(2, 2, 4))
    np.testing.assert_array_equal(ending[-3:], prefix[:3])
    assert not prefix[3:].any() and not ending[:-3].any()
    assert prefix[1, -1] == pytest.approx(math.log1p(3) / math.log(513))
    assert not any(x.any() for x in _trace([0]))
    assert _trace([40])[3][-1, 40] == 1
    x = (0.8 * _path(0) + 0.2 * _path(5))[None].view(_Array)
    q, u, _ = m._clocks(_arrays(), x)
    weak = m._slots(_arrays(), np.ones_like(x), q, u, m.INITIAL)
    assert weak[0, 0, 0] == pytest.approx(0.2)
    assert not weak[0, 1:].any()


def test_order_long_gap_and_terminal_evidence_outside_initial_slots():
    words = list(range(1, 21))
    _, prefix, sense, end = _trace(words + [0] * 490 + [32, 33])
    _, a, b, near = _trace(words + [32, 33] + [0] * 490)
    np.testing.assert_array_equal(prefix, a)
    np.testing.assert_array_equal(sense, b)
    np.testing.assert_array_equal(prefix[:, :-1], _path(*range(1, 7)))
    np.testing.assert_array_equal(sense[:, :-1], _path(*range(4, 17)))
    np.testing.assert_array_equal(end[:, :-1], _path(*range(15, 21), 32, 33))
    np.testing.assert_array_equal(end[:, :-1], near[:, :-1])
    assert end[-2, -1] == pytest.approx(math.log1p(491) / math.log(513))
    assert near[-2, -1] == pytest.approx(math.log(2) / math.log(513))
    _, a, b, swapped = _trace(words + [0] * 490 + [33, 32])
    np.testing.assert_array_equal(a, prefix)
    np.testing.assert_array_equal(b, sense)
    assert not np.array_equal(swapped, end)
    assert not np.array_equal(_trace(words[::-1])[1], prefix)


def test_fixed_weights_strict_roundtrip_and_no_executable_deserialization(monkeypatch):
    class Net:
        def load_state_dict(self, state, *, strict):
            assert strict
            self.state = state

        def eval(self):
            self.evaluated = True

        def state_dict(self):
            return self.state

    assert m.SIZE == 237196
    raw = np.arange(59299, dtype="<f4")
    for bad in (None, bytearray(raw), raw.tobytes() + b"\0", raw.tobytes()[:-4]):
        with pytest.raises(Invalid, match="wn6m_size"):
            m.restore(None, bad)
    for i, value in ((0, np.nan), (1024, -np.inf), (-1, np.inf)):
        corrupt = raw.copy()
        corrupt[i] = value
        with pytest.raises(Invalid, match="wn6m_weights"):
            m.restore(None, corrupt.tobytes())
    monkeypatch.setattr(m, "network", lambda torch: Net())
    net, params = m.restore(_arrays(), raw.tobytes())
    assert params == () and net.evaluated and len(net.state) == 30
    assert net.state["stem.0.weight"].shape == (32, 42)
    assert net.state["initial.0.weight"].shape == (32, 6 * 33)
    assert net.state["sense.0.weight"].shape == (32, 13 * 33)
    assert net.state["ending.0.weight"].shape == (32, 8 * 33)
    np.testing.assert_array_equal(net.state["head.2.bias"], raw[-3:])
    assert m.dump(params, net) == raw.tobytes()
    net.state["head.2.bias"][2] = np.nan
    with pytest.raises(Invalid, match="wn6m_weights"):
        m.dump(params, net)
    net.state.pop("stem.0.weight")
    with pytest.raises(Invalid, match="wn6m_layout"):
        m.dump(params, net)


def test_single_phrase_inference_has_no_internal_threshold():
    x = _path(0, 1, 2, 3)
    x.flags.writeable = False

    def feed(batch, lengths):
        assert batch.shape == (1, 4, 41) and lengths.tolist() == [4]
        return np.log(np.array([[1, 3, 6]], dtype=np.float32)).view(_Array)

    p = m.classify(_arrays(), feed, (), x)
    assert type(p) is tuple and all(type(x) is float for x in p)
    assert p == pytest.approx((0.1, 0.3, 0.6))
    for out in (
        None,
        np.ones((1, 3), "f8"),
        np.zeros((1, 2), "f4"),
        np.full((1, 3), np.nan, "f4"),
    ):
        with pytest.raises(Invalid, match="wn6m_logits"):
            m.classify(
                _arrays(), lambda b, n: None if out is None else out.view(_Array), (), x
            )


def test_fixed_schedule_observes_but_never_updates_on_diagnostic(monkeypatch):
    t = _arrays()
    calls, steps, events = [], [], []

    class Net:
        def parameters(self):
            return self

        def train(self):
            self.training = True

        def eval(self):
            self.training = False

        def __call__(self, x, n):
            return self.training

    net = Net()

    def adam(params, **opts):
        assert params is net and opts == dict(
            lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False
        )
        return SimpleNamespace(
            zero_grad=lambda *, set_to_none: steps.append(set_to_none),
            step=lambda: steps.append("step"),
        )

    def ce(training, y, *, reduction):
        assert reduction == "mean"
        calls.append((training, y.tolist()))
        return SimpleNamespace(
            item=lambda: float(len(y)), backward=lambda: steps.append("backward")
        )

    def clip(params, n, *, error_if_nonfinite, foreach):
        assert params is net and n == 5 and error_if_nonfinite and not foreach
        steps.append("clip")

    t.get_num_threads = lambda: 2
    t.are_deterministic_algorithms_enabled = lambda: True
    t.manual_seed = lambda seed: steps.append(seed)
    t.optim = SimpleNamespace(AdamW=adam)
    t.nn = SimpleNamespace(
        functional=SimpleNamespace(cross_entropy=ce),
        utils=SimpleNamespace(clip_grad_norm_=clip),
    )
    monkeypatch.setattr(m, "network", lambda torch: net)
    monkeypatch.setattr(
        m,
        "dump",
        lambda params, network: b"last"
        if params == () and network is net and not net.training
        else None,
    )
    raw, history = m.learn(
        t, _cases(65), _cases(3, 7), progress=lambda *args: events.append(args)
    )
    assert raw == b"last" and history == [[(64 * 64 + 1) / 65, 3.0]] * 18
    assert events == [(i, *row) for i, row in enumerate(history, 1)]
    assert steps == [m.SEED] + [True, "backward", "clip", "step"] * (18 * 2)
    rng = np.random.default_rng(m.SEED)
    expected = []
    for _ in range(18):
        labels = (rng.permutation(65) % 3).tolist()
        expected.extend([(True, labels[:64]), (True, labels[64:]), (False, [0, 1, 2])])
    assert calls == expected
    t.nn.functional.cross_entropy = lambda *a, **kw: np.array(float("nan"))
    with pytest.raises(Invalid, match="wn6m_loss"):
        m.loss(t, None, None)
    t.get_num_threads = lambda: 3
    with pytest.raises(Invalid, match="wn6m_cpu"):
        m.learn(t, _cases(1), _cases(1))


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
            torch.manual_seed(29)
            yield torch
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn)
        torch.set_num_threads(threads)


def test_fractional_positions_move_unequal_features_into_adjacent_slots(cpu):
    p = np.zeros((24, 41), np.float32)
    for t in range(len(p)):
        p[t, 0] = 0.25 if t % 2 else 0.5
        p[t, 1 + t % 5] = 1 - p[t, 0]
    x = np.arange(48, dtype=np.float32).reshape(24, 2) / 8
    q, left, right = m._clocks(cpu, cpu.from_numpy(p[None]))
    # Consecutive steps never use the same nonblank symbol in this test.
    mass = 1 - p[:, 0]
    for positions, clock, end in [
        (m.INITIAL, left, False),
        (m.SENSE, left, False),
        (m.ENDING, right, True),
    ]:
        actual = m._slots(cpu, cpu.from_numpy(x[None]), q, clock, positions)[0].numpy()
        for i, rank in enumerate(positions):
            result = np.zeros(2)
            denom = 0
            for t, value in enumerate(mass):
                at = sum(mass[t + 1 :]) if end else sum(mass[:t])
                w = value * max(0, 1 - abs(at - rank))
                result += w * x[t]
                denom += w
            np.testing.assert_allclose(actual[i, :2], result / max(1, denom), atol=1e-6)


def test_padding_length_order_and_gradients(cpu):
    net = m.network(cpu)
    assert sum(p.numel() for p in net.parameters()) == 59299
    n = cpu.tensor([1, 11, 123, 512])
    p = cpu.softmax(cpu.randn(4, 512, 41), 2).requires_grad_()
    mask = cpu.arange(512)[None, :] >= n[:, None]
    logits = net(p, n)
    assert logits.shape == (4, 3)
    with cpu.no_grad():
        other = net(p.masked_fill(mask[:, :, None], -1e6), n)
        assert cpu.equal(logits, other)
        for padding in (float("nan"), float("inf")):
            assert cpu.equal(logits, net(p.masked_fill(mask[:, :, None], padding), n))
        rev = net(p.flip((0,)), n.flip((0,))).flip((0,))
        cpu.testing.assert_close(logits, rev, atol=3e-5, rtol=2e-5)
        for i, k in enumerate(n.tolist()):
            solo = net(p[i : i + 1, :k], n[i : i + 1])
            cpu.testing.assert_close(logits[i], solo[0], atol=3e-5, rtol=2e-5)
    y = cpu.tensor([0, 1, 2, 2])
    ce = m.loss(cpu, logits, y)
    cpu.testing.assert_close(ce, -cpu.log_softmax(logits, 1)[cpu.arange(4), y].mean())
    ce.backward()
    assert cpu.isfinite(p.grad).all() and not p.grad[mask].count_nonzero().item()
    assert p.grad[~mask].abs().sum() > 0
    assert all(
        v.grad is not None and cpu.isfinite(v.grad).all() for v in net.parameters()
    )


def test_actual_network_receives_initial_and_late_evidence_separately(cpu):
    net = m.network(cpu)
    captured = []
    for branch in (net.initial, net.sense, net.ending):
        branch.register_forward_pre_hook(
            lambda layer, args: captured.append(args[0].detach())
        )
    common = list(range(1, 21)) + [0] * 490
    x = cpu.from_numpy(np.stack([_path(*common, 32, 33), _path(*common, 33, 32)]))
    net(x, cpu.tensor([512, 512]))
    assert [tuple(a.shape) for a in captured] == [
        (2, 6 * 33),
        (2, 13 * 33),
        (2, 8 * 33),
    ]
    assert cpu.equal(captured[0][0], captured[0][1])
    assert cpu.equal(captured[1][0], captured[1][1])
    assert not cpu.equal(captured[2][0], captured[2][1])


def test_malformed_tensors(cpu):
    net = m.network(cpu)
    x = cpu.from_numpy(_path(1, 0, 1))[None]
    for bad in (
        cpu.tensor([0]),
        cpu.tensor([4]),
        cpu.tensor(3),
        cpu.tensor([3, 3]),
        cpu.tensor([1.0]),
    ):
        with pytest.raises(Invalid, match="wn6m_batch"):
            net(x, bad)
    for bad in (x.double(), x[0], x[:, :, :4], x * 0.9, x * float("nan"), x * -1):
        with pytest.raises(Invalid, match="wn6m_batch"):
            net(bad, cpu.tensor([3]))


def test_cpu_reproducibility_reload_and_diagnostic_isolation(cpu, monkeypatch):
    # Above we check the entire optimizer schedule. Two epochs here are
    # sufficient for a changed diagnostic to affect the next update.
    monkeypatch.setattr(m, "EPOCHS", 2)
    train, held = _cases(65), _cases(3, 99)
    raw, history = m.learn(cpu, train, held)
    assert m.learn(cpu, train, held) == (raw, history)
    alt, other = m.learn(cpu, train, [(_path(0, 0, 0, 0), "off")])
    assert raw == alt and history != other
    assert [v[0] for v in history] == [v[0] for v in other]
    net, params = m.restore(cpu, raw)
    assert not net.training and params == () and m.dump(params, net) == raw
    prediction = m.classify(cpu, net, params, held[0][0])
    assert len(prediction) == 3 and sum(prediction) == pytest.approx(1.0)
    assert prediction == m.classify(cpu, *m.restore(cpu, alt), held[0][0])
