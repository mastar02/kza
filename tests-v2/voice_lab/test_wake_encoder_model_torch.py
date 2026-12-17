"""CPU checks for WN8-M with artificial sequences and no encoder dependency."""

import numpy as np
import pytest

from experiment import Invalid
from test_wake_encoder_model import _cases
import wake_encoder_model as m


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


def _reference(t, state, x):
    """One unpadded sequence, one softmax per anchor, independent reductions."""
    f = t.nn.functional

    def affine(key):
        return state[key + ".weight"], state[key + ".bias"]

    h = f.linear(x, *affine("stem.0"))
    h = f.gelu(f.layer_norm(h, (48,), *affine("stem.1"))).T.unsqueeze(0)
    for i, dilation in enumerate((1, 3)):
        root = f"blocks.{i}."
        z = f.conv1d(h, *affine(root + "0"), dilation=dilation, padding=2 * dilation)
        z = f.gelu(f.layer_norm(z.transpose(1, 2), (48,), *affine(root + "1")))
        h = f.gelu(h + f.conv1d(z.transpose(1, 2), *affine(root + "3")))
    h = h[0].T
    scores = f.linear(h, *affine("salience"))
    time = t.arange(len(h), dtype=t.float32)
    span = len(h) - 1
    values = []
    for i, width in enumerate((0.18 * max(1, span), min(0.14 * max(1, span), 20))):
        for j in range(5):
            distance = (time - span * j / 4) / width
            weights = t.softmax(4 * t.tanh(scores[:, i] / 4) - 0.5 * distance**2, dim=0)
            values.append((weights[:, None] * h).sum(0))
    pooled = t.cat([*values, h.mean(0), h.amax(0)])
    return f.linear(f.gelu(f.linear(pooled, *affine("head.1"))), *affine("head.3"))


def test_unequal_batch_matches_single_and_excludes_padding_from_all_gradients(cpu):
    net = m.network(cpu).eval()
    assert sum(p.numel() for p in net.parameters()) == 126837
    n = cpu.tensor([1, 7, 85, 233])
    x = cpu.randn(4, 233, 1280, requires_grad=True)
    mask = cpu.arange(233)[None, :] >= n[:, None]
    logits = net(x, n)
    assert logits.shape == (4, 3)
    with cpu.no_grad():
        baseline = net(x, n)
        for pad in (-1e6, float("nan"), float("inf")):
            assert cpu.equal(baseline, net(x.masked_fill(mask[:, :, None], pad), n))
        reverse = net(x.flip((0,)), n.flip((0,))).flip((0,))
        cpu.testing.assert_close(baseline, reverse, rtol=3e-5, atol=4e-5)
        for i, length in enumerate(n.tolist()):
            expected = _reference(cpu, net.state_dict(), x[i, :length])
            solo = net(x[i : i + 1, :length], n[i : i + 1])[0]
            cpu.testing.assert_close(baseline[i], expected, rtol=3e-5, atol=4e-5)
            cpu.testing.assert_close(baseline[i], solo, rtol=3e-5, atol=4e-5)
    y = cpu.tensor([0, 1, 2, 2])
    loss = m.loss(cpu, logits, y)
    cpu.testing.assert_close(loss, -cpu.log_softmax(logits, 1)[cpu.arange(4), y].mean())
    loss.backward()
    assert cpu.isfinite(x.grad).all() and x.grad[~mask].abs().sum() > 0
    assert not x.grad[mask].count_nonzero().item()
    assert all(
        p.grad is not None and cpu.isfinite(p.grad).all() for p in net.parameters()
    )


def test_bad_lengths_or_precision_and_nonfinite_valid_values_are_rejected(cpu):
    net = m.network(cpu)
    x = cpu.randn(1, 5, 1280)
    for n in (
        cpu.tensor([0]),
        cpu.tensor([6]),
        cpu.tensor([2.0, 3.0]),
        cpu.tensor(5),
        cpu.tensor([5.0]),
    ):
        with pytest.raises(Invalid, match="wn8m_batch"):
            net(x, n)
    for bad in (x[0], x.double(), x[:, :, :40], cpu.full_like(x, float("inf"))):
        with pytest.raises(Invalid):
            net(bad, cpu.tensor([5]))


def _ordered(repetitions, seed):
    # On/off use the same multiset in different order. The other rows
    # change the initial order or only the last segment. Same length always.
    bases = np.random.default_rng(7).choice([-1.0, 1.0], size=(5, 1280))
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(repetitions):
        durations = (4, 3, 3, 4) if i % 2 else (3, 4, 4, 3)
        for tokens, label in (
            ([0, 1, 2, 3], "on"),
            ([0, 2, 1, 3], "off"),
            ([1, 0, 2, 3], "reject"),
            ([0, 1, 2, 4], "reject"),
            ([0, 2, 1, 4], "reject"),
        ):
            x = np.repeat(bases[tokens], durations, axis=0)
            x += rng.normal(scale=0.04, size=x.shape)
            rows.append((x.astype("<f2").astype("f4"), label))
    return rows


def test_learns_order_and_late_reversal_on_controlled_fixture(cpu):
    train, held = _ordered(32, 701), _ordered(4, 702)
    raw, history = m.learn(cpu, train, held)
    assert len(history) == 18 and history[-1][0] < history[0][0]
    net, params = m.restore(cpu, raw)
    assert not net.training and m.dump(params, net) == raw
    for x, label in held:
        p = m.classify(cpu, net, params, x)
        assert sum(p) == pytest.approx(1.0) and p[m.LABELS.index(label)] >= 0.99


def test_determinism_and_diagnostic_never_updates_scaling_rng_or_weights(
    cpu, monkeypatch
):
    monkeypatch.setattr(m, "EPOCHS", 2)
    train, held = _cases(33), _cases(3, 99)
    raw, history = m.learn(cpu, train, held)
    assert m.learn(cpu, train, held) == (raw, history)
    alt, other = m.learn(cpu, train, [(np.full((13, 1280), 300, np.float32), "off")])
    assert raw == alt and history != other
    assert [v[0] for v in other] == [v[0] for v in history]
    assert m.classify(cpu, *m.restore(cpu, raw), held[0][0]) == m.classify(
        cpu, *m.restore(cpu, alt), held[0][0]
    )
