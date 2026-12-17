"""WN3 tests use no speech. Linux also exercises the exact CPU kernels."""

import json

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import wake_dense_fit as fit
import wake_dense_model as model


@pytest.fixture()
def cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(66)
            yield torch
    finally:
        torch.set_num_threads(previous)


def example(n, offset=0):
    x = np.random.default_rng(n).normal(size=(n, 24)).astype(np.float32) + np.float32(
        offset
    )
    return model.base.Entry("off", (0, 1) + (5,) * (n - 2), x)


def test_internal_seals_and_private_outputs(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    weights = b"x"
    runner = fit.source()
    assert runner["protocol"] == fit.PLAN
    history = [[0.9, 1.0]] * 24
    data = fit.report("a" * 40, runner, "f" * 64, weights, history, {})
    parsed = json.loads(data)
    assert parsed["timing_git"] == fit.TIMING_GIT
    assert parsed["production_authorized"] is False
    p = root / fit.REPLICAS[0]
    fit.store.store_new(root, p, {fit.BLOB: weights, fit.REPORT: data})
    pin = sha(data)
    assert fit.files(root, 1, pin) == (data, weights)
    for idx, seal in ((1, "0" * 64), (True, pin), (2, pin), (1, 0)):
        with pytest.raises(Invalid):
            fit.files(root, idx, seal)
    (p / fit.BLOB).write_bytes(b"y")
    with pytest.raises(Invalid):
        fit.files(root, 1, pin)
    for values in (
        history[:-1],
        [[True, 0.8]] * 24,
        [[0.1, float("nan")]] * 24,
        [[-0.2, 1.0]] * 24,
    ):
        with pytest.raises(Invalid):
            fit.report("a" * 40, runner, "f" * 64, weights, values, {})


def test_missing_alignment_is_not_an_exclusion_rule(monkeypatch):
    monkeypatch.setattr(
        fit.times, "load", lambda *unused: ([], [None], dict(aligned=3240))
    )
    with pytest.raises(Invalid, match="wn3_alignment"):
        fit.data(None, "1" * 64)


def test_loss_exact_step_mean_by_wave(cpu):
    a, b = example(17), example(49)
    net = model.base.network(cpu)
    expected = []
    for e in (a, b):
        logits, _ = model.base.forward(net, cpu.from_numpy(e.x)[None])
        s = cpu.log_softmax(logits[0], dim=1)
        expected.append(
            -sum(s[i, k].item() for i, k in enumerate(e.targets)) / len(e.x)
        )
    loss = model.loss(cpu, net, [a, b])
    assert loss.item() == pytest.approx(sum(expected) / 2, abs=1e-6)
    loss.backward()
    assert all(cpu.isfinite(p.grad).all() for p in net.parameters())
    for targets in (a.targets[:-1], (False,) * 17, (-100,) * 17, (10,) * 17):
        with pytest.raises(Invalid):
            model.loss(cpu, net, [model.base.Entry(a.role, targets, a.x)])


def test_training_repeats_and_reserve_cannot_change_weights(cpu, monkeypatch):
    monkeypatch.setattr(model.base, "EPOCHS", 2)
    train = [example(11), example(18)]
    raw, history = model.learn(cpu, train, [example(7)])
    alt, h = model.learn(cpu, train, [example(34, -12)])
    assert alt == raw and history != h and [r[0] for r in h] == [r[0] for r in history]
    params, net = model.base.restore(cpu, raw)
    y = example(40).x
    a = model.classify(cpu, net, params, y)
    assert a == pytest.approx(model.classify(cpu, net, params, y, stride=4), abs=1e-5)
    assert 0 <= sum(a) <= 1.000001
    assert sum(model.internal(cpu, net, params, train)["off"].values()) == 2
    for q in (y[:0], y[0], y.astype(np.float64), np.full_like(y, np.nan)):
        with pytest.raises(Invalid):
            model.classify(cpu, net, params, q)
    with pytest.raises(Invalid):
        model.classify(cpu, net, params, y, stride=False)


def test_only_final_step_decides(cpu, monkeypatch):
    x = example(8).x

    def forward(net, block, state):
        z = cpu.zeros((1, block.shape[1], 10))
        z[0, :, 5] = 100.0
        z[0, -1, 4] = 200.0
        return z, None

    monkeypatch.setattr(model.base, "forward", forward)
    assert model.classify(cpu, None, model.base.estimate([example(9)]), x)[0] > 0.99
