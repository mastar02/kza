"""WN2: exclude the reserved groups and future frames even at boundaries."""

from collections import Counter

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import wake_sequence_fit as fit
import wake_sequence_model as model


def test_groups_partition_all_voices_and_frames_without_leakage(monkeypatch):
    a = fit.pairs.base.text.grid()[0]
    b = fit.pairs.grid()[0]
    monkeypatch.setattr(model, "prepare", lambda e, r: e)
    train, held = model.partition((e, None) for e in (*a, *b))
    assert len(train) == 2916 and len(held) == 324
    assert {e.line.group for e in train} == set(range(60)) - set(model.HOLD)
    assert Counter(e.line.group for e in held) == dict.fromkeys(
        (0, 7, 14, 21, 28, 35), 54
    )
    assert all(n == 36 for n in Counter(e.line.role for e in held).values())
    assert [len(b) for b in model.blocks(train, range(len(train)))] == [72] * 40 + [36]


def test_sealed_protocol_and_front():
    assert fit.source()["protocol"] == fit.PLAN
    raw = np.random.default_rng(7).integers(-32768, 32768, 1280 * 5 + 1, dtype="<i2")
    example = fit.pairs.base.text.grid()[0][0]
    a = model.prepare(example, raw.tobytes())
    assert a.x.shape == (24, 24) and a.x.dtype == np.float32
    b = model.prepare(example, raw[:-1].tobytes())
    assert np.array_equal(a.x[:20], b.x)
    for pcm in (b"", b"abc", "not-raw"):
        with pytest.raises(Invalid):
            model.prepare(example, pcm)


def _example(length, offset=0):
    x = (np.arange(length * 24).reshape(length, 24) % 13 + offset).astype("f4")
    return model.Entry("off", (1, 5, 8), x)


def test_estimate_population_and_training_only():
    rows = [_example(4), _example(8, 2)]
    x = np.concatenate([r.x for r in rows]).astype("f8")
    mean, scale = model.estimate(rows)
    assert np.array_equal(mean, np.mean(x, axis=0).astype("f4"))
    assert np.array_equal(scale, np.std(x, axis=0).astype("f4"))
    assert (model.standard(x + 1000, (mean, scale)) == 6).all()
    assert (model.standard(x - 1000, (mean, scale)) == -6).all()
    assert (model.estimate([_example(1)])[1] == np.float32(1e-6)).all()


def test_threshold():
    assert model.winner((0.95, 0, 0)) == "on"
    assert model.winner((0.04, 0.95, 0)) == "off"
    assert model.winner((0.03, np.nextafter(0.95, 0), 0)) == "reject"
    assert model.winner((0.5, 0.5, 0)) == "reject"


def test_opt_in(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(Invalid, match="offline"):
        fit.runtime()


def test_closed_reports_and_pins(tmp_path):
    raw = b"data"
    history = [[3.0, 4.0]] * 24
    report = fit.report("2" * 40, {}, raw, history, {})
    root = tmp_path.resolve()
    root.chmod(0o700)
    fit.store.store_new(
        root, root / fit.REPLICAS[0], {fit.REPORT: report, fit.BLOB: raw}
    )
    assert fit.files(root, 1, sha(report)) == (report, raw)
    for idx, pin in (
        (1, None),
        (1, "x" * 64),
        (1, "9" * 64),
        (True, sha(report)),
        (0, sha(report)),
        (2, sha(report)),
    ):
        with pytest.raises(Invalid):
            fit.files(root, idx, pin)
    (root / fit.REPLICAS[0] / fit.BLOB).write_bytes(b"x")
    with pytest.raises(Invalid):
        fit.files(root, 1, sha(report))
    for loss in (history[:-1], [[float("nan"), 1.0]] * 24, [[True, False]] * 24):
        with pytest.raises(Invalid):
            fit.report("2" * 40, {}, raw, loss, {})


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            yield torch
    finally:
        torch.set_num_threads(previous)


def test_causality_and_reload(torch_cpu):
    torch = torch_cpu
    a, b = _example(48), _example(24, 4)
    params = model.estimate([a, b])
    net = model.network(torch)
    assert net[1].bias[0].item() == -2
    assert not net[0].bidirectional and net[0].num_layers == 2
    raw = model.dump(params, net)
    scales, loaded = model.restore(torch, raw)
    original = model.classify(torch, net, params, a.x)
    chunked = model.classify(torch, loaded, scales, a.x, stride=4)
    np.testing.assert_allclose(original, chunked, atol=1e-6)
    for x in (
        raw + b"x",
        raw[:-1],
        np.float32(np.nan).tobytes() + raw[4:],
        bytes(len(raw)),
    ):
        with pytest.raises(Invalid):
            model.restore(torch, x)
    with torch.no_grad():
        first, _ = model.forward(net, torch.from_numpy(a.x[None]))
        second, _ = model.forward(net, torch.from_numpy(np.vstack((a.x, b.x))[None]))
        assert torch.allclose(first, second[:, : len(a.x)], atol=1e-6)
    # Right padding and differing target lengths must not affect loss.
    z = model.Entry("on", (1, 4), b.x)
    mixed = model.loss(torch, net, [a, z])
    singles = (model.loss(torch, net, [a]) + model.loss(torch, net, [z])) / 2
    assert torch.allclose(mixed, singles, atol=1e-5)


def test_held_data_cannot_change_the_fit(monkeypatch, torch_cpu):
    monkeypatch.setattr(model, "EPOCHS", 2)
    rows = [_example(12), _example(16, 1)]
    raw, history = model.learn(torch_cpu, rows, [_example(24)])
    changed, other = model.learn(torch_cpu, rows, [_example(10, 50)])
    assert raw == changed and history != other
    assert [t[0] for t in history] == [t[0] for t in other]
    params, net = model.restore(torch_cpu, raw)
    assert sum(model.internal(torch_cpu, net, params, rows)["off"].values()) == 2
