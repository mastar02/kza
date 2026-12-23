"""KS840. The paired CPU campaign also runs the real head, loss and optimizer."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import ssl_temporal_model as model


@pytest.mark.parametrize("n,last", [(1296, 48), (2916, 36)])
def test_each_epoch_once_including_short_batch(n, last):
    seq = list(model._batches(n))
    k = (n + 47) // 48
    assert len(seq) == 12 * k
    oracle = np.random.Generator(np.random.PCG64(20261223))
    for i in range(12):
        epoch = seq[i * k : (i + 1) * k]
        assert list(map(len, epoch)) == [48] * (k - 1) + [last]
        np.testing.assert_array_equal(np.concatenate(epoch), oracle.permutation(n))


def test_oof_only_from_excluded_folds_and_final_fit(monkeypatch):
    ref = model.ssl_probe.reference
    training = [(e, None, None) for e in ref._catalog() if e.line.group not in ref.HOLD]
    _, splits, _, _ = model.ssl_probe._partition(training)
    x = np.arange(2916)
    labels = np.zeros(len(x), dtype=np.int64)
    trained, scored = [], []
    monkeypatch.setattr(model.targets, "make", lambda t, f: (labels, labels[:, None]))
    torch = SimpleNamespace(
        float32="f32",
        get_default_dtype=lambda: "f32",
        get_default_device=lambda: SimpleNamespace(type="cpu"),
        is_grad_enabled=lambda: True,
        is_inference_mode_enabled=lambda: False,
    )
    monkeypatch.setattr(model.ssl_encoder, "_runtime", lambda: (torch, None))

    def train(runtime, matrix, cls, phases, ids):
        assert matrix is x and cls is labels and runtime is torch
        i = len(trained)
        np.testing.assert_array_equal(ids, splits[i][0] if i < 9 else x)
        trained.append(ids)
        scored.append([])

        def score(v):
            assert v not in ids
            scored[i].append(v)
            return float(v)

        return SimpleNamespace(digest=lambda: f"{i:064x}", score=score)

    monkeypatch.setattr(model, "_train", train)
    final, fitted, pins = model.fit(training, x, None)
    assert len(trained) == 10 and not scored[-1]
    for i, (_, ids) in enumerate(splits):
        np.testing.assert_array_equal(scored[i], ids)
        assert fitted["folds"][i]["model_sha256"] == f"{i:064x}"
    assert fitted["model_sha256"] == final.digest() == f"{9:064x}"
    assert fitted["oof_sha256"] == model._pin(x, "<f8")
    assert pins["classes"] == model._pin(labels, "<i8")


@pytest.fixture
def torch_cpu():
    torch = pytest.importorskip("torch")
    if torch.__version__ != "2.15.0+cpu":
        pytest.skip("requires the exact KS817 CPU build")
    prev = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            yield torch
    finally:
        torch.set_num_threads(prev)
        torch.use_deterministic_algorithms(deterministic)


def test_objective_matches_rowwise_oracle(torch_cpu):
    torch = torch_cpu
    torch.manual_seed(17)
    cls = torch.arange(9)
    phases = torch.zeros((9, 63), dtype=torch.long)
    phases[:7, 3:11] = torch.arange(1, 9)
    main = torch.randn(9, 9, dtype=torch.float64)
    aux = torch.randn(9, 63, 9, dtype=torch.float64)
    losses = []
    for i, penalty in enumerate([1, 3, 3, 3, 3, 3, 3, 2, 2]):
        first = -torch.log_softmax(main[i], 0)[i]
        weight = [1 if p == 0 else 4 for p in phases[i]]
        second = sum(
            -w * torch.log_softmax(row, 0)[p]
            for w, row, p in zip(weight, aux[i], phases[i], strict=True)
        ) / sum(weight)
        losses.append(penalty * first + 0.5 * second)
    result = model._loss(torch, (main, aux), cls, phases)
    assert result.item() == pytest.approx(sum(losses).item() / 9, abs=1e-12)


def test_cpu_restarts_and_fit_is_independent_of_nontraining_features(
    monkeypatch, torch_cpu
):
    torch = torch_cpu
    monkeypatch.setattr(model.inputs, "_ROWS", 51)
    monkeypatch.setattr(model.inputs, "_FOLD", 49)
    rng = np.random.default_rng(47)
    x = rng.standard_normal((51, 63, 768), dtype=np.float32)
    classes = np.arange(51) % 9
    parts = rng.integers(0, 9, size=(51, 63))
    ids = np.arange(1, 50)
    x.setflags(write=False)
    p = model._train(torch, x, classes, parts, ids)
    before = p.digest()
    score = p.score(x[0])
    with pytest.raises(Invalid):
        p.score(x[[0]])
    p.score(x[50])
    assert p.score(x[0]) == score and p.digest() == before
    x.setflags(write=True)
    x[[0, 50]] = np.nan
    x.setflags(write=False)
    classes[[0, 50]] = 10
    parts[[0, 50]] = -1
    q = model._train(torch, x, classes, parts, ids)
    assert q.digest() == before
    assert q.score(x[49]) == p.score(x[49])
    assert not p.head.training
    assert not any(w.requires_grad for w in p.head.parameters())
    assert [p.head.temporal[i].filter.dilation for i in (2, 3)] == [(1,), (3,)]
    p.head.train()
    with pytest.raises(Invalid):
        p.score(x[1])
