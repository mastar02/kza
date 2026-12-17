"""WN12-M. Generated matrices and exhaustive short path checks, no saved audio."""

from itertools import product
import math

import numpy as np
import pytest

from experiment import Invalid
import wake_events_model as m


def _x(n):
    return np.random.default_rng(n).normal(size=(n, 1280)).astype(np.float32)


def _params():
    return np.zeros(1280, np.float32), np.ones(1280, np.float32)


def test_frozen_dimensions_and_mapping():
    assert m.SIZE == 371252
    assert (m.SEED, m.BATCH, m.EPOCHS, m.GROUP) == (2026121708, 32, 18, 4)
    assert m.TOKENS == (
        "blank",
        "name",
        "rival",
        "lead",
        "on",
        "off",
        "payment",
        "neg",
        "tail",
        "retract",
        "past",
        "state",
        "continuation",
    )
    assert m.LABELS == ("on", "off", "reject")


@pytest.mark.parametrize(
    "y",
    [
        (),
        (1,),
        (1, 4, 8, 8, 8),
        (1, 0, 4),
        (1, -1),
        (2, 13),
        (True, 4, 8),
        (1.0, 5, 8),
        [1, 4, 8],
        None,
    ],
)
def test_target_validation(y):
    with pytest.raises(Invalid, match="wn12m_target"):
        m._rows([(_x(40), y)], 1)


def test_blank_needed_between_repeated_tokens():
    assert m._rows([(_x(9), (1, 5, 8))], 1)[0].y == (1, 5, 8)
    with pytest.raises(Invalid, match="wn12m_short"):
        m._rows([(_x(12), (1, 1, 8))], 1)
    assert m._rows([(_x(13), (1, 1, 8))], 1)[0].y == (1, 1, 8)


@pytest.mark.parametrize(
    "seq,vote",
    [
        ((1, 5, 8), 5),
        ((0, 1, 1, 0, 4, 4, 8, 8, 0), 4),
        ((1, 0, 5, 0, 8, 0), 5),
        ((1, 5), 0),
        ((1, 5, 8, 0, 8), 0),
        ((1, 0, 1, 5, 8), 0),
        ((1, 4, 0, 4, 8), 0),
        ((1, 7, 5, 8), 0),
        ((2, 4, 8), 0),
        ((3, 1, 4, 8), 0),
        ((1, 4, 8, 12), 0),
        ((1, 5, 8, 9), 0),
        ((1, 4, 5, 8), 0),
        ((1, 5, 8, 0, 1, 5, 8), 0),
    ],
)
def test_complete_only(seq, vote):
    p = np.eye(13, dtype=np.float64)[list(seq)]
    for v in (4, 5):
        assert m._mass(p, v) == float(v == vote)


def test_brute_force_all_alignments():
    alphabet = (0, 1, 4, 5, 8, 11)
    p = np.zeros((6, 13), dtype=np.float64)
    p[:, alphabet] = np.random.default_rng(7).dirichlet(np.ones(6), len(p))
    exact = {4: 0.0, 5: 0.0}
    for path in product(alphabet, repeat=len(p)):
        labels = tuple(
            t for i, t in enumerate(path) if t and (not i or t != path[i - 1])
        )
        if labels in ((1, 4, 8), (1, 5, 8)):
            exact[labels[1]] += math.prod(p[i, t] for i, t in enumerate(path))
    for v in exact:
        assert m._mass(p, v) == pytest.approx(exact[v], rel=2e-14, abs=1e-17)
    assert 0 < sum(exact.values()) < 0.01


@pytest.fixture(scope="module")
def th():
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(2)
            torch.use_deterministic_algorithms(True)
            yield torch
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn)
            torch.set_num_threads(n)


def test_last_group_is_an_average_of_observed_steps(th):
    x = th.tensor([[[1.0, 2.0, 3.0, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0]]])
    missing = th.arange(9)[None, :] >= 5
    assert m._pool(th, x, missing).tolist() == [[[2.5], [8.0], [0.0]]]


def test_initialize_like_wn8_mask_padding_and_restore(th):
    th.manual_seed(m.SEED)
    base = m.base.network(th)
    th.manual_seed(m.SEED)
    net = m.network(th).eval()
    for name, value in net.state_dict().items():
        if not name.startswith("out."):
            assert th.equal(value, base.state_dict()[name])
    assert net.out.bias[0].item() == -2
    a, b = th.from_numpy(_x(17)), th.from_numpy(_x(29))
    padded = th.stack([th.cat((a, th.full((12, m.BANDS), float("nan")))), b])
    with th.inference_mode():
        expected = net(a[None], th.tensor([len(a)]))
        actual = net(padded, th.tensor([len(a), len(b)]))
        assert expected.shape == (1, 5, 13)
        th.testing.assert_close(expected[0], actual[0, :5], atol=3e-6, rtol=1e-5)
    raw = m.dump(_params(), net)
    assert len(raw) == m.SIZE
    restored, p = m.restore(th, raw)
    assert not restored.training and m.dump(p, restored) == raw
    assert m.classify(th, net, p, _x(17)) == m.classify(th, restored, p, _x(17))
    for bad in (
        raw[:-1],
        bytearray(raw),
        raw + b"0",
        raw[:-4] + np.float32(np.nan).tobytes(),
    ):
        with pytest.raises(Invalid):
            m.restore(th, bad)


def test_full_probability_against_ctc_library_and_invalid_output(th):
    g = th.Generator().manual_seed(611)
    values = th.randn(1, 9, 13, generator=g)
    logits = values[0].double().log_softmax(-1).unsqueeze(1)
    p = m.classify(th, lambda *_: values, _params(), _x(34))
    assert sum(p) == pytest.approx(1.0)
    for i, v in enumerate((4, 5)):
        native = th.nn.functional.ctc_loss(
            logits,
            th.tensor([1, v, 8]),
            th.tensor([9]),
            th.tensor([3]),
            reduction="sum",
        )
        assert p[i] == pytest.approx(math.exp(-native.item()), rel=2e-13, abs=0)
    for bad in (values[:, :8], values.double(), values * float("nan"), None):
        with pytest.raises(Invalid, match="wn12m_logits"):
            m.classify(th, lambda *_: bad, _params(), _x(34))
    with pytest.raises(Invalid, match="wn12m_eval"):
        m.classify(th, m.network(th), _params(), _x(34))


def test_replicate_short_fit_without_held_leakage(th):
    rows = [(_x(i + 14), (1, 4 + i % 2, 8)) for i in range(3)]
    progress = []
    raw, losses = m.learn(
        th, rows, [(_x(20), (1, 7, 5, 8))], progress=lambda *r: progress.append(r)
    )
    other, alt = m.learn(th, rows, [(_x(22), (1, 5, 8))])
    assert raw == other
    assert len(losses) == len(progress) == m.EPOCHS
    assert progress == [(i + 1, *pair) for i, pair in enumerate(losses)]
    assert np.isfinite(losses).all()
    assert all(a[0] == b[0] for a, b in zip(losses, alt, strict=True))
    assert losses[-1][1] != alt[-1][1]
