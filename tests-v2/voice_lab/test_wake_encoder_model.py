"""WN8-M. Generated matrices only. No frozen model, benchmark or audio."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import wake_encoder_model as m


def _cases(n, seed=19):
    rng = np.random.default_rng(seed)
    return [
        (rng.normal(size=(1 + i % 7, 1280)).astype("<f2").astype("f4"), m.LABELS[i % 3])
        for i in range(n)
    ]


def _params():
    return np.zeros(1280, np.float32), np.ones(1280, np.float32)


def test_per_step_population_training_only_and_ordered_partial_batch():
    assert (m.SEED, m.BATCH, m.EPOCHS) == (2026121708, 32, 18)
    assert m.LABELS == ("on", "off", "reject")
    data = _cases(65)
    for x, _ in data:
        x[:, 0] = 3
        x.flags.writeable = False
    rows = m._rows(data, 65)
    params = m._estimate(rows)
    population = np.concatenate([x for x, _ in data]).astype("f8")
    np.testing.assert_array_equal(params[0], population.mean(0).astype("f4"))
    np.testing.assert_allclose(
        params[1], np.maximum(population.std(0), 1e-4).astype("f4")
    )
    assert params[1][0] == np.float32(1e-4)
    order = np.random.default_rng(m.SEED).permutation(len(rows))
    batches = list(m._batches(rows, order, params))
    assert [len(y) for _, _, y in batches] == [32, 32, 1]
    j = 0
    for x, lengths, y in batches:
        assert x.shape == (len(y), max(lengths), 1280) and x.dtype == np.float32
        assert lengths.dtype == y.dtype == np.int64
        for padded, n, label in zip(x, lengths, y, strict=True):
            i = order[j]
            original = data[i][0]
            expected = np.clip((original - params[0]) / params[1], -6, 6)
            assert n == len(original) and label == i % 3
            np.testing.assert_array_equal(padded[:n], expected)
            assert not padded[n:].any()
            j += 1
    assert j == 65


@pytest.mark.parametrize(
    "value", [None, "ON", 1, False, np.str_("off"), ["on"], "no", " reject"]
)
def test_only_literal_labels_in_both_partitions(value):
    valid = _cases(1)
    bad = [(valid[0][0], value)]
    for a, b in ((valid, bad), (bad, valid)):
        with pytest.raises(Invalid, match="wn8m_label"):
            m.learn(None, a, b)


def test_invalid_inputs_and_scales_fail_before_training_or_inference():
    a = _cases(2)
    x = a[1][0]
    for bad in (None, [], (), a * 3673, [None], [(x,)], [(x, "on", 1)]):
        with pytest.raises(Invalid):
            m.learn(None, bad, a)
    with pytest.raises(Invalid, match="wn8m_rows"):
        m.learn(None, a, a * 271)
    with pytest.raises(Invalid, match="wn8m_progress"):
        m.learn(None, a, a, progress=True)
    m._window(np.zeros((1000, 1280), np.float32))
    for bad in (
        None,
        x[0],
        x[None],
        x[:0],
        x.T,
        x[:, :40],
        x[::-1],
        np.asfortranarray(x),
        np.zeros((1001, 1280), "f4"),
        x.astype("f8"),
        x.astype("f2"),
        np.full_like(x, np.inf),
        np.full_like(x, np.nan),
    ):
        with pytest.raises(Invalid, match="wn8m_window"):
            m.learn(None, a, [(bad, "off")])
        with pytest.raises(Invalid, match="wn8m_window"):
            m.classify(None, None, None, bad)
    for params in (
        None,
        (),
        [x[0], x[1]],
        (x[0], x[1, :17]),
        (x[0], np.full(1280, 1e-5, "f4")),
    ):
        with pytest.raises(Invalid, match="wn8m_params"):
            m.classify(None, None, params, x)
    with pytest.raises(Invalid, match="wn8m_eval"):
        m.classify(None, SimpleNamespace(training=True), _params(), x)


class _Array(np.ndarray):
    """Adapter for the attention equations and f32 packet on a host without Torch."""

    @property
    def device(self):
        return SimpleNamespace(type="cpu")

    def masked_fill(self, mask, value):
        return np.where(mask, value, self).view(_Array)

    def to(self, dtype):
        return self.astype(dtype)

    def clamp_min(self, a):
        return np.maximum(self, a)

    def clamp_max(self, b):
        return np.minimum(self, b)

    def square(self):
        return np.square(self)

    def unsqueeze(self, i):
        return np.expand_dims(self, i)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def _arrays():
    def softmax(x, dim):
        weights = np.exp(x - x.max(axis=dim, keepdims=True))
        return weights / weights.sum(axis=dim, keepdims=True)

    return SimpleNamespace(
        is_tensor=lambda x: isinstance(x, _Array),
        isfinite=np.isfinite,
        float32=np.float32,
        int64=np.int64,
        tanh=np.tanh,
        arange=lambda n, device, dtype=np.int64: np.arange(n, dtype=dtype).view(_Array),
        tensor=lambda xs, dtype, device: np.array(xs, dtype=dtype).view(_Array),
        stack=lambda xs, dim: np.stack(xs, axis=dim).view(_Array),
        from_numpy=lambda x: x.view(_Array),
        softmax=softmax,
        inference_mode=nullcontext,
    )


def test_attention_matches_independent_f64_order_and_tail_without_padding():
    t = _arrays()
    n = np.array([1, 2, 67, 341, 1000], dtype=np.int64).view(_Array)
    values = (
        np.random.default_rng(9).standard_normal((5, 2, 1000), dtype=np.float32) * 7
    )
    missing = np.arange(1000)[None, :] >= n[:, None]
    actual = m._attention(t, values.view(_Array), n, missing).numpy()
    assert actual.shape == (5, 2, 5, 1000) and np.isfinite(actual).all()
    for i, length in enumerate(n.tolist()):
        assert not actual[i, :, :, length:].any()
        time = np.arange(length, dtype=np.float64)
        span = length - 1
        for scale, width in enumerate(
            (0.18 * max(span, 1), min(0.14 * max(span, 1), 20))
        ):
            means = []
            for j, frac in enumerate((0.0, 0.25, 0.5, 0.75, 1.0)):
                logits = (
                    4 * np.tanh(values[i, scale, :length].astype("f8") / 4)
                    - 0.5 * ((time - frac * span) / width) ** 2
                )
                w = np.exp(logits - logits.max())
                w /= w.sum()
                measured = actual[i, scale, j, :length]
                np.testing.assert_allclose(measured, w, rtol=3e-5, atol=2e-6)
                means.append(time @ measured)
            assert np.all(np.diff(means) >= -1e-6)
    neutral = m._attention(t, np.zeros_like(values).view(_Array), n, missing).numpy()
    assert neutral[-1, 1, 0, :60].sum() > 0.99 and neutral[-1, 1, -1, -60:].sum() > 0.99
    assert neutral[-1, 0, -1, -60:].sum() < 0.5


def test_masks_are_applied_before_projection_and_attention():
    t = _arrays()
    original = np.ones((2, 20, 1280), np.float32)
    original[0, 3:] = np.nan
    lengths = np.array([3, 20], np.int64).view(_Array)
    clean, missing = m._present(t, original.view(_Array), lengths)
    assert not clean[0, 3:].any() and np.isfinite(clean).all()
    score = np.full((2, 2, 20), 30, np.float32).view(_Array)
    score[0, :, 3:] = np.nan
    weights = m._attention(t, score, lengths, missing)
    assert not weights[0, :, :, 3:].any() and np.isfinite(weights).all()
    with pytest.raises(Invalid, match="wn8m_nonfinite"):
        m._present(t, original.view(_Array), lengths + np.array([1, 0]))


def test_plain_f32le_layout_and_bad_packets(monkeypatch):
    class Net:
        def load_state_dict(self, state, *, strict):
            assert strict
            self.state = state

        def eval(self):
            self.evaluated = True

        def state_dict(self):
            return self.state

    assert m.SIZE == 517588
    raw = np.arange(129397, dtype="<f4")
    for bad in (None, bytearray(raw), raw.tobytes()[:-1], raw.tobytes() + b"x"):
        with pytest.raises(Invalid, match="wn8m_size"):
            m.restore(None, bad)
    for k, v in (
        (0, np.nan),
        (1280, 0),
        (1502, 9.9e-5),
        (2559, -1),
        (2560, np.inf),
        (-1, -np.inf),
    ):
        corrupt = raw.copy()
        corrupt[k] = v
        with pytest.raises(Invalid):
            m.restore(None, corrupt.tobytes())
    monkeypatch.setattr(m, "network", lambda torch: Net())
    net, params = m.restore(_arrays(), raw.tobytes())
    np.testing.assert_array_equal(params[0], raw[:1280])
    np.testing.assert_array_equal(params[1], raw[1280:2560])
    assert net.evaluated and len(net.state) == 22
    assert net.state["stem.0.weight"][0, 0] == 2560
    assert net.state["salience.weight"].shape == (2, 48)
    assert net.state["head.1.weight"].shape == (64, 576)
    np.testing.assert_array_equal(net.state["head.3.bias"], raw[-3:])
    assert m.dump(params, net) == raw.tobytes()
    net.state["head.3.bias"][1] = np.inf
    with pytest.raises(Invalid, match="wn8m_weights"):
        m.dump(params, net)
    net.state.pop("head.3.bias")
    with pytest.raises(Invalid, match="wn8m_layout"):
        m.dump(params, net)


def test_classify_clips_without_mutation_and_rejects_bad_outputs():
    x = np.full((2, 1280), 50, np.float32)
    x[0] *= -1
    x.flags.writeable = False
    t = _arrays()

    def feed(batch, n):
        assert batch.shape == (1, 2, 1280) and n.tolist() == [2]
        assert (batch[0, 0] == -6).all() and (batch[0, 1] == 6).all()
        return t.from_numpy(np.log(np.array([[1, 3, 6]], np.float32)))

    p = m.classify(t, feed, _params(), x)
    assert type(p) is tuple and all(type(v) is float for v in p)
    assert p == pytest.approx((0.1, 0.3, 0.6)) and (np.abs(x) == 50).all()
    for bad in (
        None,
        np.zeros((1, 2), "f4"),
        np.zeros((1, 3), "f8"),
        np.full((1, 3), np.nan, "f4"),
    ):
        with pytest.raises(Invalid, match="wn8m_logits"):
            m.classify(
                t, lambda b, n: None if bad is None else t.from_numpy(bad), _params(), x
            )
    t.softmax = lambda x, dim: np.ones(3)
    with pytest.raises(Invalid, match="wn8m_probability"):
        m.classify(t, feed, _params(), x)


def test_all_updates_and_no_optimizer_step_for_held_rows(monkeypatch):
    train, held = _cases(33), _cases(4, 99)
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

    def adam(params, **options):
        assert params is net and options == dict(
            lr=0.0008, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, foreach=False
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

    def dump(params, model):
        assert model is net and not net.training
        expected = m._estimate(m._rows(train, 33))
        for a, b in zip(params, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        return b"last"

    t.get_num_threads = lambda: 2
    t.are_deterministic_algorithms_enabled = lambda: True
    t.manual_seed = lambda seed: steps.append(seed)
    t.optim = SimpleNamespace(AdamW=adam)
    t.nn = SimpleNamespace(
        functional=SimpleNamespace(cross_entropy=ce),
        utils=SimpleNamespace(clip_grad_norm_=clip),
    )
    monkeypatch.setattr(m, "network", lambda torch: net)
    monkeypatch.setattr(m, "dump", dump)
    raw, history = m.learn(t, train, held, progress=lambda *args: events.append(args))
    assert raw == b"last" and history == [[(32 * 32 + 1) / 33, 4.0]] * 18
    assert events == [(i, *row) for i, row in enumerate(history, 1)]
    assert steps == [m.SEED] + [True, "backward", "clip", "step"] * (18 * 2)
    rng = np.random.default_rng(m.SEED)
    expected = []
    for _ in range(18):
        labels = (rng.permutation(33) % 3).tolist()
        expected.extend(
            [(True, labels[:32]), (True, labels[32:]), (False, [0, 1, 2, 0])]
        )
    assert calls == expected
    t.nn.functional.cross_entropy = lambda *a, **kw: np.array(float("nan"))
    with pytest.raises(Invalid, match="wn8m_loss"):
        m.loss(t, None, None)
    t.get_num_threads = lambda: 1
    with pytest.raises(Invalid, match="wn8m_cpu"):
        m.learn(t, train, held)
