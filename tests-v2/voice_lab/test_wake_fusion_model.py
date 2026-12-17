"""WN14-M. Independent clocks, padding, masking and decision contracts."""

import math
import numpy as np
import pytest

from experiment import Invalid
import wake_fusion_model as m
import test_wake_events_model as event_tests

th = event_tests.th


def _x(t):
    rng = np.random.default_rng(t)
    x = rng.normal(size=(t, 1280)).astype("<f2").astype(np.float32)
    p = np.zeros((t - 1, 41), dtype=np.float32)
    p[np.arange(t - 1), rng.integers(0, 41, size=t - 1)] = 1
    return x, p


def _scale():
    return np.zeros(1280, np.float32), np.ones(1280, np.float32)


def test_frozen_clocks_targets_and_layout():
    assert (m.SIZE, m.SEED, m.BATCH, m.EPOCHS) == (528776, 2026121714, 32, 18)
    assert m.LABELS == ("on", "off", "reject")
    assert m.RULES == ("direction", "events", "both")
    assert m.labels.TOKENS[4:6] == ("on", "off")
    assert m.labels.TOKENS[8] == "tail"
    for seq, k in [
        ((1, 4, 8), 0),
        ((1, 5, 8), 1),
        ((1, 5, 8, 6), 2),
        ((2, 5, 8), 2),
        ((1, 4, 7, 8), 2),
    ]:
        (row,) = m._rows([(_x(19), seq)], 1)
        assert row.direction == k and row.target == seq


@pytest.mark.parametrize(
    "target",
    [
        (1, 4, 8, True),
        (1, 5, 8, 0),
        (1, 4, 8, 13),
        (1,),
        (1, 5, 5, 8),
        [1, 5, 8],
        None,
        (),
        np.array([1, 5, 8]),
        (True, 4, 8),
        (1, 4.0, 8),
        (1, 5, 8, 4, 1),
    ],
)
def test_no_implicit_labels_or_silent_ctc_shortening(target):
    with pytest.raises(Invalid):
        m._rows([(_x(13), target)], 1)


@pytest.mark.parametrize("t", [1, 2, 5, 9, 12, 14, 32, 328, 513])
def test_accepts_only_the_exact_pair_of_clocks(t):
    x, p = _x(t)
    if t > 1:
        assert m._paired((x, p))[0] is x
    else:
        with pytest.raises(Invalid):
            m._paired((x, p))
    for other in [
        (x, p[:-1]),
        (x, p.astype(np.float64)),
        (x, _x(t + 1)[1]),
        (p, x),
        (x,),
        [x, p],
        (x[:, :1279], p),
    ]:
        with pytest.raises(Invalid):
            m._paired(other)


@pytest.mark.parametrize(
    "kind", ["x", "p", "negative", "nan", "under", "over", "zero", "strided"]
)
def test_invalid_either_stream_fails_closed(kind):
    x, p = _x(24)
    if kind == "x":
        x[-1, -1] = math.inf
    if kind == "p":
        p[-1, -1] = math.inf
    if kind == "nan":
        p[-1, 1] = math.nan
    if kind == "negative":
        p[0, 0] = -0.001
    if kind == "under":
        p[1] *= 0.999
    if kind == "over":
        p[0, 0] += 0.001
    if kind == "zero":
        p[-1] = 0
    if kind == "strided":
        p = p[:, ::-1]
    with pytest.raises(Invalid):
        m._rows([((x, p), (1, 4, 8))], 1)


@pytest.mark.parametrize(
    "on,off",
    [(1, 1), (-0.01, 0), (0, math.nan), (math.inf, 0), (1.1, 0), (0.5, 0.50001)],
)
def test_rejects_invalid_masses(on, off):
    with pytest.raises(Invalid):
        m._residual(on, off)


def test_clock_alignment_is_not_a_prefix_fill_or_padding(th):
    th.manual_seed(m.SEED)
    expected = m.turbo.network(th)
    th.manual_seed(m.SEED)
    net = m.network(th).eval()
    assert all(
        th.equal(v, net.encoder.state_dict()[k])
        for k, v in expected.state_dict().items()
    )
    assert net.events.bias[0].item() == -2.0
    rows = m._rows([(_x(t), (1, 5, 8)) for t in (14, 31)], 2)
    a, b, lengths = m._batch(th, rows, _scale())
    a[0, 14:] = math.nan
    b[0, 13:] = math.inf
    with th.inference_mode():
        y, missing = net.combined(a, b, lengths)
        assert th.equal(y[:, :, 0], net.encoder.stem(a)[:, 0])
        assert missing.tolist()[0] == [False] * 14 + [True] * 17
        assert not y[0, :, 14:].count_nonzero()
        assert th.isfinite(y).all()
        primary, events = net(a, b, lengths)
        for i, row in enumerate(rows):
            separate, paths = net(*m._batch(th, [row], _scale()))
            th.testing.assert_close(primary[i], separate[0], atol=2e-6, rtol=2e-6)
            th.testing.assert_close(
                events[i, : paths.size(1)], paths[0], atol=2e-6, rtol=2e-6
            )
        # Final emission ends on the last real Turbo step.
        b[1, -1] = b[1, -1].roll(1)
        z, _ = net.combined(a, b, lengths)
        assert th.equal(z[1, :, :-1], y[1, :, :-1])
        assert not th.equal(z[1, :, -1], y[1, :, -1])
        assert th.equal(z[0], y[0])
        with pytest.raises(Invalid):
            net(a, b[:, :-1], lengths)


def test_repeated_letter_and_blank_restart_have_distinct_evidence(th):
    p = th.zeros((1, 6, 41))
    for t, k in enumerate([2, 2, 0, 2, 1, 0]):
        p[0, t, k] = 1
    features, _ = m._features(th, p, th.tensor([7]))
    assert features[0, :, -1].tolist() == [1, 0, 0, 1, 1, 0]
    assert th.allclose(features[0, :, 0], (p[0, :, 0] + 1e-6).sqrt() - 0.001)


def test_repeated_event_needs_one_more_step_even_at_the_boundary():
    target = (1, 5, 5, 8)
    with pytest.raises(Invalid, match="wn14m_alignment"):
        m._rows([(_x(16), target)], 1)
    assert m._rows([(_x(17), target)], 1)[0].direction == 2


def test_cut_uses_the_original_double_precision_softmax(th):
    # Exactly one representable input logit below the ideal 99:1 ratio.
    high = np.float32(math.log(99.0))
    if float(high) > math.log(99.0):
        high = np.nextafter(high, np.float32(-np.inf))

    class Boundary:
        training = False

        def __call__(self, *_):
            direction = th.tensor([[float(high), 0.0, -99.0]], dtype=th.float32)
            events = th.full((1, 4, 13), -90.0)
            for t, i in enumerate((1, 4, 8, 0)):
                events[0, t, i] = 40.0
            return direction, events

    result = m.classify(th, Boundary(), _scale(), _x(16))
    exact = math.exp(float(high)) / (math.exp(float(high)) + 1.0)
    assert 0.9899999 < exact < 0.99 <= float(np.float32(exact))
    assert abs(result["both"][0] - exact) < 1e-15
    assert result["direction"][0] < 0.99


def test_single_f64_vote_cannot_rescue_an_opposite_event_path(th):
    class Controlled:
        training = False

        def __init__(self, event):
            self.event = event

        def __call__(self, *_):
            direction = th.tensor([[8.0, -1.0, 0.0]], dtype=th.float32)
            events = th.full((1, 4, 13), -90.0)
            for t, i in enumerate((1, self.event, 8, 0)):
                events[0, t, i] = 40.0
            return direction, events

    same = m.classify(th, Controlled(4), _scale(), _x(16))
    opposite = m.classify(th, Controlled(5), _scale(), _x(16))
    p = math.exp(8) / (math.exp(8) + math.exp(-1) + 1)
    assert abs(same["direction"][0] - p) < 1e-15
    assert same["both"][0] >= 0.99
    assert opposite["direction"][0] >= 0.99 and opposite["events"][1] >= 0.99
    assert opposite["both"][2] > 0.99
    for result in (same, opposite):
        assert tuple(result) == m.RULES
        for k in range(2):
            assert result["both"][k] == min(result["events"][k], result["direction"][k])


def test_read_only_inference_and_checkpoint_validation(th):
    net = m.network(th)
    raw = m.dump(_scale(), net)
    assert len(raw) == m.SIZE
    pair = _x(97)
    for matrix in pair:
        matrix.setflags(write=False)
    before = tuple(a.tobytes() for a in pair)
    with pytest.raises(Invalid):
        m.classify(th, net, _scale(), pair)
    restored = m.restore(th, raw)
    assert m.classify(th, *restored, pair) == m.classify(th, net.eval(), _scale(), pair)
    assert before == tuple(a.tobytes() for a in pair)
    nan = np.float32(np.nan).tobytes()
    for bad in [raw[1:], raw + b"x", bytearray(raw), nan + raw[4:], raw[:-4] + nan]:
        with pytest.raises(Invalid):
            m.restore(th, bad)


def test_full_schedule_deterministic_and_no_diagnostic_leakage(th):
    rows = [(_x(17), (1, 4, 8)), (_x(18), (1, 5, 8)), (_x(19), (1, 7, 5, 8))]
    observed = []
    first, history = m.learn(
        th, rows, [(_x(24), (1, 4, 8))], progress=lambda *a: observed.append(a)
    )
    second, other = m.learn(th, rows, [(_x(26), (2, 5, 8))])
    assert first == second and len(history) == 18
    assert observed == [(i + 1, *losses) for i, losses in enumerate(history)]
    assert [x for x, _ in history] == [x for x, _ in other]
    assert history[-1][1] != other[-1][1]
    assert np.isfinite(history).all()
    trained, params = m.restore(th, first)
    th.manual_seed(m.SEED)
    fresh = m.network(th)
    for name in [
        "encoder.stem.0.weight",
        "characters.0.weight",
        "events.weight",
        "encoder.head.1.weight",
    ]:
        assert not th.equal(trained.state_dict()[name], fresh.state_dict()[name])
    for a, b in zip(params, m.turbo._estimate(m._rows(rows, len(rows))), strict=True):
        assert np.array_equal(a, b)
