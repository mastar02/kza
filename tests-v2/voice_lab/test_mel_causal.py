"""Independent spectral checks and generated PCM streams. No model assets."""

import hashlib
import math
import struct
from importlib import import_module

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
lm = import_module("mel_causal")


def audio(frames=87, seed=14):
    rng = np.random.default_rng(seed)
    values = rng.integers(-32768, 32768, size=frames * lm.FRAME, dtype=np.int16)
    return values.astype(np.float32) / 32768


def model(always_high=False):
    rng = np.random.default_rng(7)
    arrays = [rng.uniform(-0.2, 0.2, shape) for shape in lm._SHAPES]
    arrays[1][:] = np.linspace(0.04, 3, lm.WIDTH)
    if always_high:
        arrays[-2][:] = 0
        arrays[-1][:] = math.log(9)
    return lm._pack(*arrays)


def direct_mels(pcm):
    """Scalar hops using explicit zero history and a separate frequency bank."""
    mel = [2595 * math.log10(1 + f / 700) for f in (80, 7600)]
    edge = [
        700 * (10 ** ((mel[0] + k / 25 * (mel[1] - mel[0])) / 2595) - 1)
        for k in range(26)
    ]
    freq = np.arange(257) * 16000 / 512
    filters = []
    for a, b, c in zip(edge, edge[1:], edge[2:]):
        rising, falling = (freq - a) / (b - a), (c - freq) / (c - b)
        band = np.maximum(0, np.where(freq <= b, rising, falling))
        filters.append(band / band.sum())
    hann = (1 - np.cos(2 * np.pi * np.arange(400) / 400)) / 2
    retention = math.exp(-1 / 60)
    history, result = np.zeros(24), []
    for end in range(160, len(pcm) + 1, 160):
        window = np.zeros(400)
        part = pcm[max(0, end - 400) : end]
        window[-len(part) :] = part
        fft = np.fft.rfft((window - window.mean()) * hann, 512)
        energy = np.array(filters) @ (abs(fft) ** 2 / (hann**2).sum())
        result.append(np.log1p(energy / (1e-7 * (1 + history * 1e7) ** 0.8)))
        history = retention * history + (1 - retention) * energy
    return np.array(result).reshape(-1, 4, 2, 24).mean(axis=2).reshape(-1, 96)


def test_spectra_have_the_correct_support_scale_and_axis_order():
    pcm = audio(3)
    got = lm.features(pcm)
    assert got.dtype == np.float32 and got.shape == (3, 96)
    np.testing.assert_allclose(got, direct_mels(pcm), atol=1e-6, rtol=1e-7)
    pcm = np.zeros(lm.FRAME, dtype=np.float32)
    pcm[-100] = 0.25
    first = lm.features(pcm).reshape(4, 24)
    assert not first[:3].any() and first[3].min() > 0


def test_future_frames_cannot_change_earlier_features_or_scores():
    m = model()
    pcm = audio(143)
    a, b = lm.features(pcm), lm.scores(m, pcm)
    for cut in (1, 11, 12, 63, 64, 65, 140):
        prefix = pcm[: cut * lm.FRAME]
        assert np.array_equal(a[:cut], lm.features(prefix))
        assert np.array_equal(b[:cut], lm.scores(m, prefix))
    changed = pcm.copy()
    changed[65 * lm.FRAME :] = 0
    after = lm.scores(m, changed)
    assert np.array_equal(b[:65], after[:65])
    assert np.any(after[65:] != b[65:]) and not after[77:].any()


def test_stream_agrees_with_full_batch_and_direct_dense_inference():
    m = model()
    pcm = audio(259)
    original = pcm.copy()
    pcm.flags.writeable = False
    out = lm.scores(m, pcm)
    assert out.shape == (259,) and out.dtype == np.float32
    assert not out[:11].any() and np.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1
    stream = lm.Stream(m)
    for _ in range(2):
        actual = [stream.push(frame) for frame in pcm.reshape(-1, lm.FRAME)]
        assert np.array_equal(out, actual)
        stream.reset()
    mu, scale, w, b, v, c, u, bias = m.arrays
    z = np.clip((lm.features(pcm) - mu) / scale, -6, 6)
    h = np.tanh(z @ w + b)
    dense = np.array([h[i : i + 12].ravel() for i in range(len(h) - 11)])
    logits = (np.tanh(dense @ v + c) @ u + bias).ravel()
    expected = 1 / (1 + np.exp(-logits))
    np.testing.assert_allclose(out[11:], expected, atol=1e-7, rtol=0)
    assert np.array_equal(pcm, original)


def test_digital_silence_cannot_fire_even_with_overconfident_weights():
    m = model(always_high=True)
    frozen = np.repeat(
        np.array([0, 0.25, -1, 32767 / 32768] * 128, dtype=np.float32), lm.FRAME
    )
    assert not lm.scores(m, frozen).any()
    stream = lm.Stream(m)
    assert all(stream.push(frame) == 0 for frame in frozen.reshape(-1, lm.FRAME))
    silence = np.zeros_like(frozen)
    assert not lm.features(silence).any()
    assert lm.scan(m, silence) == {"first": None, "peak": 0.0, "peak_frame": 12}
    silence[11 * lm.FRAME + 600] = -1
    result = lm.scores(m, silence)
    assert not result[:11].any() and not result[23:].any()
    assert np.all(result[11:23] == lm.GATE)
    assert lm.scan(m, silence) == {"first": 12, "peak_frame": 12, "peak": lm.GATE}


def test_padding_skip_keeps_history_but_never_credits_a_skipped_peak():
    m = model(always_high=True)
    padded = np.zeros(44 * lm.FRAME, dtype=np.float32)
    padded[: lm.FRAME] = audio(1)
    assert lm.scan(m, padded, skip=30)["first"] is None
    padded[30 * lm.FRAME + 50] = 0.125
    assert lm.scan(m, padded, skip=30) == {"first": 1, "peak": lm.GATE, "peak_frame": 1}
    assert lm.scan(m, padded)["first"] == 12
    for bad in (-1, 44, True, 1.0):
        with pytest.raises(Invalid):
            lm.scan(m, padded, skip=bad)
    with pytest.raises(Invalid):
        lm.scan(m, audio(11))


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        audio(0),
        audio(1)[:-1],
        audio(1)[:, None],
        audio(2)[::2],
        audio(1).astype(np.float64),
        audio(1).astype(np.int16),
        *[
            np.full(lm.FRAME, x, dtype=np.float32)
            for x in (np.nan, np.inf, -np.inf, 1, -1.01, 0.12345)
        ],
    ],
)
def test_bad_pcm_forces_cold_restart(bad):
    m, pcm = model(always_high=True), audio(1)
    stream = lm.Stream(m)
    for _ in range(12):
        stream.push(pcm)
    assert stream.push(pcm) == lm.GATE
    with pytest.raises(Invalid):
        stream.push(bad)
    assert stream.push(pcm) == 0.0
    with pytest.raises(Invalid):
        lm.scores(m, bad)
    with pytest.raises(Invalid):
        lm.features(bad)


def test_one_frame_only_and_reset_after_gap():
    stream = lm.Stream(model(always_high=True))
    for frame in audio(11).reshape(-1, lm.FRAME):
        assert stream.push(frame) == 0.0
    with pytest.raises(Invalid):
        stream.push(audio(2))
    assert stream.push(audio(1)) == 0
    for frame in audio(10).reshape(-1, lm.FRAME):
        assert stream.push(frame) == 0
    assert stream.push(audio(1)) == lm.GATE


def test_serialization_is_deterministic_and_immutable():
    raw = lm.dumps(model())
    assert len(raw) == 57334 and raw == lm.dumps(model())
    m = lm.loads(raw, hashlib.sha256(raw).hexdigest())
    assert lm.dumps(m) == raw
    assert np.array_equal(lm.scores(m, audio()), lm.scores(model(), audio()))
    with pytest.raises(ValueError):
        m.arrays[2].flags.writeable = True
    with pytest.raises(Invalid):
        lm.loads(raw, "0" * 64)
    with pytest.raises(Invalid):
        lm.loads(bytearray(raw), hashlib.sha256(raw).hexdigest())


def test_bad_models_rejected_despite_recomputed_digest():
    raw = lm.dumps(model())
    invalid = [raw[:-1], raw + b"x", b"x" + raw[1:]]
    for i, value in (
        (0, math.inf),
        (96, 0.0),
        (191, -1.0),
        (192, 1e300),
        (400, math.nan),
    ):
        offset = len(lm._HEADER) + 8 * i
        invalid.append(raw[:offset] + struct.pack("<d", value) + raw[offset + 8 :])
    for data in invalid:
        with pytest.raises(Invalid):
            lm.loads(data, hashlib.sha256(data).hexdigest())
