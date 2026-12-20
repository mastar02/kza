"""LP6-Q. Compare the counterfactual to the corpus writer, entirely in memory."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import corpus
import journey_crops
import late_prefix_residual as lp
import numpy as np
import pytest
from corpus import FRAME, HZ
from experiment import Invalid

_SEED = 10100
_TIE = 10086
_ROOT = Path("/synthetic")


def _guard(frames=80):
    # An impulse in the last sample keeps the RMS nonzero and the lost frame
    # completely free of speech. Full-track length sets the noise gain.
    pytest.importorskip("scipy.signal")
    speech = np.zeros(frames * FRAME, dtype=np.float32)
    speech[-1] = 0.1
    mix, case = corpus.mix(speech, None, _SEED, "near", 0)
    case.update(
        seed=_SEED,
        profile="near",
        id="guard-0-001-0",
        split="guard",
        room="escritorio",
    )
    assert case["onset"] == 30 * FRAME and case["clipped"] == 0
    return mix, case


def _wave(mix):
    sf = pytest.importorskip("soundfile")
    assert mix.dtype == np.float32
    buf = BytesIO()
    sf.write(buf, mix, HZ, format="WAV", subtype="PCM_16")
    raw = buf.getvalue()
    # The solo track loader below also validates the entire 44-byte header.
    assert len(raw) == 44 + 2 * len(mix)
    return raw, np.frombuffer(raw, dtype="<i2", offset=44)


def test_noise_before_onset_matches_the_corpus_writer():
    mix, case = _guard()
    _, q = _wave(mix)
    stop = case["onset"]
    assert case["samples"] == 176 * FRAME
    assert float(mix[_TIE]) * 2**31 == -1966080.5
    assert q[_TIE] == -30
    np.testing.assert_array_equal(lp._floor(case)[:stop], q[:stop])


def test_signed_boundaries_match_pcm16_even_one_float32_step_before(monkeypatch):
    signal = pytest.importorskip("scipy.signal")
    edges = np.array([-30, -1, 0, 1, 30], dtype=np.float32) / 32768
    offsets = np.array([-1, -0.5, 0, 0.5, 1], dtype=np.float32) * 2.0**-31
    probes = np.concatenate(
        [
            (edges[:, None] + offsets).ravel(),
            np.nextafter(edges, np.float32(-np.inf)),
            np.nextafter(edges, np.float32(np.inf)),
        ]
    )

    def filtered(_b, _a, samples):
        # Symmetric padding outside the prefix gives unit gain under the
        # near recipe. Exercise both real mixers with identical boundary data.
        noise = np.zeros_like(samples)
        noise[: len(probes)] = probes
        pad = np.sqrt((len(noise) * 0.00055**2 - np.sum(noise**2)) / 2)
        noise[-2:] = (pad, -pad)
        return noise

    monkeypatch.setattr(signal, "lfilter", filtered)
    mix, case = _guard()
    np.testing.assert_array_equal(mix[: len(probes)], probes)
    _, q = _wave(mix)
    np.testing.assert_array_equal(lp._floor(case)[: len(probes)], q[: len(probes)])


@pytest.mark.parametrize("level", [-0.97, -0.50, 0.50, 0.97, 1.0, -1.0])
def test_dc_is_limited_by_pcm_range_not_half_scale(monkeypatch, level):
    signal = pytest.importorskip("scipy.signal")
    # The dispersion fixes the gain, but says nothing about a DC component.
    # Force the original gain and check both extremes with the WAV writer.
    _, case = _guard()
    noise = np.tile([level - 0.00055, level + 0.00055], case["samples"] // 2)
    monkeypatch.setattr(signal, "lfilter", lambda *_: noise)
    if abs(level) == 1:
        with pytest.raises(Invalid, match="lp6_noise"):
            lp._floor(case)
    else:
        _, expected = _wave(noise.astype(np.float32))
        np.testing.assert_array_equal(lp._floor(case), expected)


def _measure(monkeypatch, raw, case, q):
    begin = case["onset"] + FRAME
    end = begin + FRAME
    pub = dict(
        room=case["room"],
        samples=FRAME,
        rate=HZ,
        pcm_sha256=sha256(q[begin:end].astype("<f4") / 32768).hexdigest(),
    )
    window = dict(
        begin=begin, end=end, leading_lost=FRAME, trailing_lost=case["end"] - end
    )

    def read(_files, path, expected):
        assert path == _ROOT / "guard" / "guard-0-001-0.wav"
        assert sha256(raw).hexdigest() == expected
        return raw

    monkeypatch.setattr(journey_crops._Files, "read", read)
    sealed = dict(case, sha256=sha256(raw).hexdigest())
    return lp._measure(_ROOT, sealed, window, pub)


def _edit(raw, index, delta):
    altered = bytearray(raw)
    np.frombuffer(altered, dtype="<i2", offset=44)[index] += delta
    return bytes(altered)


@pytest.mark.parametrize(("frames", "delta"), [(80, 0), (26, 1)])
def test_onset_sample_belongs_to_the_lost_frame(monkeypatch, frames, delta):
    mix, case = _guard(frames)
    raw, q = _wave(mix)
    if delta:
        raw = _edit(raw, case["onset"], delta)
    status, (first, metrics) = _measure(monkeypatch, raw, case, q)
    assert status == "measured" and first == "none"
    assert metrics["samples"] == FRAME
    assert metrics["observed_samples"] == metrics["observed_energy_s16_sq"] == delta
    assert metrics["lower_samples"] == 0


@pytest.mark.parametrize(
    ("frames", "index", "delta"),
    [(80, _TIE, -1), (26, 0, 1), (26, 30 * FRAME - 1, -1)],
)
def test_one_wrong_pcm_unit_cannot_pass_a_resealed_prefix(
    monkeypatch, frames, index, delta
):
    # At the half-unit tie the edit exactly reproduces the old floor error.
    # The shorter track has no such discrepancy to mask either endpoint edit.
    mix, case = _guard(frames)
    raw, q = _wave(mix)
    altered = _edit(raw, index, delta)
    # Re-seal only the WAV. The publication, timing and reference stay fixed.
    with pytest.raises(Invalid, match="^lp6_prefix$"):
        _measure(monkeypatch, altered, case, q)
