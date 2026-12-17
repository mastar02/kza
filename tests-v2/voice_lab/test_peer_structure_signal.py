"""Unit controls for HF22. Only invented signals in memory."""

from statistics import median

import numpy as np
import pytest

from experiment import Invalid
import peer_structure_signal as s


def _steps():
    x = np.arange(32000)
    # Two blocks of shape, each stable for 200 ms. No synthetic corpus.
    half_period = np.where((x // 3200) % 2, 2, 16)
    return np.where((x // half_period) % 2, 237, -237).astype("<i2")


def _oracle(samples):
    """Integer sums and ordinary, unscaled medians independent of NumPy."""
    values = []
    for at in range(0, 31680, 320):
        block = samples[at : at + 320].tolist()
        if max(map(abs, block)) >= 32441:
            return "clipped"
        power = 320 * sum(x * x for x in block) - sum(block) ** 2
        if power < 4 * 320**2:
            values.append(None)
            continue
        values.append(
            tuple(
                sum((a - b) ** 2 for a, b in zip(block, block[lag:], strict=False))
                * 3200000
                // (2 * power)
                for lag in (1, 4)
            )
        )
    distances = [[], []]
    for a, near, far in zip(values, values[1:], values[10:], strict=False):
        if None in (a, near, far):
            continue
        for dst, b in zip(distances, (near, far), strict=True):
            dst.append(max(abs(a[0] - b[0]), abs(a[1] - b[1])))
    if len(distances[0]) < 12:
        return "weak"
    return (
        "positive"
        if median(distances[1]) - median(distances[0]) >= 1000
        else "negative"
    )


def test_oracle_covers_shape_stationarity_overflow_and_missing_support():
    rng = np.random.default_rng(9)
    step = _steps()
    signals = [
        step,
        -step,
        step * 3 + 144,
        rng.integers(-32440, 32441, size=32000, dtype="<i2"),
        np.tile(np.array([-32440, 32440], "<i2"), 16000),
        np.zeros(32000, "<i2"),
    ]
    for width in (4, 17, 40):
        x = step.copy().reshape(-1, 320)
        x[::width] = 0
        signals.append(x.ravel())
    assert s.score(step) == s.score(-step) == s.score(step * 3 + 144) == "positive"
    for pcm in signals:
        assert s.score(pcm) == _oracle(pcm)


@pytest.mark.parametrize("magnitude", [0, 1, 2, 32440])
def test_exact_ac_floor_and_inclusive_support(magnitude):
    pcm = np.tile(np.array([-magnitude, magnitude], "<i2"), 16000)
    assert s.score(pcm) == ("weak" if magnitude < 2 else "negative")
    pcm.fill(magnitude)
    assert s.score(pcm) == "weak"  # DC is outside the support.


@pytest.mark.parametrize("peak", [32441, -32441, -32768, 32767])
def test_clipping_and_last_complete_block(peak):
    x = _steps()
    x[31680:] = peak
    assert s.score(x) == "positive"
    x[31679] = peak
    assert s.score(x) == "clipped"


def test_no_compaction_or_rounding_at_threshold():
    d = np.zeros((99, 2), np.int64)
    d[11:, 1] = 1000
    usable = np.arange(99) < 22
    assert s._judge(d, usable) == "positive"
    d[11:, 1] -= 1
    assert s._judge(d, usable) == "negative"
    usable[21] = False
    assert s._judge(d, usable) == "weak"
    # 50 valid blocks but no shared origins for the two distances.
    assert s._judge(d, np.arange(99) % 2 == 0) == "weak"


@pytest.mark.parametrize("mode", ["f32", "unsigned", "big", "short", "rank", "stride"])
def test_only_complete_native_s16(mode):
    pcm = _steps()
    wrong = {
        "f32": pcm.astype("<f4"),
        "unsigned": pcm.view("<u2"),
        "big": pcm.astype(">i2"),
        "short": pcm[:-1],
        "rank": pcm.reshape(100, 320),
        "stride": np.repeat(pcm, 2)[::2],
    }[mode]
    with pytest.raises(Invalid, match="hf22_pcm"):
        s.score(wrong)


def test_permutation_preserves_exact_distribution_and_changes_sample_order():
    x = np.arange(-16000, 16000, dtype="<i2")
    result = s.control(x, 20, "permuted")
    assert not np.array_equal(result, x)
    assert np.array_equal(np.sort(result.reshape(100, 320)).ravel(), x)
    assert np.array_equal(result, s.control(x, 21, "permuted"))
    assert not np.array_equal(result, s.control(x, 22, "permuted"))
    assert not np.array_equal(result[:320], result[320:640] - 320)


def _rms(x):
    return np.sqrt(np.square(x, dtype=np.float64).mean(axis=-1))


def test_filtered_preserves_rms_including_zero_blocks_and_has_memory():
    x = _steps()
    blocks = x.reshape(100, 320)
    blocks[:20] = 0
    blocks[28:42] *= 3
    y = s.control(x, 0, "filtered")
    assert not y[:6400].any()
    assert np.max(np.abs(_rms(blocks) - _rms(y.reshape(100, 320)))) <= 0.5
    assert np.corrcoef(y[6400:-1], y[6401:])[0, 1] > 0.7


@pytest.mark.parametrize("j, hz", [(0, 250), (3, 500), (46, 1000)])
def test_modulation_level_carrier_and_three_knocks(j, hz):
    y = s.control(_steps(), j, "modulated")
    assert abs(_rms(y) - (0.012 if j % 2 else 0.004) * 32768) <= 0.5
    # One second is an exact period of both tone and modulation. Only
    # three decaying noise bursts break that equality in the two halves.
    changed = y[:16000] != y[16000:]
    for start in (3840, 15360, 25600 - 16000):
        assert changed[start : start + 640].sum() > 500
        changed[start : start + 640] = False
    assert not changed.any()
    assert np.argmax(abs(np.fft.rfft(y[:3200]))) == hz // 5


@pytest.mark.parametrize("family", s.FAMILIES)
def test_no_mutation_or_shared_state(family):
    x = _steps()
    x.setflags(write=False)
    a = s.control(x, 10, family)
    s.control(x, 41, family)
    b = s.control(x, 10, family)
    assert not a.flags.writeable and a.dtype == "<i2" and not np.shares_memory(a, x)
    assert np.array_equal(a, b) and np.array_equal(x, _steps())
    for bad in (-1, True, 48):
        with pytest.raises(Invalid, match="hf22_control"):
            s.control(x, bad, family)
