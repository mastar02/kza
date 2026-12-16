"""Optional synthetic rate replay in isolation, without the private review RPC."""

import gc
import weakref

import numpy as np
import pytest
import test_wake_replay as wake

from nexa_ml import wake_replay as wr

ort = wake.ort


def reference(pcm, rate):
    """Compute each destination directly from its absolute rational sample time."""
    blocks = 40 + (len(pcm) + 1279) // 1280
    out = np.zeros(blocks * rate // 10 * 1280, dtype=np.float32)
    # Include the fractional decay from the last sample into the source tail.
    source = np.pad(pcm, (1, 2))
    index = np.arange(1, (len(pcm) + 1) * rate // 10 + 1)
    pos, rem = np.divmod(10 * index, rate)
    a, b = source[pos], source[pos + 1]
    values = a + (b - a) * rem.astype(np.float32) / np.float32(rate)
    # Last step of each ten-sample group is an exact copy even for -0.
    values[rate - 1 :: rate] = a[rate - 1 :: rate]
    start = 3 * rate * 1280
    out[start : start + values.size] = values
    return out


@pytest.mark.parametrize("rate", [11, 12])
@pytest.mark.parametrize("n", [1, 9, 10, 11, 1279, 1280, 1281, 6400, 12799, 12800, 12801, 191999, 192000])
def test_raw_samples_and_complete_source_padded_frames_match_bitwise(rate, n):
    # Noncontiguous and read-only. Samples above unity distinguish early clipping.
    pcm = np.random.default_rng(n).uniform(-1.2, 1.2, size=2 * n).astype(np.float32)[::2]
    pcm[9::30] = -0.0
    pcm[-1] = -0.875
    pcm.flags.writeable = False
    expected = reference(pcm, rate)
    with wr._rate_frames(pcm, rate, lambda: False) as frames:
        assert frames.dtype == np.float32 and frames.flags.c_contiguous
        assert frames.shape == (((n + 1279) // 1280 + 40) * rate // 10, 1280)
        np.testing.assert_array_equal(frames.ravel().view(np.uint32), expected.view(np.uint32))
    assert not frames.any()


@pytest.mark.parametrize("rate", [10, 11.0, 13, True])
def test_only_two_optional_views(rate):
    with pytest.raises(ValueError), wr._rate_frames(np.ones(1, np.float32), rate, lambda: False):
        pytest.fail("unexpected rate")


def test_rate_frames_wiped_on_interrupted_consumer():
    with pytest.raises(RuntimeError), wr._rate_frames(np.ones(12800, np.float32), 11, lambda: False) as x:
        assert x.any()
        raise RuntimeError
    assert not x.any()


@pytest.mark.parametrize("n", [1, 1281, 12800, 192000])
def test_opt_in_preserves_base_and_feeds_exact_quantized_windows(ort, n):
    model = wr.WakeReplay(ort.root)
    pcm = np.resize(np.array([-1.5, -0.00001, 0.0, 0.23, 1.75], np.float32), n)
    count = (n + 1279) // 1280 + 40
    usual = model.evaluate(pcm)
    assert usual == wr.Peaks(0.75, 0.75, 2, count - 30)
    assert ort.indices["nexa.onnx"] == ort.indices["probe-12.onnx"] == list(range(31, count + 1))
    for indices in ort.indices.values():
        indices.clear()

    mel = []
    run = ort.run

    def record(name, values):
        if name == "melspectrogram.onnx":
            mel.append(values["input"][0].copy())
        return run(name, values)

    ort.run = record
    base, rates = model.evaluate_with_rates(pcm)
    assert base == usual
    # 32 and 34 tie. 32 is excluded at 11/10 and both are excluded at 12/10.
    assert rates == wr.RatePeaks(0.75, 1, 0.25, 1)
    assert len(ort.loaded) == 4
    assert ort.indices["probe-12.onnx"] == list(range(31, count + 1))
    assert ort.indices["nexa.onnx"] == [
        end for rate in (10, 11, 12) for end in range(3 * rate + 1, count * rate // 10 + 1)
    ]
    assert len(mel) == sum(count * rate // 10 for rate in (10, 11, 12))
    i = count
    for rate in (11, 12):
        signal = reference(pcm, rate)
        quantized = np.pad(np.trunc(np.clip(signal, -1, 1) * np.float32(32767)), (480, 0))
        for start in range(0, len(signal), 1280):
            window = quantized[start : start + 1760]
            np.testing.assert_array_equal(mel[i].view(np.uint32), window.view(np.uint32))
            i += 1
    assert all(not b.any() for b in ort.buffers)
    ort.zero = True
    assert model.evaluate_with_rates(np.zeros(1, np.float32)) == (
        wr.Peaks(0.0, 0.0, 1, 1),
        wr.RatePeaks(0.0, 1, 0.0, 1),
    )
    assert not any(frame.any() for frame in mel[i:])


@pytest.mark.parametrize("failure", ["stop", "error"])
@pytest.mark.parametrize(
    ("name", "nth"),
    [
        ("melspectrogram.onnx", 42),
        ("embedding_model.onnx", 41 + 45 + 1),
        ("nexa.onnx", 11 + 1),
        ("nexa.onnx", 11 + 12 + 13),
    ],
)
def test_one_budget_and_no_partial_rates_or_retained_pcm(ort, name, nth, failure):
    model = wr.WakeReplay(ort.root)
    pcm = np.ones(1280, np.float32)
    interrupted = False

    def interrupt(current):
        nonlocal interrupted
        if current == name and ort.names.count(name) == nth:
            interrupted = True
            if failure == "error":
                raise RuntimeError

    ort.before_run = interrupt
    assert model.evaluate_with_rates(pcm, stop=lambda: interrupted) == (wr.Peaks(0.75, 0.75, 2, 11), None)
    assert interrupted and ort.names[-1] == name and ort.names.count(name) == nth
    assert model.warm and all(not b.any() for b in ort.buffers)
    refs = [weakref.ref(b) for b in [pcm, *ort.buffers]]
    del pcm
    ort.buffers.clear()
    gc.collect()
    assert all(ref() is None for ref in refs)
    ort.before_run = None
    assert model.evaluate_with_rates(np.zeros(1, np.float32))[1] is not None
    assert len(ort.loaded) == 4


def test_bad_or_cancelled_base_does_not_start_optional_work(ort):
    model = wr.WakeReplay(ort.root)
    for pcm in (
        np.array([np.nan], np.float32),
        np.zeros(0, np.float32),
        np.zeros(192001, np.float32),
        np.zeros((1, 1280), np.float32),
        np.zeros(1, np.int16),
    ):
        assert model.evaluate_with_rates(pcm) == (None, None)
    pcm = np.ones(1, np.float32)
    assert model.evaluate_with_rates(pcm, stop=lambda: True) == (None, None)
    assert not ort.loaded
    ort.bad = "probe-12.onnx"
    assert model.evaluate_with_rates(pcm) == (None, None)
    assert ort.names.count("melspectrogram.onnx") == 41
    assert all(not b.any() for b in ort.buffers)


def test_cancel_inside_interpolation_wipes_both_work_arrays(monkeypatch):
    pcm = np.ones(192000, np.float32)
    arrays = []
    zeros = np.zeros

    def record(*args, **kwargs):
        array = zeros(*args, **kwargs)
        arrays.append(array)
        return array

    def stop():
        return len(arrays) == 2 and arrays[1].any()

    with monkeypatch.context() as patch:
        patch.setattr(np, "zeros", record)
        with pytest.raises(wr._Stopped), wr._rate_frames(pcm, 12, stop):
            pytest.fail("interrupted before the last chunk")
    assert len(arrays) == 2 and all(not a.any() for a in arrays)
    assert pcm.all()


def test_overflow_in_optional_preclip_math_preserves_base(ort):
    largest = np.finfo(np.float32).max
    pcm = np.array([largest, -largest], np.float32)
    model = wr.WakeReplay(ort.root)
    assert model.evaluate_with_rates(pcm) == (wr.Peaks(0.75, 0.75, 2, 11), None)
    assert ort.names.count("melspectrogram.onnx") == 41
    assert model.warm and all(not b.any() for b in ort.buffers)
