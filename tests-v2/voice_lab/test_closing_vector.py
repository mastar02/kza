"""WK300-V. Synthetic frame boundaries, causal arguments and WN5-E padding."""

from types import SimpleNamespace

import numpy as np
import pytest

import closing_vector as cv
from experiment import Invalid
import wake_complete_window as window
import wake_contrast

FRAME = 1280
STEP = FRAME * 2


def _ramp(n):
    return (np.arange(n, dtype=np.int32) - 32768).astype("<i2").tobytes()


class Stream:
    def __init__(self):
        self.calls = []

    def __call__(self, pcm):
        assert pcm.ndim == 1 and pcm.dtype == np.float32 and pcm.flags.c_contiguous
        assert len(pcm) % FRAME == 0
        self.calls.append(pcm.copy())
        # Cumulative column makes the prefix before the last 48 frames observable.
        history = pcm.reshape(-1, FRAME)[:, :96].copy()
        history[:, 0] = history[:, 0].cumsum()
        return history


def _never(_):
    pytest.fail("unexpected stream call")


@pytest.mark.parametrize(
    "close,bounds",
    [
        (12, (0, 3, 6, 9, 12)),
        (47, (0, 12, 24, 36, 47)),
        (48, (0, 12, 24, 36, 48)),
        (49, (1, 13, 25, 37, 49)),
    ],
)
def test_prefix_before_pooling_and_ordered_bands(close, bounds):
    raw = _ramp(close * FRAME)
    expected = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    stream = Stream()
    result = cv.vector(stream, raw, close)
    assert len(stream.calls) == 1
    np.testing.assert_array_equal(stream.calls[0], expected)
    assert result.shape == (384,) and result.dtype == np.float64
    assert result.flags.c_contiguous and np.isfinite(result).all()

    rows = expected.reshape(close, FRAME)[:, :96].copy()
    rows[:, 0] = rows[:, 0].cumsum()
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        mean = rows[start:end].astype(np.float64).sum(axis=0) / (end - start)
        np.testing.assert_array_equal(result[i * 96 : (i + 1) * 96], mean)


def test_mean_never_rounded_to_float32():
    values = np.tile(np.array([2**24, 1, -(2**24)], np.float32), 4)
    result = cv.vector(
        lambda _: np.repeat(values[:, None], 96, axis=1), bytes(12 * STEP), 12
    )
    np.testing.assert_array_equal(result, np.full(384, 1 / 3, np.float64))


def test_changed_or_removed_future_cannot_reach_stream():
    stream = Stream()
    prefix = _ramp(49 * FRAME)
    ref = cv.vector(stream, prefix, 49)
    for suffix in (bytes(STEP), b"\xff\x7f" * (8 * FRAME)):
        np.testing.assert_array_equal(cv.vector(stream, prefix + suffix, 49), ref)
    assert len(stream.calls) == 3
    for call in stream.calls[1:]:
        np.testing.assert_array_equal(call, stream.calls[0])


@pytest.mark.parametrize("close", [None, 1, 11])
def test_abstain_without_sufficient_history(close):
    assert cv.vector(_never, bytes(50 * STEP), close) is None


@pytest.mark.parametrize("close", [False, True, 0, -1, 13, 12.0, np.int64(12), "12"])
def test_invalid_closing_frame(close):
    with pytest.raises(Invalid, match="^wk300v_close$"):
        cv.vector(_never, bytes(12 * STEP), close)


@pytest.mark.parametrize(
    "raw", [b"", bytearray(STEP), bytes(13 * STEP - 1), bytes(13 * STEP - 2)]
)
def test_invalid_pcm_including_incomplete_final_frame(raw):
    with pytest.raises(Invalid, match="^wk300v_pcm$"):
        cv.vector(_never, raw, 12)


@pytest.mark.parametrize(
    "history",
    [
        None,
        np.zeros((48, 96), np.float32),
        np.zeros((49, 95), np.float32),
        np.zeros((49, 96), np.float64),
        np.zeros((49, 96), np.int32),
        np.zeros(49 * 96, np.float32),
        np.zeros((49, 96, 1), np.float32),
        np.ma.array(np.zeros((49, 96), np.float32)),
        np.full((49, 96), np.inf, np.float32),
        np.full((49, 96), np.nan, np.float32),
    ],
)
def test_invalid_history(history):
    with pytest.raises(Invalid, match="^wk300v_history$"):
        cv.vector(lambda _: history, bytes(49 * STEP), 49)


class Vad:
    """Only a nonzero sample in a new 512-sample block yields a positive."""

    def run(self, outputs, feeds):
        assert outputs == ["output", "stateN"]
        score = np.any(feeds["input"][0, -512:])
        return np.array([[score]], np.float32), feeds["state"]


@pytest.mark.parametrize("lead", [0, 34])
def test_training_uses_first_close_despite_continuation_not_later_clip(lead):
    # Seven blocks after the silence trigger three frames. Twelve quiet frames close.
    speech = _ramp(7 * 512)
    raw_speech = bytes(lead * STEP) + speech
    stop = lead + 15
    prefix = raw_speech.ljust(stop * STEP, b"\0")
    stream = Stream()
    reference = cv.vector(stream, prefix, stop)
    for raw, reason in (
        (raw_speech, "ok"),
        (prefix, "ok"),
        (prefix + speech, "continued"),
    ):
        trace, clip = window.window(Vad(), raw, fit=True)
        assert trace["reason"] == reason and trace["close"] == stop - 1
        assert (clip is None) == (reason == "continued")
        close, result = cv.training(stream, Vad(), raw)
        assert close == stop
        np.testing.assert_array_equal(result, reference)
        np.testing.assert_array_equal(stream.calls[-1], stream.calls[0])
    assert len(stream.calls) == 4


@pytest.mark.parametrize("raw", [bytes(STEP), _ramp(512), _ramp(102 * FRAME)])
def test_training_no_closing_frame(raw):
    assert cv.training(_never, Vad(), raw) == (None, None)


@pytest.mark.parametrize("raw", [b"", b"\0", bytearray(STEP), bytes(2 * 320001)])
def test_training_reuses_fit_limits(raw):
    with pytest.raises(Invalid, match="^wn5e_pcm$"):
        cv.training(_never, Vad(), raw)


@pytest.mark.parametrize("close", [None, 5])
def test_pcm_contract_precedes_abstention(close):
    with pytest.raises(Invalid, match="^wk300v_pcm$"):
        cv.vector(_never, bytes(5 * STEP + 2), close)


def test_short_close_still_requires_its_entire_frame():
    assert cv.vector(_never, bytes(5 * STEP), 5) is None
    with pytest.raises(Invalid, match="^wk300v_close$"):
        cv.vector(_never, bytes(5 * STEP), 6)


def test_nonfinite_discarded_embedding_invalidates_history():
    history = np.zeros((49, 96), np.float32)
    history[0, -1] = -np.inf
    with pytest.raises(Invalid, match="^wk300v_history$"):
        cv.vector(lambda _: history, bytes(49 * STEP), 49)


def _return_window(monkeypatch, result):
    def fake(session, raw, *, fit):
        assert fit is True
        return result

    monkeypatch.setattr(window, "window", fake)


@pytest.mark.parametrize(
    "result",
    [None, (), ({"close": None},), (None, None), ([], None), ({}, None)],
)
def test_missing_or_malformed_trace_is_not_an_abstention(monkeypatch, result):
    _return_window(monkeypatch, result)
    with pytest.raises(Invalid, match="^wk300v_trace$"):
        cv.training(_never, None, bytes(5 * STEP))


@pytest.mark.parametrize("index", [None, *range(11)])
def test_distinguish_observed_short_close_from_no_close(monkeypatch, index):
    # Real WN5-E currently needs at least 15 frames. Isolate the adapter contract.
    _return_window(monkeypatch, ({"close": index}, None))
    observed = None if index is None else index + 1
    assert cv.training(_never, None, bytes(5 * STEP)) == (observed, None)


@pytest.mark.parametrize("index", [-1, 37, True, 12.0, np.int64(12)])
def test_invalid_zero_based_fit_index(monkeypatch, index):
    # Four full frames plus one sample round to five, then 32 fit frames.
    _return_window(monkeypatch, ({"close": index}, None))
    with pytest.raises(Invalid, match="^wk300v_close$"):
        cv.training(_never, None, _ramp(4 * FRAME + 1))


@pytest.mark.parametrize("index", [11, 36])
def test_first_usable_and_last_padded_fit_frame(monkeypatch, index):
    _return_window(monkeypatch, ({"close": index}, None))
    raw = _ramp(4 * FRAME + 1)
    stream = Stream()
    close, result = cv.training(stream, None, raw)
    assert close == index + 1
    assert result.shape == (384,)
    assert len(stream.calls) == 1
    expected = raw.ljust(close * STEP, b"\0")
    reference = np.frombuffer(expected, "<i2").astype(np.float32) / 32768.0
    np.testing.assert_array_equal(stream.calls[0], reference)


def test_real_stream_restarts_history_per_vector(monkeypatch):
    # Keep Stream's framing and state lifecycle. Replace only its two ONNX sessions.
    histories = []

    def mel(_, feed):
        return [np.full((8, 32), feed["input"][0, -1], np.float32)]

    def embed(_, feed):
        history = feed["input_1"].reshape(76, 32)
        histories.append(history.copy())
        return [np.full(96, history.mean(), np.float32)]

    sessions = {"melspectrogram.onnx": mel, "embedding_model.onnx": embed}
    monkeypatch.setattr(
        wake_contrast, "session", lambda name: SimpleNamespace(run=sessions[name])
    )
    stream = wake_contrast.Stream({name: name for name in sessions})
    first = cv.vector(stream, bytes(15 * STEP), 12)
    different = cv.vector(stream, _ramp(13 * FRAME), 13)
    again = cv.vector(stream, bytes(12 * STEP), 12)
    assert len(histories) == 12 + 13 + 12
    for start in (0, 12, 25):
        assert (histories[start][:-8] == 1).all()
    assert not np.array_equal(first, different)
    np.testing.assert_array_equal(again, first)
