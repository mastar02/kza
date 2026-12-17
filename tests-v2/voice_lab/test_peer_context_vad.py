"""HF19. Artificial S16, frame-driven expectations and ONNX doubles only."""

import numpy as np
import pytest

import peer_context_vad as observer
import peer_voice
from experiment import Invalid

# History index, skipped leading samples, history calls, and calls per frame.
CASES = {
    "cold": (None, 0, 0, (2, 3)),
    "phase": (None, 256, 0, (3, 2)),
    "zero24": (180, 1280, 60, (2, 3)),
    "zero25": (180, 0, 62, (3, 2)),
    "white24": (144, 1280, 60, (2, 3)),
    "white25": (144, 0, 62, (3, 2)),
    "main24": (0, 1280, 60, (2, 3)),
    "main25": (0, 0, 62, (3, 2)),
    "edge24": (1, 1280, 60, (2, 3)),
    "edge25": (1, 0, 62, (3, 2)),
}


@pytest.fixture
def windows():
    # Distinct markers even for the designated silence slot to test addressing.
    rng = np.random.default_rng(19)
    data = [np.zeros(32000, "<i2")] * 184
    for i in (0, 1, 144, 180, 183):
        x = rng.integers(-32768, 32768, 32000, dtype="<i2")
        x[[0, -1]] = (-32768, 32767)
        data[i] = x
    for x in data:
        x.setflags(write=False)
    return tuple(data)


class Trace:
    def __init__(self, warm):
        self.warm = warm
        self.chunks = []
        self.states = []
        self.scores = []

    def run(self, outputs, fields):
        assert outputs == ["output", "stateN"]
        assert fields.keys() == {"input", "state", "sr"}
        rate, chunk, state = fields["sr"], fields["input"], fields["state"]
        assert rate.shape == () and rate.dtype == np.int64 and rate.item() == 16000
        assert chunk.shape == (1, 576) and state.shape == (2, 1, 128)
        assert chunk.dtype == state.dtype == np.float32
        i = len(self.chunks)
        self.chunks.append(chunk[0].copy())
        self.states.append(state.copy())
        # All warm-up peaks exceed every target peak. Any leakage is visible.
        value = 1 if i < self.warm else ((37 * i) % 79 + 1) / 128
        self.scores.append(value)
        return [np.array([[value]], "<f4"), state + np.float32(1)]


@pytest.mark.parametrize("arm", CASES)
def test_history_context_phase_recurrence_and_frame_peaks(windows, arm):
    assert observer.ARMS == tuple(CASES)
    source, skip, warm, cadence = CASES[arm]
    prefix = np.zeros(skip, "<i2") if source is None else windows[source][skip:]
    stream = np.r_[prefix, windows[-1]].astype(np.float32) / 32768
    fake = Trace(warm)
    got = observer.peaks(fake, windows, 183, arm)
    assert got.shape == (25,) and got.dtype == np.dtype("<f4")
    # Independent frame cadence. The last 256 samples complete a block only
    # in phase/25. Otherwise they cannot contribute to any inferred peak.
    cursor = warm
    expected = []
    for frame in range(25):
        count = cadence[frame % 2]
        expected.append(max(fake.scores[cursor : cursor + count]))
        cursor += count
    assert len(fake.chunks) == cursor
    np.testing.assert_array_equal(got, expected)
    chunks = np.stack(fake.chunks)
    assert not chunks[0, :64].any()
    np.testing.assert_array_equal(chunks[1:, :64], chunks[:-1, -64:])
    np.testing.assert_array_equal(chunks[:, 64:].ravel(), stream[: cursor * 512])
    assert len(stream) - cursor * 512 == (256 if cadence[0] == 2 else 0)
    assert np.all(np.stack(fake.states) == np.arange(cursor)[:, None, None, None])


def test_cold_bits_match_hf5_and_shared_session_resets_even_for_self_history(windows):
    class Stateful:
        def run(self, _, fields):
            state = fields["state"]
            y = fields["input"][0, [2, 64, 575]].sum() / np.float32(16)
            score = np.float32(0.5) + y + state[0, 0, 0] / np.float32(1024)
            return np.array([[score]], "<f4"), state + np.float32(1)

    fake = Stateful()
    reference = peer_voice.peaks(fake, windows[0])
    warmed = observer.peaks(fake, windows, 0, "main25")
    assert not np.array_equal(reference, warmed)
    for _ in range(2):
        cold = observer.peaks(fake, windows, 0, "cold")
        np.testing.assert_array_equal(cold.view("<u4"), reference.view("<u4"))


@pytest.mark.parametrize(
    "count,index,arm",
    [
        (183, 0, "cold"),
        (185, 0, "cold"),
        (184, -1, "cold"),
        (184, 184, "cold"),
        (184, True, "cold"),
        (184, 1.0, "cold"),
        (184, 0, "main23"),
        (184, 0, ["cold"]),
    ],
)
def test_invalid_coordinate(windows, count, index, arm):
    with pytest.raises(Invalid, match="^hf19_case$"):
        observer.peaks(None, (windows[0],) * count, index, arm)


def test_only_fixed_tuple(windows):
    with pytest.raises(Invalid, match="^hf19_case$"):
        observer.peaks(None, list(windows), 0, "phase")


@pytest.mark.parametrize("index", [144, 183])
@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros(32000, ">i2"),
        np.zeros(32000, "<u2"),
        np.zeros(31999, "<i2"),
        np.zeros((32000, 1), "<i2"),
        np.zeros(32000, "<f4"),
    ],
)
def test_bad_anchor_or_target_rejected_before_inference(windows, index, bad):
    data = list(windows)
    data[index] = bad
    with pytest.raises(Invalid, match="^hf19_s16$"):
        observer.peaks(None, tuple(data), 183, "white24")


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("missing", "outputs"),
        ("extra", "outputs"),
        ("malformed", "outputs"),
        ("exception", "inference"),
        ("non_array", "vad"),
        ("negative", "vad"),
        ("above", "vad"),
        ("nan", "vad"),
        ("score_shape", "vad"),
        ("score_dtype", "vad"),
        ("state_shape", "vad"),
        ("state_dtype", "vad"),
        ("state_inf", "vad"),
        ("state_nan", "vad"),
    ],
)
@pytest.mark.parametrize("call", [0, 62, 124])
def test_invalid_history_crossing_or_last_output_stops_immediately(
    windows, fault, reason, call
):
    class Fault(Trace):
        def run(self, outputs, fields):
            score, state = super().run(outputs, fields)
            if len(self.chunks) == call + 1:
                if fault == "exception":
                    raise RuntimeError("synthetic-marker")
                if fault == "state_inf":
                    state[1, 0, -1] = np.inf
                if fault == "state_nan":
                    state[0, 0, 0] = np.nan
                return {
                    "missing": [score],
                    "extra": [score, state, 0],
                    "malformed": None,
                    "non_array": (score.item(), state),
                    "negative": (-score, state),
                    "above": (score + 1, state),
                    "nan": (np.full_like(score, np.nan), state),
                    "score_shape": (score.ravel(), state),
                    "score_dtype": (score.astype(float), state),
                    "state_shape": (score, state.ravel()),
                    "state_dtype": (score, state.astype(float)),
                }.get(fault, (score, state))
            return score, state

    fake = Fault(62)
    with pytest.raises(Invalid, match=f"^hf19_{reason}$"):
        observer.peaks(fake, windows, 1, "edge25")
    assert len(fake.chunks) == call + 1
