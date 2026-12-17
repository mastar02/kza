"""WN4 — causal boundary and native frame conventions on generated ramps."""

import numpy as np
import pytest

import wake_address_front as f
from experiment import Invalid


def ramp(count):
    return np.arange(count, dtype="<i2").tobytes()


class Vad:
    def __init__(self, crossing, score=f.CROSS):
        self.crossing = crossing
        self.score = score
        self.seen = 0
        self.prior = np.zeros(f.CONTEXT, np.float32)

    def run(self, names, feeds):
        assert names == ["output", "stateN"]
        i = self.seen
        assert i <= self.crossing
        x = feeds["input"]
        assert x.shape == (1, f.BLOCK + f.CONTEXT)
        assert x.dtype == np.float32 and feeds["sr"] == 16000
        assert np.array_equal(x[0, : f.CONTEXT], self.prior)
        self.prior = x[0, -f.CONTEXT :].copy()
        assert np.all(feeds["state"] == i)
        self.seen += 1
        value = (
            self.score if i == self.crossing else np.nextafter(f.CROSS, np.float32(0))
        )
        return np.asarray([[value]]), feeds["state"] + 1


@pytest.mark.parametrize("block", [0, 1, 2, 3, 4, 5, 14, 79, 102])
def test_crossing_is_owned_by_final_sample(block):
    frame = ((block + 1) * 512 - 1) // 1280
    raw = ramp((frame + 16) * 1280)
    session = Vad(block)
    index, x = f.window(session, raw + bytes(1280 * 2))
    assert index == frame and session.seen == block + 1
    assert x.flags.owndata
    want = np.frombuffer(raw, "<i2").astype("f") / 32768.0
    want = np.pad(want, (max(0, 3 - frame) * 1280, 0))[-19 * 1280 :]
    assert np.array_equal(x, want)
    y = f.window(Vad(block), raw + b"\xff" * (17 * 1280 * 2))[1]
    assert np.array_equal(x, y)
    assert np.array_equal(f.features(x, check=True), f.features(y))


def test_early_or_missing_crossing_never_pads_past_an_external_file():
    raw = ramp(16 * 1280)
    assert f.window(Vad(2), raw) == (1, None)
    assert f.window(Vad(100), raw) == (None, None)
    with pytest.raises(Invalid):
        f.window(Vad(1), raw[:-2])
    assert f.window(Vad(1), raw[:-2], internal=True)[1][-1] == 0
    assert f.window(Vad(1), raw[:-2560], internal=True) == (0, None)


@pytest.mark.parametrize(
    "bad", [1.0, True, np.float32(-1), np.float32(np.nan), np.float32(2)]
)
def test_broken_score(bad):
    with pytest.raises(Invalid):
        f.window(Vad(0, bad), ramp(1280))


@pytest.mark.parametrize(
    "bad",
    [b"", b"0", bytearray(2560), None, bytes(1025 * 2560)],
    ids=["empty", "odd", "mutable", "absent", "long"],
)
def test_requires_s16le_bytes(bad):
    with pytest.raises(Invalid):
        f.window(Vad(0), bad, internal=True)


def test_single_frame_path_really_compared(monkeypatch):
    x = f.window(Vad(0), ramp(16 * 1280))[1]
    original = f.mel._Front.consume
    monkeypatch.setattr(
        f.mel._Front,
        "consume",
        lambda obj, a: original(obj, a) + (1.0 if len(a) == 1 else 0.0),
    )
    with pytest.raises(Invalid, match="wn4_incremental"):
        f.features(x, check=True)


def test_cold_vad_agrees_with_hf5c():
    # The old fixed-window meter consumes to its endpoint. Compare all
    # threshold-edge crossings with the early-exit meter on the same PCM.
    class Full:
        def __init__(self, i):
            self.i = i

        def run(self, names, feeds):
            self.i -= 1
            y = f.CROSS if self.i == -1 else np.float32(0)
            return np.asarray([[y]], np.float32), feeds["state"]

    pcm = np.arange(f.hf.N, dtype="<i2")
    for i in range(len(pcm) // 512 + 1):
        hot = np.flatnonzero(f.hf.peaks(Full(i), pcm) >= f.CROSS)
        assert f._first(Full(i), pcm) == (hot[0] if len(hot) else None)
