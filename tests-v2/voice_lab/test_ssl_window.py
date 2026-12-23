"""KS818. Synthetic frame clocks and S16 samples, without a model or files."""

import struct

import numpy as np
import pytest

from experiment import Invalid
from ssl_window import window
import wake_address_front as wn4

F = 1280
B = 512
CROSS = np.float32(0.35)
BELOW = np.nextafter(CROSS, np.float32(0))


def signal(samples):
    return (
        np.random.default_rng(818)
        .integers(-32768, 32768, size=samples, dtype="<i2")
        .tobytes()
    )


class Pulse:
    """A single exact-threshold VAD block. Use state to expose any warm start."""

    def __init__(self, block):
        self.block = block
        self.calls = 0

    def run(self, names, feeds):
        assert names == ["output", "stateN"]
        state = feeds["state"]
        index = int(state[0, 0, 0])
        assert index == self.calls and np.all(state == index)
        assert feeds["sr"].item() == 16000
        assert index <= self.block, "consumed data after the first crossing"
        self.calls += 1
        score = CROSS if index == self.block else BELOW
        return np.array([[score]], np.float32), state + 1


def expected(raw, first):
    # Decode the closed interval independently, including its left boundary.
    start = max(0, first - 3) * F
    end = (first + 13) * F
    samples = struct.unpack_from(f"<{end - start}h", raw, 2 * start)
    prefix = [0.0] * (max(0, 3 - first) * F)
    return np.array(prefix + [x / 32768 for x in samples], dtype=np.float32)


@pytest.mark.parametrize("block", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 24, 25])
def test_crossing_owns_the_last_sample_and_matches_wn4(block):
    raw = signal(27 * F)
    first = ((block + 1) * B - 1) // F
    vad = Pulse(block)
    f, tick, pcm = window(vad, raw)
    assert (f, tick, vad.calls) == (first, first + 13, block + 1)
    assert pcm.tobytes() == expected(raw, first).tobytes()
    old_first, old_pcm = wn4.window(Pulse(block), raw)
    assert f == old_first and pcm.tobytes() == old_pcm[: 16 * F].tobytes()


def test_signal_driven_crossing_stays_fixed_at_every_complete_prefix():
    class Marker:
        def run(self, names, feeds):
            # The thirteenth Silero block straddles two 80 ms frames.
            hot = feeds["input"][0, -1] == -1
            return np.array([[hot]], np.float32), feeds["state"]

    samples = np.zeros(31 * F, dtype="<i2")
    samples[13 * B - 1] = -32768
    samples[18 * F - 1] = 32767
    samples[18 * F :] = -32768
    raw = samples.tobytes()
    want = expected(raw, 5).tobytes()
    for n in range(1, 32):
        f, tick, pcm = window(Marker(), raw[: 2 * F * n])
        assert f == (5 if n >= 6 else None)
        if n < 18:
            assert tick is None and pcm is None
        else:
            assert tick == 18 and pcm.tobytes() == want


def test_exact_s16_extremes_no_shared_storage_or_write_access():
    raw = struct.pack("<5h", -32768, 32767, -1, 0, 1) * (30 * F // 5)
    f, tick, pcm = window(Pulse(0), raw)
    assert (f, tick) == (0, 13)
    assert pcm.shape == (20480,) and pcm.dtype == np.float32
    assert pcm.flags.c_contiguous and not pcm.flags.writeable
    assert type(pcm.base) is bytes and len(pcm.base) == 20480 * 4
    assert pcm.tobytes() == expected(raw, 0).tobytes()
    with pytest.raises(ValueError):
        pcm.flags.writeable = True
    with pytest.raises(ValueError):
        pcm[-1] = 0


@pytest.mark.parametrize("block", [0, 4, 5, 9, 14, 31])
def test_no_late_window_or_invented_last_frame(block):
    f = ((block + 1) * B - 1) // F
    tick = f + 13
    raw = signal(tick * F)
    assert window(Pulse(block), raw[: -2 * F]) == (f, None, None)
    for missing in [1, 511, 512, 513, 1279]:
        assert window(Pulse(block), raw[: -2 * missing], training=True) == (
            f,
            None,
            None,
        )
    want = expected(raw, f).tobytes()
    vad = Pulse(block)
    for suffix in range(9):
        vad.calls = 0  # Same session, new independent state per wave.
        wave = raw + b"\xff\x7f" * (suffix * F)
        first, end, out = window(vad, wave)
        assert (first, end, vad.calls) == (f, tick, block + 1)
        assert out.tobytes() == want
        assert (
            window(Pulse(block), wave + b"\0\x80", training=True)[2].tobytes() == want
        )


@pytest.mark.parametrize("samples", [1, 511, 512, 1279, 1280, 1536, 2559, 2560])
def test_training_only_uses_complete_frames_and_never_invents_a_vote(samples):
    blocks = (samples // F * F) // B
    vad = Pulse(blocks)
    assert window(vad, signal(samples), training=True) == (None, None, None)
    assert vad.calls == blocks


def test_wn4_limit_and_last_possible_close():
    assert (wn4.MAX_FRAMES, wn4.FRAME, wn4.BLOCK) == (1024, F, B)
    raw = signal(1024 * F)
    f, tick, pcm = window(Pulse(2527), raw)
    assert (f, tick) == (1011, 1024)
    assert pcm.tobytes() == expected(raw, f).tobytes()
    assert window(Pulse(2530), raw) == (1012, None, None)
    assert window(Pulse(2560), raw) == (None, None, None)


@pytest.mark.parametrize(
    "raw,training",
    [
        (None, False),
        (bytearray(2560), False),
        (memoryview(bytes(2560)), True),
        (b"", True),
        (b"1", True),
        (bytes(2558), False),
        (bytes(2562), False),
        (bytes(2560), 1),
        (bytes(2560), np.bool_(True)),
        (bytes(1024 * 2560 + 2), True),
        (bytes(1025 * 2560), False),
    ],
    ids=[
        "none",
        "mutable",
        "view",
        "empty",
        "odd",
        "short",
        "tail",
        "int",
        "numpy",
        "long_train",
        "long",
    ],
)
def test_bad_wave_is_rejected_before_vad(raw, training):
    vad = Pulse(0)
    with pytest.raises(Invalid, match="^ks818_pcm$"):
        window(vad, raw, training=training)
    assert vad.calls == 0


@pytest.mark.parametrize("score", [np.nan, np.inf, -0.01, 1.1, None])
def test_bad_detector_output_does_not_become_a_missing_crossing(score):
    class Broken:
        def run(self, names, feeds):
            if score is None:
                raise RuntimeError("backend detail")
            return np.array([[score]], dtype=np.float32), feeds["state"]

    with pytest.raises(Invalid, match="^ks818_vad$"):
        window(Broken(), signal(13 * F))
