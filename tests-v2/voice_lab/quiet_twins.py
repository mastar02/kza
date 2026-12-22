"""HF402. Synthetic S16 blocks for a passive comparison of capture continuity.

Frequency is local to one 80 ms block. At +37 Hz the controls span 82.96,
242.96 or 566.96 cycles. Restarting phase at each of the 159 seams advances
it by 0.04 cycles (14.4 degrees): the next unmarked S16 sample is 0 instead
of -16. The marker adds one unit at a zero of the already rounded block.
Matching the conversion below does not establish a match after model resets.
"""

import numpy as np

from corpus import FRAME, HZ
from experiment import require

FREQUENCIES = (1000, 3000, 7050, 1037, 3037, 7087)
FRAMES = 160


def _checked(pair: np.ndarray) -> np.ndarray:
    require(
        type(pair) is np.ndarray and pair.shape == (2, FRAME) and pair.dtype == "<i2",
        "hf402_s16",
    )
    require(np.all(pair.max(axis=1) > pair.min(axis=1)), "hf402_constant")
    pcm = pair.astype("<f4") / np.float32(32768)
    # hw/onnx/wake.rs::wake_score. Preserve even the sign of truncated zero.
    mel = np.trunc(np.clip(pcm, -1, 1) * np.float32(32767))
    require(mel[0].tobytes() == mel[1].tobytes(), "hf402_mel")
    energy = np.square(pair, dtype=np.int64).sum(axis=1)
    require(energy[0] == energy[1], "hf402_energy")
    # dsp.rs::frame_rms accumulates in f64 and rounds only after the root.
    rms = np.sqrt(np.square(pcm, dtype=np.float64).sum(axis=1) / FRAME).astype("<f4")
    require(rms[0] == rms[1] and 0 < rms[0] <= np.float32(0.004), "hf402_rms")
    diff = np.flatnonzero(pair[0] != pair[1])
    require(
        diff.size == 2
        and diff[0] == 0
        and np.array_equal(pair[:, diff], [[1, 0], [0, 1]]),
        "hf402_marker",
    )
    return pcm


def bank() -> dict[str, np.ndarray]:
    """Return independent read-only mono streams. Frame zero is fixed in both."""
    result = {}
    for hz in FREQUENCIES:
        phase = (np.arange(FRAME) * hz) % HZ
        block = np.rint(64 * np.sin(2 * np.pi * phase / HZ)).astype("<i2")
        zeros = np.flatnonzero(block == 0)
        require(zeros.size >= 2 and zeros[0] == 0, "hf402_zeros")
        pair = np.tile(block, (2, 1))
        pair[[0, 1], zeros[:2]] = 1
        pcm = _checked(pair)
        for mode, period in (("fixed", pcm[0]), ("moving", pcm.ravel())):
            wave = np.tile(period, FRAMES * FRAME // period.size)
            wave.flags.writeable = False
            result[f"f{hz}-{mode}"] = wave
    return result
