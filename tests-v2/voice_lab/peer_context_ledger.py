"""HF19. Validate both native orders in memory, return one forward grid."""

import hashlib
import re

import numpy as np

from experiment import Invalid, require
from peer_voice import FRAMES, SIZE, _run_length
from phase_repeat_inputs import parse

ARMS = (
    "cold",
    "phase",
    "zero24",
    "zero25",
    "white24",
    "white25",
    "main24",
    "main25",
    "edge24",
    "edge25",
)
_FIELDS = {"order", "index", "pcm_sha256", "peer", "peaks"}
MAX_BYTES = 2**21  # 368 rows of 250 decimal u32 values can exceed one MiB.


def _row(line, order, index, pin):
    try:
        row = parse(line.decode("utf-8"))
    except (Invalid, ValueError, OverflowError, RecursionError):
        raise Invalid("hf19_json") from None
    require(
        row.keys() == _FIELDS
        and row["order"] == order
        and type(row["index"]) is int
        and row["index"] == index
        and row["pcm_sha256"] == pin
        and type(row["peer"]) is bool,
        "hf19_row",
    )
    # JSON objects need not preserve the producer's arm traversal order.
    peaks = row["peaks"]
    require(type(peaks) is dict and peaks.keys() == set(ARMS), "hf19_arms")
    require(
        all(
            type(values) is list
            and len(values) == FRAMES
            and all(type(v) is int and 0 <= v < 2**32 for v in values)
            for values in peaks.values()
        ),
        "hf19_bits",
    )
    bits = np.asarray([peaks[arm] for arm in ARMS], dtype="<u4")
    # The nonnegative IEEE encodings up to 1.0 are ordered. Accept -0.0
    # too, but never a negative subnormal even on flush-to-zero hardware.
    require(
        ((bits <= 0x3F800000) | (bits == 0x80000000)).all(),
        "hf19_probability",
    )
    cold = bits[0].view("<f4")
    require(row["peer"] == (_run_length(cold) >= 3), "hf19_peer")
    return bits


def load(raw: bytes, digest: str, pins: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Bind every native row to the caller's ordered HF5 PCM fingerprints.

    The caller authenticates the synthetic bank. Repetition checks every bit,
    including signed zero, without doubling the number of evaluated windows.
    """
    require(
        type(raw) is bytes
        and 0 < len(raw) <= MAX_BYTES
        and type(digest) is str
        and hashlib.sha256(raw).hexdigest() == digest,
        "hf19_digest",
    )
    require(
        type(pins) is tuple
        and len(pins) == SIZE
        and all(type(p) is str and re.fullmatch("[0-9a-f]{64}", p) for p in pins)
        and len(set(pins)) == SIZE,
        "hf19_pins",
    )
    require(
        raw.endswith(b"\n") and b"\r" not in raw and raw.count(b"\n") == 2 * SIZE,
        "hf19_lines",
    )
    grid = np.empty((len(ARMS), SIZE, FRAMES), dtype="<u4")
    for pos, line in enumerate(raw[:-1].split(b"\n")):
        if pos < SIZE:
            grid[:, pos] = _row(line, "forward", pos, pins[pos])
        else:
            index = 2 * SIZE - 1 - pos
            bits = _row(line, "reverse", index, pins[index])
            require(np.array_equal(bits, grid[:, index]), "hf19_repeat")
    return {arm: grid[i].view("<f4") for i, arm in enumerate(ARMS)}
