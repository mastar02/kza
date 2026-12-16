"""RW2-R. Compare a synthetic Rust WakeBank trace on stdin, without model loads.

Run the voice-lab wake_tempo_reference integration test with --nocapture.
Pipe its stdout here. Add --candidate with the worker on PYTHONPATH to
check the proposed _rate_frames context manager against the same trace.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

FRAME, LEAD, TAIL = 1280, 30, 10
LENGTHS = (1, 9, 10, 11, 1279, 1280, 1281, 6400, 11520, 12799, 191999, 192000)
MARK = "RW2_REFERENCE="


def _signal(n):
    j = np.arange(n, dtype=np.int64)
    raw = ((40503 * j + 97 * (j >> 16)) % 65536 - 32768).astype(np.int16)
    raw[:5] = (-32768, 32767, 0, -1, 1)[:n]
    return raw.astype(np.float32) / np.float32(32768)


def _analytic(pcm, rate):
    """Global output coordinates, independent of Rust's ten-sample chunks."""
    count = LEAD + (pcm.size + FRAME - 1) // FRAME + TAIL
    # Index 0 is the initial previous sample. The extra trailing zero
    # makes the right-hand neighbour defined even on exact boundaries.
    x = np.zeros(2 + count * FRAME, np.float32)
    start = 1 + LEAD * FRAME
    x[start : start + pcm.size] = pcm
    blocks = count * rate // 10
    if rate == 10:
        return x[1:-1].reshape(blocks, FRAME)
    j = np.arange(1, blocks * FRAME + 1, dtype=np.int64)
    left, fraction = np.divmod(10 * j, rate)
    a = x[left]
    # Multiply before dividing. Combining the ratio rounds differently.
    change = (x[left + 1] - a) * fraction.astype(np.float32)
    return (a + change / np.float32(rate)).reshape(blocks, FRAME)


def _pin(x):
    return hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()


def _view(frames, count, rate):
    blocks = count * rate // 10
    if not (
        type(frames) is np.ndarray
        and frames.dtype == np.float32
        and frames.flags.c_contiguous
        and frames.shape == (blocks, FRAME)
        and np.isfinite(frames).all()
    ):
        raise ValueError("rw2_shape")
    ignored = LEAD * rate // 10
    converted = np.trunc(np.clip(frames, -1, 1) * np.float32(32767))
    return dict(
        rate=rate,
        blocks=blocks,
        ignored=ignored,
        scored=blocks - ignored,
        unemitted_samples=count * FRAME * rate // 10 - blocks * FRAME,
        pcm_f32le_sha256=_pin(frames),
        scored_f32le_sha256=_pin(frames[ignored:]),
        trunc32767_f32le_sha256=_pin(converted),
    )


def _case(n, rate_frames):
    pcm = _signal(n)
    count = LEAD + (n + FRAME - 1) // FRAME + TAIL
    views = []
    for rate in (10, 11, 12):
        if rate == 10 or rate_frames is None:
            views.append(_view(_analytic(pcm, rate), count, rate))
        else:
            before = _pin(pcm)
            with rate_frames(pcm, rate, lambda: False) as frames:
                views.append(_view(frames, count, rate))
            if np.any(frames.view(np.uint8)) or before != _pin(pcm):
                raise ValueError("rw2_lifetime")
    return dict(samples=n, source_blocks=count, views=views)


def _reference(rate_frames=None):
    return dict(
        schema="nexa-wake-tempo-reference-v1",
        frame=FRAME,
        lead=LEAD,
        tail=TAIL,
        cases=[_case(n, rate_frames) for n in LENGTHS],
    )


def _encode(row):
    return json.dumps(
        row, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("rw2_duplicate")
    return out


def verify(lines, rate_frames=None):
    """Validate one closed Rust record and, optionally, the worker's views."""
    records = [line.removeprefix(MARK) for line in lines if line.startswith(MARK)]
    if len(records) != 1:
        raise ValueError("rw2_record")
    rust = _encode(json.loads(records[0], object_pairs_hook=_unique))
    if rust != _encode(_reference()):
        raise ValueError("rw2_reference")
    if rate_frames is not None and rust != _encode(_reference(rate_frames)):
        raise ValueError("rw2_candidate")
    return dict(
        cases=len(LENGTHS),
        candidate=rate_frames is not None,
        reference_sha256=hashlib.sha256(rust).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    callback = None
    if args.candidate:
        from nexa_ml import wake_replay

        callback = wake_replay._rate_frames
    print(_encode(verify(sys.stdin, callback)).decode())


def test_boundaries_and_warmup():
    for rate in (11, 12):
        view = _analytic(_signal(1), rate)
        start = LEAD * rate // 10
        assert view.shape == (41 * rate // 10, FRAME)
        assert not view[:start].any()
        assert view[start, 0] == -np.float32(10) / np.float32(rate)
        assert view[start, 1] == np.float32(-1) + np.float32(20 - rate) / np.float32(
            rate
        )
        assert not view[start:, :].reshape(-1)[2:].any()
    assert [v["unemitted_samples"] for v in _case(11520, None)["views"]] == [
        0,
        1152,
        1024,
    ]
    longest = _case(192000, None)["views"]
    assert [v["blocks"] for v in longest] == [190, 209, 228]
    assert [v["scored"] for v in longest] == [160, 176, 192]


def test_reference_requires_one_complete_record_and_exact_views():
    from contextlib import contextmanager

    import pytest

    @contextmanager
    def observed(pcm, rate, stop):
        assert not stop()
        frames = _analytic(pcm, rate)
        if fault == "pcm":
            frames[-1, -1] = np.float32(-0.0)
        try:
            yield frames
        finally:
            if fault != "wipe":
                frames.fill(0)

    record = _reference()
    line = MARK + _encode(record).decode()
    fault = None
    result = verify(["running 1 test", line], observed)
    assert result["candidate"] and result["cases"] == 12
    assert (
        result["reference_sha256"]
        == "0ea6b341362b630bdd9aaff970ea4f321860db099ba5dece06f5fe1558b84296"
    )
    for lines in ([], [line, line], [MARK + '{"frame":1280,"frame":1280}']):
        with pytest.raises(ValueError):
            verify(lines)
    record["cases"][0]["samples"] = True
    with pytest.raises(ValueError, match="rw2_reference"):
        verify([MARK + _encode(record).decode()])
    for fault, code in (("pcm", "rw2_candidate"), ("wipe", "rw2_lifetime")):
        with pytest.raises(ValueError, match=code):
            verify([line], observed)


if __name__ == "__main__":
    main()
