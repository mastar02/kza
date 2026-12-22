"""HF529. Observe sequential PC2 and HF12 positions on an injected local channel.

The caller guards continuous permission and service identity. Each permission
sample must succeed, including one after reducing all rooms. No partial result,
individual counters, block positions or times leave the observer.
"""

from asyncio import CancelledError
import math
import time

import coverage_overlap
import xvf_monitor as monitor
import xvf_right_trial as trial

_ROOMS = ("escritorio", "living", "cocina", "hall")
_TOTALS = ("selected", "published", "recovered", "playback_frames")
_FIELDS = ("frames", *_TOTALS, "age_ms")
_INTERVAL = 1_001_000_000
_LIMIT = 650_000_000


def _need(ok):
    if not ok:
        raise ValueError


def _counter(n):
    return type(n) is int and 0 <= n < 1 << 64


def _health(watch, payload, previous):
    up, state, counts, _ = watch.service_info(
        watch.fields(payload), b"nexa-audiod", trial._HEALTH
    )
    _need(
        type(state) is int
        and state == 1
        and type(up) is int
        and 0 < up < 1 << 64
        and type(counts) is dict
        and counts.keys() == set(trial._HEALTH)
        and all(_counter(n) for n in counts.values())
    )
    if previous is not None:
        _need(up > previous[0] and counts == previous[1])
    return up, counts.copy()


def _public(watch, payload, previous):
    rows, seen = {}, set()
    for tag, raw in watch.fields(payload, watch._PC2_SNAPSHOT):
        if tag != 3:
            _need(tag not in seen)
            seen.add(tag)
            continue
        mic = watch.microphone_fields(raw)
        _need(18 not in mic)
        name, data = watch.room_metrics_from_fields(mic)
        _need(name in _ROOMS and name not in rows)
        values = {k: data[k] for k in _FIELDS}
        _need(
            all(_counter(n) for n in values.values())
            and values["age_ms"] < 2000
            and values["frames"] > 0
        )
        # Capture tolerates brief plateaus. This study requires progress
        # before requesting either private view, even on the final poll.
        if previous is not None:
            old = previous[name]
            _need(
                values["frames"] > old["frames"]
                and all(values[k] >= old[k] for k in _TOTALS)
            )
        rows[name] = values
    _need(rows.keys() == trial._ROOMS)
    return rows


def _positions(watch, audio, mode):
    rows = watch.coverage_snapshot(audio, **{mode: True})
    _need(type(rows) is dict and rows.keys() == trial._ROOMS)
    _need(any(block is not None for block in rows.values()))
    positions = dict.fromkeys(_ROOMS)
    for name, block in rows.items():
        if block is not None:
            _need(type(block) is dict)
            if mode == "raw_pairs":
                monitor.check(watch, block, True)
            else:
                # The wire decoder checks the count relationships. Require
                # exactly PC2 (PC1 counters plus its eight start counts).
                _need(
                    block.keys() == {*watch._COVERAGE, "starts"}
                    and all(type(k) is str for k in block)
                    and all(_counter(block[k]) for k in watch._COVERAGE)
                )
                starts = block["starts"]
                _need(
                    type(starts) is dict
                    and starts.keys() == set(watch._STARTS)
                    and all(type(k) is str and _counter(v) for k, v in starts.items())
                )
            n = block["measured_frames"]
            _need(type(n) is int and 0 < n < 1 << 64 and n % monitor.FRAMES == 0)
            positions[name] = n
    return positions


def _sample(watch, audio, n, allow, now, wait):
    _need(type(n) is int and 33 <= n <= 1800 and allow() is True)
    health = audio.unary_unary("/nexa.v1.AudioService/GetHealth")
    microphones = audio.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    series = {room: [] for room in _ROOMS}
    previous = capture = public = None
    last = 0

    def stamp():
        nonlocal last
        t = now()
        _need(type(t) in (int, float) and math.isfinite(t))
        tick = round(t * 1_000_000_000)
        _need(tick >= last)
        last = tick
        return tick

    def before_read():
        _need(allow() is True and stamp() - start < _LIMIT)

    modes = ("starts", "raw_pairs")
    start = None
    for _ in range(n):
        if start is not None:
            # Space starts, never catch up with a burst after a delayed poll.
            due = start + _INTERVAL
            wait(max(0, due - stamp()) / 1e9)
            tick = stamp()
            _need(tick >= due and tick // 1_000_000 - start // 1_000_000 <= 1800)
            start = tick
        else:
            start = stamp()
        before_read()
        previous = _health(
            watch, health(b"", timeout=1, wait_for_ready=False), previous
        )
        before_read()
        payload = microphones(b"", timeout=1, wait_for_ready=False)
        capture = trial._capture(watch, payload, capture, previous[0])
        public = _public(watch, payload, public)
        del payload
        positions = {}
        for mode in modes:
            before_read()
            positions[mode] = _positions(watch, audio, mode)
        modes = modes[::-1]
        _need(stamp() - start < _LIMIT)
        for room, seq in series.items():
            seq.append(
                (
                    start // 1_000_000,
                    public[room],
                    positions["starts"][room],
                    positions["raw_pairs"][room],
                )
            )
    result = {room: coverage_overlap.summarize(seq) for room, seq in series.items()}
    _need(allow() is True)
    return result


def observe(watch, audio, n, allow, *, now=time.monotonic, wait=time.sleep):
    """Return only per-room summaries. Clock and sleep use monotonic seconds."""
    try:
        return _sample(watch, audio, n, allow, now, wait)
    except Exception:
        failure = ValueError("coverage_poll_invalid")
    except CancelledError:
        failure = CancelledError()
    except KeyboardInterrupt:
        failure = KeyboardInterrupt()
    except SystemExit:
        failure = SystemExit(1)
    except GeneratorExit:
        failure = GeneratorExit()
    except BaseException:
        failure = BaseException("coverage_poll_interrupted")
    finally:
        del watch, audio, n, allow, now, wait
    # Raise outside the private handler. Even an active caller exception must
    # not be chained into the public failure.
    try:
        raise failure from None
    finally:
        failure.__context__ = None
        del failure
