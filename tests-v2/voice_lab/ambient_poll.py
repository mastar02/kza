"""AM568. Observe adjacent AM1 closures on an injected local channel.

The caller guards consent, review demand, process identity and configuration.
One fresh health read and two public microphone reads bracket each private
sample. End each room's series at a missing or overtaken observation. Return
aggregate deltas only; omit the baseline and never infer the contents of gaps.
"""

from asyncio import CancelledError
import math
import time

import ambient_progress as am
import coverage_poll as poll


def _need(ok):
    if not ok:
        raise ValueError


class _Meter:
    def __init__(self):
        self.last = None
        self.out = dict.fromkeys(
            (
                *am._FIELDS,
                "open_before",
                "open_after",
                "baseline",
                "missing",
                "overtaken",
                "repeated",
                "changed",
            ),
            0,
        )

    def add(self, block, pre, post):
        _need(0 < pre <= post < (1 << 64) - 1)
        if block is None:
            self.out["missing"] += 1
            self.last = None
            return
        am._block(block, post)
        if block["measured_frames"] > pre:
            self.out["overtaken"] += 1
            self.last = None
            return
        if self.last is None:
            self.out["baseline"] += 1
        else:
            previous, frames = self.last
            delta = am.delta(previous, block, frames, post)
            if delta is None:
                self.out["repeated"] += 1
            else:
                self.out["changed"] += 1
                for k, v in delta.items():
                    self.out[k] += v
        self.last = block.copy(), pre


def _sample(watch, audio, n, allow, now, wait):
    _need(type(n) is int and 2 <= n <= 1800 and allow() is True)
    health = audio.unary_unary("/nexa.v1.AudioService/GetHealth")
    microphones = audio.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    series = {room: _Meter() for room in poll._ROOMS}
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

    def guard():
        _need(
            stamp() - start < poll._LIMIT
            and allow() is True
            and stamp() - start < poll._LIMIT
        )

    def ordinary(before):
        nonlocal capture, public
        guard()
        payload = microphones(b"", timeout=1, wait_for_ready=False)
        capture = poll.trial._capture(watch, payload, capture, previous[0])
        old = public
        public = poll._public(watch, payload, old if before else None)
        if old is not None and not before:
            _need(
                all(
                    public[r][k] >= old[r][k]
                    for r in series
                    for k in ("frames", *poll._TOTALS)
                )
            )
        return {room: row["frames"] for room, row in public.items()}

    start = None
    for _ in range(n):
        if start is None:
            start = stamp()
        else:
            due = start + poll._INTERVAL
            wait(max(0, due - stamp()) / 1e9)
            tick = stamp()
            _need(due <= tick <= start + 1_800_000_000)
            start = tick
        guard()
        previous = poll._health(
            watch, health(b"", timeout=1, wait_for_ready=False), previous
        )
        pre = ordinary(True)
        guard()
        rows = watch.coverage_snapshot(audio, ambient=True)
        _need(type(rows) is dict and rows.keys() == set(series))
        _need(any(block is not None for block in rows.values()))
        post = ordinary(False)
        guard()
        for room, meter in series.items():
            meter.add(rows[room], pre[room], post[room])
        _need(stamp() - start < poll._LIMIT)
    result = {room: meter.out for room, meter in series.items()}
    guard()
    return result


def observe(watch, audio, n, allow, *, now=time.monotonic, wait=time.sleep):
    """Return per-room totals, including explicit zeros. Read no saved audio."""
    try:
        return _sample(watch, audio, n, allow, now, wait)
    except Exception:
        failure = ValueError("ambient_poll_invalid")
    except CancelledError:
        failure = CancelledError()
    except KeyboardInterrupt:
        failure = KeyboardInterrupt()
    except SystemExit:
        failure = SystemExit(1)
    except GeneratorExit:
        failure = GeneratorExit()
    except BaseException:
        failure = BaseException("ambient_poll_interrupted")
    finally:
        del watch, audio, n, allow, now, wait
    try:
        raise failure from None
    finally:
        failure.__context__ = None
        del failure
