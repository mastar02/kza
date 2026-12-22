"""AM568. Observe adjacent AM1 closures on an injected local channel.

The caller supplies a local reader and guards consent, review demand, process
identity and configuration. Health and public and private microphone counts
are the only audio-service projections requested.
One fresh health read and two public microphone reads bracket each private
sample. Start a new baseline after each missing or overtaken observation.
Return aggregate deltas only; never infer the contents of gaps.
"""

from asyncio import CancelledError
import time

import ambient_progress as am
import coverage_poll as poll


def _need(ok):
    if not ok:
        raise ValueError


class _Meter:
    def __init__(self):
        self.last = None
        self.hidden = False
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
        _need(type(pre) is type(post) is int and 0 < pre <= post < (1 << 64) - 1)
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
            self.hidden = block["unknown"] > 1
        else:
            previous, frames = self.last
            delta = am.delta(previous, block, frames, post)
            if delta is None:
                self.out["repeated"] += 1
            else:
                # delta() can only see two cumulative totals. After one
                # entire known block, any unwitnessed opening from an older
                # gap has expired. A repeated projection is not a new block.
                carry = self.hidden or bool(delta["open_before"])
                starts = delta["opened"] + delta["unknown"] + int(carry)
                _need(delta["ongoing"] <= (am._SEGMENT_CAP - 1) * starts)
                self.hidden = delta["unknown"] > 0
                self.out["changed"] += 1
                for k, v in delta.items():
                    self.out[k] += v
        self.last = block.copy(), pre


def _sample(watch, audio, n, allow, now, wait):
    def allowed():
        try:
            return allow() is True
        except Exception:
            raise RuntimeError from None

    _need(type(n) is int and 2 <= n <= 1800 and allowed())
    health = audio.unary_unary("/nexa.v1.AudioService/GetHealth")
    microphones = audio.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    series = {room: _Meter() for room in poll._ROOMS}
    previous = capture = public = None
    last = None

    def stamp():
        nonlocal last
        tick = now()
        _need(type(tick) is int and (last is None or tick >= last))
        last = tick
        return tick

    def guard():
        _need(
            stamp() - start < poll._LIMIT
            and allowed()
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


def observe(watch, audio, n, allow, *, now=time.monotonic_ns, wait=time.sleep):
    """Count AM1 deltas. Use a monotonic clock in ns and a wait in seconds.

    A premature exit cannot certify an observation, even with exit code 0.
    A permission provider failure aborts as unavailable. Rejected permission,
    clock violations and reader ValueError or KeyError abort as invalid.
    The error class does not identify the cause of a rejected reading.
    """
    try:
        return _sample(watch, audio, n, allow, now, wait)
    except (ValueError, KeyError):
        failure = ValueError("ambient_poll_invalid")
    except Exception:
        failure = RuntimeError("ambient_poll_unavailable")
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
