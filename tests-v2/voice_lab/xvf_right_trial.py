"""HF110. Finite diagnostic of one XVF3800 right output, only with an operator.

No CLI and no ALSA handle. The caller must hold the on-host diagnostic lock,
supply the reviewed room configuration and watch_audio module, monitor the
permission to review, and verify the original settings again afterwards.
"""

from contextlib import ExitStack, contextmanager
import math
import time

import xvf_monitor as monitor
import xvf_status as status

_ROOMS = frozenset(("escritorio", "living", "hall", "cocina"))
_REF = (7, 3)
_PROFILES = {"reference": _REF, "auto": (6, 3), "fast": (6, 2)}
_RIGHT = "AUDIO_MGR_OP_R"
_EXPECT = {
    "VERSION": (2, 0, 6),
    "USB_BIT_DEPTH": (16, 16),
    "AUDIO_MGR_OP_PACKED": (0, 0),
    "AUDIO_MGR_OP_UPSAMPLE": (0, 0),
    "AUDIO_MGR_OP_L": (8, 0),
    "SHF_BYPASS": 0,
    "AEC_ASROUTONOFF": 1,
    "AEC_ASROUTGAIN": 1.0,
}
_HEALTH = monitor.HEALTH + (
    "capture_zero_runs",
    "capture_dc_runs",
    "capture_repeated_runs",
    "capture_clipping_runs",
)


class UnverifiedRestore(Exception):
    """A fresh inventory by the operator is mandatory before any further trial."""


def _need(ok):
    if not ok:
        raise ValueError("hf110_invalid")


def _bind(rooms, room, devices):
    _need(
        type(room) is str and room in _ROOMS and type(rooms) is list and len(rooms) == 4
    )
    ports = {}
    for row in rooms:
        name, port, ch = row["room_id"], row["mic_usb_port"], row["mic_channel"]
        _need(
            name in _ROOMS
            and name not in ports
            and type(ch) is int
            and ch == 0
            and type(port) is str
        )
        ports[name] = port
    found = {}
    for dev in devices:
        _need(
            (dev.idVendor, dev.idProduct) == (0x2886, 0x001A)
            and dev.port_numbers
            and all(
                type(x) is int and 1 <= x <= 255
                for x in (dev.bus, dev.address, *dev.port_numbers)
            )
        )
        port = status.port_of(dev)
        _need(port not in found)
        found[port] = dev
    _need(len(found) == 4 and set(ports.values()) == found.keys())
    return found[ports[room]]


@contextmanager
def device(rooms, room):
    from usb import core, util
    from usb.backend import libusb1

    backend = libusb1.get_backend()
    _need(backend is not None)
    with ExitStack() as release:
        devices = []
        for candidate in core.find(
            idVendor=0x2886, idProduct=0x001A, find_all=True, backend=backend
        ):
            release.callback(util.dispose_resources, candidate)
            devices.append(candidate)
        yield _bind(rooms, room, devices)


def _read(dev, key):
    time.sleep(0.125)
    return status.query(dev, key)


def _confirm(dev, right):
    for key, val in _EXPECT.items():
        _need(_read(dev, key) == val)
    _need(_read(dev, _RIGHT) == right)


def _unmuted(dev):
    _need(
        _read(dev, "GPO_READ_VALUES")[1] == 0 and _read(dev, "GPI_READ_VALUES")[0] == 1
    )


def _write(dev, route):
    # Seeed xvf_host.py, XVF 2.0.6. Only AUDIO_MGR_OP_R. No packed
    # sources, raw mics, persistence, mute, LED, power or USB reset.
    _need(
        type(route) is tuple
        and len(route) == 2
        and all(type(n) is int for n in route)
        and route in (_REF, (6, 2), (6, 3))
        and status.REGISTERS[_RIGHT] == (35, 19, "2B")
    )
    time.sleep(0.125)
    _need(dev.ctrl_transfer(0x40, 0, 19, 35, bytes(route), timeout=350) == 2)


def _restore(dev, trial):
    # A lost reply does not imply that the board didn't apply the change.
    # Never undo a competing operator's route or reopen a removed device.
    cause = None
    for _ in range(3):
        try:
            actual = _read(dev, _RIGHT)
            if actual not in (_REF, trial):
                raise UnverifiedRestore("hf110_other_route")
            if actual == trial:
                _write(dev, _REF)
            _confirm(dev, _REF)
            _need(_read(dev, _RIGHT) == _REF)
            return
        except UnverifiedRestore:
            raise
        except Exception as exc:
            cause = exc
    raise UnverifiedRestore("hf110_unverified") from cause


@contextmanager
def _route(dev, profile, guard):
    _need(type(profile) is str and profile in _PROFILES)
    trial = _PROFILES[profile]
    _need(guard() is True)
    _confirm(dev, _REF)
    _unmuted(dev)
    _need(_read(dev, _RIGHT) == _REF)
    _need(guard() is True)
    changed = trial != _REF
    try:
        if changed:
            _write(dev, trial)
        _confirm(dev, trial)
        _unmuted(dev)
        _need(guard() is True)
        yield trial
        _confirm(dev, trial)
        _unmuted(dev)
        _need(guard() is True)
    finally:
        if changed:
            _restore(dev, trial)


def _capture(watch, payload, previous, uptime):
    # A private measurement can be unavailable for an otherwise healthy
    # room. Check the capture service independently of any such omission.
    active = {}
    for tag, raw in watch.fields(payload, watch._PC2_SNAPSHOT):
        if tag != 3:
            continue
        name, metrics = watch.room_metrics_from_fields(watch.microphone_fields(raw))
        frames, age = metrics["frames"], metrics["age_ms"]
        _need(
            name in _ROOMS
            and name not in active
            and metrics["state"] == 2
            and metrics["stale"] is False
            and metrics["bad"] is False
            and type(age) is int
            and 0 <= age < 2000
            and type(frames) is int
            and frames > 0
        )
        faults = metrics["signal_faults"]
        stamp = (
            metrics["recoveries"],
            metrics["failed"],
            faults["clipping"],
            faults["frozen"],
        )
        _need(all(type(x) is int and 0 <= x < 2**64 for x in stamp))
        since = uptime
        if previous is not None:
            old, seen, before = previous[name]
            _need(frames >= old and before == stamp)
            if frames == old:
                _need(0 <= uptime - seen < 1000)
                since = seen
        active[name] = (frames, since, stamp)
    _need(active.keys() == _ROOMS)
    return active


_UNAVAILABLE = object()


class _Continuity:
    """Count missing optional observations strictly within a closed block.

    A missing snapshot is never an authorization or a measured sample.
    Require the very same closed block on its return. Discard the trial
    if the absence could have crossed a boundary, even during settling.
    """

    def __init__(self):
        self.last = None
        self.stamp = None
        self.previous = None
        self.pending = 0
        self.total = 0

    def record(self, block, uptime, now):
        _need(
            type(uptime) is int
            and 0 < uptime < 2**64
            and type(now) in (int, float)
            and 0 <= now < 2**64
            and math.isfinite(now)
        )
        if self.previous is not None:
            _need(uptime >= self.previous[0] and now >= self.previous[1])
        self.previous = (uptime, now)
        if block is None or self.pending:
            _need(self.last is not None)
            old, tick = self.stamp
            _need(0 <= uptime - old <= 12000 and 0 <= now - tick <= 12)
            if block is None:
                self.pending += 1
                self.total += 1
                _need(self.pending <= 10 and self.total <= 30)
                return
            _need(self.last == block)
        self.pending = 0
        self.last = block.copy()
        self.stamp = (uptime, now)


def _probe(watch, audio, room, gaps=None, continuity=None):
    _need(type(room) is str and room in _ROOMS)
    health = audio.unary_unary("/nexa.v1.AudioService/GetHealth")
    microphones = audio.unary_unary("/nexa.v1.AudioService/GetMicrophones")
    previous = None
    capture = None

    def sample():
        nonlocal previous, capture
        msg = health(b"", timeout=1, wait_for_ready=False)
        uptime, state, counts, _ = watch.service_info(
            watch.fields(msg), b"nexa-audiod", _HEALTH
        )
        _need(
            type(state) is int
            and state == 1
            and type(uptime) is int
            and 0 < uptime < 2**64
            and type(counts) is dict
            and counts.keys() == set(_HEALTH)
            and all(type(x) is int and 0 <= x < 2**64 for x in counts.values())
        )
        if previous is not None:
            _need(uptime >= previous[0] and counts == previous[1])
        capture = _capture(
            watch, microphones(b"", timeout=1, wait_for_ready=False), capture, uptime
        )
        rows = watch.coverage_snapshot(audio, raw_pairs=True)
        _need(rows.keys() == _ROOMS)
        within = (
            type(continuity) is _Continuity
            and previous is not None
            and type(gaps) is dict
            and gaps.keys() == _ROOMS - {room}
        )
        _need(rows[room] is not None or within)
        for name, data in rows.items():
            if data is None:
                if name == room:
                    _need(within)
                    continue
                # Only while observing. A control room's optional closed
                # block cannot stand in for signal health, or vice versa.
                _need(
                    gaps is not None
                    and name in gaps
                    and name != room
                    and previous is not None
                )
                gaps[name] += 1
            else:
                _need(bool(data))
                monitor.check(watch, data, True)
        if within:
            continuity.record(rows[room], uptime, time.monotonic())
        previous = (uptime, counts.copy())
        return _UNAVAILABLE if rows[room] is None else rows[room]

    return sample


def _observe(
    dev, route, watch, fetch, guard, count, now=time.monotonic, wait=time.sleep
):
    # Discard the block containing the transition and one more for settling.
    # Keep strictly complete HF12 windows. No transcript or audio requests.
    def boundary(left, minimum):
        start = now()
        for i in range(66):
            wait(1.0)
            _need(guard() is True)
            if i % 10 == 0:
                _need(
                    _read(dev, _RIGHT) == route
                    and _read(dev, "AUDIO_MGR_OP_L") == (8, 0)
                )
            # Hardware mute is sampled, not latched. Check at every poll.
            _unmuted(dev)
            current = fetch()
            elapsed = now() - start
            _need(math.isfinite(elapsed) and 0 <= elapsed)
            if elapsed > 65:
                break
            if current is _UNAVAILABLE:
                # A missing private block must not stop capture, freshness,
                # consent or mute checks, or reset either timing budget.
                continue
            if current != left:
                _unmuted(dev)
                _need(guard() is True)
                _need(elapsed >= minimum)
                return current, monitor.delta(watch, left, current, True)
        raise ValueError("hf110_timeout")

    first = fetch()
    _need(first is not _UNAVAILABLE)
    left, _ = boundary(first, 0)
    left, _ = boundary(left, 56)
    totals = {}
    for _ in range(count):
        left, delta = boundary(left, 56)
        # Also enforced by monitor.delta with the full HF12 wire contract.
        _need(delta["measured_frames"] == delta["paired_frames"] == 750)
        for k in (
            "measured_frames",
            "paired_frames",
            *("raw_" + x for x in watch._RAW_PAIRS),
        ):
            _need(type(delta[k]) is int and 0 <= delta[k] <= 3000)
            totals[k] = totals.get(k, 0) + delta[k]
    _need(totals["measured_frames"] == totals["paired_frames"] == count * 750)
    return totals


def measure(watch, audio, rooms, room, profile, blocks, guard, *, bracketed=False):
    return _measure(watch, audio, rooms, room, profile, blocks, guard, bracketed, None)


def _measure(watch, audio, rooms, room, profile, blocks, guard, bracketed, samples):
    _need(type(bracketed) is bool and (not bracketed or blocks == 2))
    _need(type(blocks) is int and blocks in (2, 10, 20))
    _need(
        type(room) is str
        and room in _ROOMS
        and type(profile) is str
        and profile in _PROFILES
    )
    gaps = {}
    continuity = _Continuity() if bracketed else None
    fetch = (
        _probe(watch, audio, room, gaps, continuity)
        if bracketed
        else _probe(watch, audio, room, gaps)
    )

    def check():
        _need(guard() is True)
        fetch()
        return True

    check()
    with device(rooms, room) as dev:
        with _route(dev, profile, check) as route:
            gaps.update(dict.fromkeys(_ROOMS - {room}, 0))
            poll = fetch if samples is None else _timed(fetch, samples)
            counts = _observe(dev, route, watch, poll, guard, blocks)
            if bracketed:
                _need(continuity.last is not None and continuity.pending == 0)
            missing = gaps.copy()
            gaps.clear()
        _confirm(dev, _REF)
        _unmuted(dev)
        check()
    result = dict(
        schema="xvf-right-hf110-v5" if bracketed else "xvf-right-hf110-v4",
        other_room_unavailable_polls=sum(missing.values()),
        room=room,
        profile=profile,
        blocks=blocks,
        counts=counts,
        reference_confirmed=True,
        trial_route_written=profile != "reference",
        recognized_speech_measured=False,
    )
    if bracketed:
        result["target_bracketed_polls"] = continuity.total
    return result


# HF483 measures the existing HF110 polls, never the preflight, route or
# restoration checks. The opening and exit stamps include those checks in
# the drift test. No clock validation is run inside the device context.
_SECOND = 1_000_000_000
_MARGIN = 100_000_000
_MAX_BRACKET = 4 * _SECOND


def _stamp():
    try:
        return time.monotonic_ns(), time.time_ns(), time.monotonic_ns()
    except (OSError, OverflowError):
        # After entry, defer a clock error until HF110 has restored the route.
        return None


def _timed(fetch, samples):
    def poll():
        before = _stamp()
        block = fetch()
        after = _stamp()
        n = None if block is _UNAVAILABLE else block["measured_frames"]
        samples.append((before, after, n))
        return block

    return poll


def _require_clock(ok):
    if not ok:
        raise ValueError("hf483_invalid")


def _check_stamps(stamps):
    # Bound the whole range of plausible realtime-minus-monotonic offsets,
    # including read latency. Checking adjacent steps alone misses slow slew.
    # This bounds variation in their relative offset, with no absolute reference.
    low, high = 1 << 64, -(1 << 64)
    prev_mono = prev_wall = 0
    for stamp in stamps:
        _require_clock(stamp is not None and all(type(v) is int for v in stamp))
        a, wall, b = stamp
        _require_clock(
            prev_mono <= a <= b < 1 << 64 and prev_wall <= wall < 1 << 64 and wall > 0
        )
        low = min(low, wall - b)
        high = max(high, wall - a)
        _require_clock(high - low <= _MARGIN)
        prev_mono, prev_wall = b, wall


def _bounds(opened, samples, closed, missing):
    _check_stamps([opened, *(stamp for a, b, _ in samples for stamp in (a, b)), closed])
    edges = []
    last = left = previous_end = None
    polls = gaps = 0
    pending = False
    for before, after, n in samples:
        if previous_end is not None:
            _require_clock(before[0] - previous_end >= _SECOND)
        previous_end = after[2]
        polls += 1
        if n is None:
            gaps += 1
            pending = True
            continue
        if n != last:
            # A missing poll may only be followed by the previous block.
            # B0 is the initial observation; its closure is not dated.
            _require_clock(not pending and (last is None or n - last == monitor.FRAMES))
            lo = before if last is None else left
            _require_clock(
                after[2] - lo[0] <= _MAX_BRACKET and after[1] - lo[1] <= _MAX_BRACKET
            )
            edges.append(
                dict(
                    index=len(edges),
                    polls=polls,
                    unavailable_polls=gaps,
                    before=dict(monotonic_ns=lo[0], time_ns=lo[1]),
                    after=dict(monotonic_ns=after[2], time_ns=after[1]),
                )
            )
            polls = gaps = 0
        last, left, pending = n, before, False
    _require_clock(
        len(edges) == 5
        and polls == 0
        and sum(e["unavailable_polls"] for e in edges) == missing
    )

    def inside(a, b):
        start = {k: v + _MARGIN for k, v in edges[a]["after"].items()}
        end = {k: v - _MARGIN for k, v in edges[b]["before"].items()}
        _require_clock(all(start[k] < end[k] for k in start))
        return dict(start=start, end=end)

    return dict(
        schema="xvf-hf483-v1",
        margin_ns=_MARGIN,
        edges=edges,
        interior=inside(2, 4),
        blocks=[inside(2, 3), inside(3, 4)],
    )


def measure_blocks(watch, audio, rooms, room, profile, guard):
    """HF483. Return an unchanged two-block v5 result and local poll bounds.

    B0 brackets the baseline fetch only. B1..B4 bracket each change from
    before the last old fetch through after the first new one (at most 4 s).
    B1 discards transition, B2 settling. The half-open interior starts after
    B2 and ends before B4. Individual interiors also exclude uncertain B3.
    Both clocks are inset 100 ms at each end for the allowed change in
    relative offset. No external clock checks absolute accuracy. NTP slew
    shared by both clocks or a transient jump between reads can go unseen.

    These are observations of closed counters. Gaps can span unmeasured
    frames, and signal processing or review can postdate the source audio.
    A later report timestamp alone never locates a clip. An authorized join
    needs independent bounds for its entire source interval on the same
    clock, including any queuing, processing and timestamp rounding error.
    The 100 ms allowance covers relative drift only. For example, if counter
    publication can lag the source by up to D, also pull the upper source
    bound back by D. Without such bounds, source overlap is inconclusive.
    """
    opened = _stamp()
    _check_stamps([opened])  # Do not start a trial on a broken clock.
    samples = []
    result = _measure(watch, audio, rooms, room, profile, 2, guard, True, samples)
    closed = _stamp()
    clock = _bounds(opened, samples, closed, result["target_bracketed_polls"])
    return dict(result=result, clock=clock)
