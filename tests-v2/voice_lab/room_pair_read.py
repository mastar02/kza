"""HF172. Compare public VAD counters with bounded private two-channel totals.

In-process diagnostics only. Permission must cover both readers and the same
capture session throughout. The probes are separate RPCs. Their boundaries
are not sample accurate. Do not interpret a level as speech or a command.
"""

from collections import Counter
import time

import room_energy as meter
import room_energy_read as study
import room_voice_level as voice
import xvf_monitor as monitor

STRIDE = 5
MAX_EDGE = 6
_FIELDS = ("accepted", "skipped", "missing", "observed", "voice", "bracket")
# Fixed HF12 wire order. The decoder cannot supply arbitrary report keys.
_RAW = (
    "live_zero",
    "live_unit",
    "peer_zero",
    "peer_unit",
    "both_floor",
    "mismatch",
    "live_varying",
    "live_raised",
    "live_strong",
    "peer_varying",
    "peer_raised",
    "peer_strong",
    "during_floor_varying",
    "during_floor_raised",
    "during_floor_strong",
    "during_zero_varying",
)


def _fields(watch):
    names = getattr(watch, "_RAW_PAIRS", None)
    study._require(
        type(names) is tuple and all(type(k) is str for k in names) and names == _RAW
    )


class _Blocks:
    def __init__(self):
        self.prior = None
        self.start = None
        self.pending = None
        self.totals = Counter()

    def observe(self, watch, level, block):
        study._require(self.pending is None)
        if block is None:
            self.totals["missing"] += 1
            return
        monitor.check(watch, block, True)
        frames = level[0]  # Already validated by Alignment.add.
        if self.prior is not None:
            old, before = self.prior
            study._require(frames > before)
            if old != block:
                # The transition could be anywhere from the public poll before
                # the last nonmissing private read through the next public poll.
                self.pending = before, monitor.delta(watch, old, block, True)
        self.prior = block.copy(), frames

    def after(self, level):
        if self.pending is None:
            return
        before, delta = self.pending
        self.pending = None
        current = voice._poll(*level)
        gap = current.frames - before
        # The first transition bounds a starting edge. An already closed
        # block at startup can never contribute to this measurement.
        edge = self.start
        self.start = current, gap
        if edge is None:
            return
        previous, left = edge
        cells = [b - a for a, b in zip(previous.cells, current.cells, strict=True)]
        seen = sum(cells)
        span = current.frames - previous.frames
        study._require(min(cells) >= 0 and abs(span - seen) <= 1)
        # Both samples are right endpoints. A late opening shortens the span
        # by up to left, a late closing lengthens it by up to gap. Allow one
        # frame of public counter skew in either direction.
        if (
            max(left, gap) > MAX_EDGE
            or not monitor.FRAMES - left - 1 <= span <= monitor.FRAMES + gap + 1
        ):
            self.totals["skipped"] += 1
            return
        self.totals.update(
            accepted=1, voice=sum(cells[::2]), observed=seen, bracket=left + gap
        )
        for k in _RAW:
            self.totals[k] += delta["raw_" + k]

    def report(self, watch):
        _fields(watch)
        keys = (*_FIELDS, *_RAW)
        c = self.totals
        accepted = c["accepted"]
        study._require(
            self.pending is None
            and set(c) <= set(keys)
            and all(type(v) is int and v >= 0 for v in c.values())
            and c["missing"] <= voice.POLLS // STRIDE
            and c["skipped"] + accepted <= 2
            and c["bracket"] <= 2 * MAX_EDGE * accepted
            and c["voice"]
            <= c["observed"]
            <= (monitor.FRAMES + MAX_EDGE + 2) * accepted
            and all(c[k] <= 4 * monitor.FRAMES * accepted for k in _RAW)
        )
        return {k: c[k] for k in keys}

    def clear(self):
        self.prior = self.start = self.pending = None
        self.totals.clear()


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Return only aggregates for all four rooms, or fail without a report.

    No session ID links the RPCs. The caller's allowed() must check the same
    process epoch and permission revision throughout, including at publication.
    """
    study._require(
        voice.POLLS == 2400 and voice.INTERVAL_MS == 55 and monitor.FRAMES == 750
    )
    aligned = {r: voice.Alignment() for r in meter.ROOMS}
    blocks = {r: _Blocks() for r in meter.ROOMS}
    result = None
    n = 0

    def accept(levels):
        nonlocal n
        for r, v in aligned.items():
            v.add(*levels[r])
            blocks[r].after(levels[r])
        n += 1
        if (n - 1) % STRIDE:
            return
        study._require(allowed() is True)
        rows = watch.coverage_snapshot(channel, raw_pairs=True)
        study._require(
            allowed() is True
            and type(rows) is dict
            and rows.keys() == blocks.keys()
            and any(row is not None for row in rows.values())
        )
        for r, b in blocks.items():
            b.observe(watch, levels[r], rows[r])

    try:
        _fields(watch)
        study._collect(watch, channel, allowed, now, wait, voice=True, accept=accept)
        study._require(n == voice.POLLS)
        result = dict(
            levels={r: v.report() for r, v in aligned.items()},
            pairs={r: b.report(watch) for r, b in blocks.items()},
        )
        study._require(allowed() is True)
        return result
    except ValueError:
        failure = ValueError("room_energy_invalid")
    except OSError:
        failure = OSError("room_energy_transport")
    except Exception:
        failure = RuntimeError("room_energy_unavailable")
    finally:
        # The last permission check can revoke an already computed report.
        # Drop it even from locals reachable through an exception traceback.
        del result
        for v in aligned.values():
            v.abort()
        for b in blocks.values():
            b.clear()
        aligned.clear()
        blocks.clear()
        del accept
    raise failure
