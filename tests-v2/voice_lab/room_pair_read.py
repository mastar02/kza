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


class _Blocks:
    def __init__(self):
        self.prior = None
        self.start = None
        self.totals = Counter()

    def observe(self, watch, level, block):
        if block is None:
            self.totals["missing"] += 1
            return
        monitor.check(watch, block, True)
        poll = voice._poll(*level)
        if self.prior is not None:
            old, before = self.prior
            gap = poll.frames - before
            study._require(gap > 0)
            if old != block:
                delta = monitor.delta(watch, old, block, True)
                self._changed(watch, poll, gap, delta)
        self.prior = block.copy(), poll.frames

    def _changed(self, watch, current, gap, delta):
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
        if max(left, gap) > MAX_EDGE or abs(span - monitor.FRAMES) > MAX_EDGE + 1:
            self.totals["skipped"] += 1
            return
        self.totals.update(
            accepted=1, voice=sum(cells[::2]), observed=seen, bracket=left + gap
        )
        for k in watch._RAW_PAIRS:
            self.totals[k] += delta["raw_" + k]

    def report(self, watch):
        keys = (*_FIELDS, *watch._RAW_PAIRS)
        c = self.totals
        accepted = c["accepted"]
        study._require(
            len(watch._RAW_PAIRS) == 16
            and len(set(keys)) == 22
            and set(c) <= set(keys)
            and all(type(v) is int and v >= 0 for v in c.values())
            and c["missing"] <= voice.POLLS // STRIDE
            and c["skipped"] + accepted <= 2
            and c["bracket"] <= 2 * MAX_EDGE * accepted
            and c["voice"]
            <= c["observed"]
            <= (monitor.FRAMES + MAX_EDGE + 2) * accepted
            and all(c[k] <= 4 * monitor.FRAMES * accepted for k in watch._RAW_PAIRS)
        )
        return {k: c[k] for k in keys}

    def clear(self):
        self.prior = self.start = None
        self.totals.clear()


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Return only aggregates for all four rooms, or fail without a report."""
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
        n += 1
        if (n - 1) % STRIDE:
            return
        study._require(allowed() is True)
        rows = watch.coverage_snapshot(channel, raw_pairs=True)
        study._require(
            allowed() is True and type(rows) is dict and rows.keys() == blocks.keys()
        )
        for r, b in blocks.items():
            b.observe(watch, levels[r], rows[r])

    try:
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
