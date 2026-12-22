"""HF216. Compare availability of successive private projections, without PCM.

Same public checks, private RPC budget and per-call permission checks as
room_pair_read. Replace its 480 HF12 polls with 96 five-probe brackets:
HF12, PC2, rotating HF center, PC2, HF12. A missing PC2 excludes that
comparison. Different visible block positions count as a transition. With
matching positions, only two equally available HF12 bookends permit a
comparison against the center. A center of HF12 is the repeat control.

No subscription, interval totals, individual readings, clock or text leave
this module. The caller must guard one process, capture epoch, config and
continuous permission for all projections up to publication of the result.

PC2 shares the closed meter but requires no channel-floor extension. Its
measured_frames is a block position, not an identity. Even a matched bracket
is sequential: absence can reflect a busy reader or an ineligible view, and
does not prove that a projection failed. Never infer a command from a VAD bit.
"""

import time

import room_energy as meter
import room_energy_read as study
import room_voice_level as voice
from room_pair_read import STRIDE
import xvf_monitor as monitor

_FLAGS = dict(
    pc2="starts",
    hf4="floor",
    hf5="peer_voice",
    hf6="early_voice",
    hf9="soft",
    hf10="soft_voice",
    hf12="raw_pairs",
    hf16="mixed_voice",
    hf18="voice_pairs",
    hf20="reset_pairs",
)
_CENTERS = tuple(_FLAGS)[1:]
_STATUS = (
    "missing_anchor",
    "transition",
    "intermittent_hf12",
    "both",
    "hf12_only",
    "center_only",
    "neither",
)
_PUBLIC = ("span_frames", "observations", "voice_observations", "gaps", "gap_frames")


def _status(first, left, center, right, last):
    if left is None or right is None:
        return "missing_anchor"
    if any(n is not None and n != left for n in (first, center, right, last)):
        return "transition"
    if (first is None) != (last is None):
        return "intermittent_hf12"
    if first is not None:
        return "both" if center is not None else "hf12_only"
    return "center_only" if center is not None else "neither"


class _Room:
    def __init__(self):
        self.alignment = voice.Alignment()
        self.probes = {m: dict(present=0, missing=0) for m in _FLAGS}
        self.batches = {m: dict.fromkeys(_STATUS, 0) for m in _CENTERS}
        self.brackets = {
            m: dict(n=0, with_gap=0, observed=0, voice=0)
            for m in ("both", "one", "none")
        }
        self.pc2_progress = {
            group: dict(same=0, advanced=0, decreased=0)
            for group in ("successive", "after_missing")
        }
        self.anchor = None
        self.absent = False
        self.window = []
        self.previous = self.start = None
        self.gap = False

    def public(self, level):
        self.alignment.add(*level)
        if self.window and level[0] - self.previous > 1:
            self.gap = True
        self.previous = level[0]

    def _progress(self, n):
        # An advance across two visible polls need not be a single block.
        # A decrease is not proof of a reset. Do not publish positions.
        if n is None:
            self.absent = True
            return
        if self.anchor is not None:
            outcome = "same"
            if n != self.anchor:
                outcome = "advanced" if n > self.anchor else "decreased"
            key = "after_missing" if self.absent else "successive"
            self.pc2_progress[key][outcome] += 1
        self.anchor, self.absent = n, False

    def private(self, watch, level, block, mode, center):
        n = None
        if block is not None:
            if mode == "hf12":
                monitor.check(watch, block, True)
            study._require(type(block) is dict)
            n = block.get("measured_frames")
            study._require(
                type(n) is int and 0 < n < 270000 and n % monitor.FRAMES == 0
            )
        self.probes[mode]["missing" if n is None else "present"] += 1
        if mode == "pc2":
            self._progress(n)
        # Keep only five optional positions. The two public counter polls
        # just before the bookend RPCs describe their intervening public flow.
        if not self.window:
            self.start = voice._poll(*level).cells
        self.window.append(n)
        if len(self.window) == 5:
            self.batches[center][_status(*self.window)] += 1
            present = int(self.window[0] is not None) + int(n is not None)
            bracket = self.brackets[("none", "one", "both")[present]]
            last = voice._poll(*level).cells
            bracket["n"] += 1
            bracket["with_gap"] += int(self.gap)
            bracket["observed"] += sum(last) - sum(self.start)
            bracket["voice"] += sum(last[::2]) - sum(self.start[::2])
            self.window.clear()
            self.start = None
            self.gap = False

    def report(self):
        study._require(not self.window and self.start is None)
        counters = self.alignment.report()
        return dict(
            public={k: counters[k] for k in _PUBLIC},
            probes=self.probes,
            pc2_progress=self.pc2_progress,
            batches=self.batches,
            brackets=self.brackets,
        )


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Return per-room counters. Missing all rooms aborts the run.

    probes counts every private poll. batches partitions each center's
    comparisons. brackets groups public deltas by how many HF12 endpoints
    were present, even for excluded comparisons. pc2_progress compares
    successive visible anchors separately across and outside PC2 gaps.
    """
    study._require(
        voice.POLLS == 2400
        and voice.INTERVAL_MS == 55
        and STRIDE == 5
        and monitor.FRAMES == 750
    )
    rooms = {r: _Room() for r in meter.ROOMS}
    count = 0
    result = None

    def accept(levels):
        nonlocal count
        for room, state in rooms.items():
            state.public(levels[room])
        probe, skip = divmod(count, STRIDE)
        count += 1
        if skip:
            return
        batch, index = divmod(probe, 5)
        center = _CENTERS[batch % len(_CENTERS)]
        mode = ("hf12", "pc2", center, "pc2", "hf12")[index]
        study._require(allowed() is True)
        rows = watch.coverage_snapshot(channel, **{_FLAGS[mode]: True})
        study._require(
            allowed() is True
            and type(rows) is dict
            and rows.keys() == rooms.keys()
            and any(row is not None for row in rows.values())
        )
        for room, state in rooms.items():
            state.private(watch, levels[room], rows[room], mode, center)

    try:
        study._collect(watch, channel, allowed, now, wait, voice=True, accept=accept)
        study._require(count == voice.POLLS)
        result = {r: state.report() for r, state in rooms.items()}
        study._require(allowed() is True)
        return result
    except ValueError:
        failure = ValueError("room_energy_invalid")
    except OSError:
        failure = OSError("room_energy_transport")
    except Exception:
        failure = RuntimeError("room_energy_unavailable")
    finally:
        del result, accept
        rooms.clear()
    raise failure
