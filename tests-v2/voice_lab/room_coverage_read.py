"""HF216/HF217. Compare availability of successive private projections, without PCM.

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

from asyncio import CancelledError
from builtins import BaseExceptionGroup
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
        self.brackets = dict(n=0, with_gap=0)
        self.pc2_progress = {
            group: dict(same=0, advanced=0, decreased=0)
            for group in ("successive", "after_missing")
        }
        self.anchor = None
        self.absent = False
        self.window = []
        self.previous = None
        self.gap = False

    def public(self, level):
        self.alignment.add(*level)
        if self.window and level[0] - self.previous > 1:
            self.gap = True
        self.previous = level[0]
        # This poll follows the closing RPC. Waiting for it covers delays
        # at either edge without taking an extra sample or counting a gap
        # between brackets. No per-bracket activity, even for singletons.
        if len(self.window) == 5:
            self.brackets["n"] += 1
            self.brackets["with_gap"] += int(self.gap)
            self.window.clear()
            self.gap = False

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

    def private(self, watch, block, mode, center):
        study._require(len(self.window) < 5)
        n = None
        if block is not None:
            # watch.coverage_snapshot already checked the exact negotiated
            # wire and counts. Require PC2 to share the HF comparison domain
            # of _floor_counts (six hours at 12.5 frames/s, upper exclusive).
            study._require(type(block) is dict)
            if mode == "hf12":
                monitor.check(watch, block, True)
            n = block.get("measured_frames")
            study._require(
                type(n) is int and 0 < n < 270_000 and n % monitor.FRAMES == 0
            )
        self.probes[mode]["missing" if n is None else "present"] += 1
        if mode == "pc2":
            self._progress(n)
        self.window.append(n)
        if len(self.window) == 5:
            self.batches[center][_status(*self.window)] += 1

    def report(self):
        study._require(not self.window and self.brackets["n"] == 96)
        counters = self.alignment.report()
        return dict(
            public={k: counters[k] for k in _PUBLIC},
            probes=self.probes,
            pc2_progress=self.pc2_progress,
            batches=self.batches,
            brackets=self.brackets,
        )


def _closed_failure(error):
    """Keep control flow, never the origin's messages, chains or nested traces."""
    # Charge the root, every child and repeated references to a shared
    # subtree against one budget. This bounds both work and stack depth.
    try:
        return _copy_failure(error, iter(range(32)))
    except BaseException:
        # Exhaustion or a failed attribute lookup must not expose a second
        # traceback chained to the private interrupted operation.
        return BaseException("room_energy_interrupted")


def _copy_failure(error, budget):
    top_level = next(budget) == 0
    if isinstance(error, ValueError):
        return ValueError("room_energy_invalid")
    if isinstance(error, OSError):
        return OSError("room_energy_transport")
    if isinstance(error, Exception):
        return RuntimeError("room_energy_unavailable")
    if isinstance(error, BaseExceptionGroup):
        return BaseExceptionGroup(
            "room_energy_interrupted",
            [_copy_failure(child, budget) for child in error.exceptions],
        )

    if isinstance(error, SystemExit):
        if error.code is not None and type(error.code) is not int:
            return SystemExit(1)
        clean = SystemExit() if error.code is None else SystemExit(error.code)
    elif isinstance(error, CancelledError):
        clean = CancelledError()
    elif isinstance(error, KeyboardInterrupt):
        clean = KeyboardInterrupt()
    elif isinstance(error, GeneratorExit):
        clean = GeneratorExit()
    else:
        return BaseException("room_energy_interrupted")

    # Preserve a plain top-level interrupt by identity, as before. Never
    # rewrite shared group members or walk into a caller's exception chain.
    if (
        top_level
        and type(error) is type(clean)
        and error.__cause__ is error.__context__ is None
        and not vars(error)
        and all(type(arg) is int for arg in error.args)
        and error.args == clean.args
    ):
        return error.with_traceback(None)
    return clean


def measure(watch, channel, allowed, *, now=time.monotonic_ns, wait=time.sleep):
    """Return per-room counters. Missing all rooms aborts the run.

    probes counts every private poll. batches partitions each center's
    comparisons. brackets counts all groups of five, even excluded ones.
    with_gap counts groups containing a public frame jump (>1) between
    the poll before their first RPC and the first poll after their last.
    public covers the full run, including gaps between groups. pc2_progress
    compares visible anchors separately across and outside PC2 gaps.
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
            state.private(watch, rows[room], mode, center)

    try:
        study._collect(watch, channel, allowed, now, wait, voice=True, accept=accept)
        study._require(count == voice.POLLS)
        result = {r: state.report() for r, state in rooms.items()}
        study._require(allowed() is True)
        return result
    except BaseException as stop:
        failure = _closed_failure(stop)
    finally:
        del result, accept, now, wait
        watch = channel = allowed = None
        rooms.clear()
    try:
        raise failure from None
    finally:
        # Even outside our handler Python may link the caller's active
        # exception at raise time. "from None" only hides it when displayed.
        failure.__context__ = None
        del failure
