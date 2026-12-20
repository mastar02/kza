"""HF145-A. Align one room's last RMS to its delayed guard observation.

The caller enforces the polling interval and one continuously healthy capture
owner. Runs are consecutive processed frames. A discard before frame counting
can break acoustic continuity without a visible jump, so physical continuity
also requires separate xrun and ring checks. RMS precedes echo masking and the
guard VAD bit follows it. These statistics establish neither a room floor nor
an utterance, intent or authorization.
"""

from bisect import bisect_right
import math
from struct import Struct
from typing import NamedTuple

POLLS = 2400
INTERVAL_MS = 55
THRESHOLDS = (36, 72, 159, 197, 328)
GUARD = (
    "normal strict cooldown strict_blocked cooldown_blocked "
    "strict_blocked_voice cooldown_blocked_voice normal_voice strict_voice cooldown_voice"
).split()
_MAX = (1 << 64) - 1
_F32 = Struct("<f")
_VOICES = ("voice", *(f"voice_ge{t}" for t in THRESHOLDS))
FIELDS = (
    "polls",
    "span_frames",
    "observations",
    "voice_observations",
    "blocked",
    "blocked_voice",
    "duplicates",
    "duplicate_flushes",
    "gaps",
    "gap_frames",
    "aligned",
    "aligned_voice",
    "unconfirmed",
    *(f"level_ge{t}" for t in THRESHOLDS),
    *_VOICES[1:],
    *(f"{name}_windows_{size}" for name in _VOICES for size in (3, 10)),
)


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError("alignment")


class _Poll(NamedTuple):
    frames: int
    rms: bytes
    band: int
    cells: tuple[int, ...]


def _poll(frames, rms, guard):
    _require(type(frames) is int and 0 < frames < _MAX)
    _require(type(rms) is float and math.isfinite(rms) and 0 <= rms <= 1)
    wire = _F32.pack(rms)
    # frame_rms takes the square root of a sum of squares. Even silence
    # produces positive zero, which compares equal to the invalid -0.0.
    _require(_F32.unpack(wire)[0] == rms and math.copysign(1.0, rms) > 0)
    _require(
        type(guard) is dict
        and len(guard) == len(GUARD)
        and all(type(k) is str and k in GUARD for k in guard)
        and all(type(n) is int and 0 <= n < _MAX for n in guard.values())
    )

    # Disjoint cells, alternating voice and nonvoice. Only strict/cooldown
    # can be blocked. Monotonic cells also check the intersections in deltas.
    cells = [guard["normal_voice"], guard["normal"] - guard["normal_voice"]]
    blocked = []
    for state in ("strict", "cooldown"):
        b = guard[state + "_blocked"]
        joint = guard[state + "_blocked_voice"]
        v = guard[state + "_voice"] - joint
        cells.extend((v, guard[state] - b - v))
        blocked.extend((joint, b - joint))
    cells.extend(blocked)
    _require(min(cells) >= 0 and 0 < sum(cells) <= frames)
    return _Poll(frames, wire, bisect_right(THRESHOLDS, rms * 32768), tuple(cells))


def _advance(states, step, observations, blocked):
    # MicrophoneFrames::capture records its predecessor atomically with
    # the new RMS. guard_blocked may flush the current observation early.
    # Drop can flush it unblocked, but the same owner cannot advance again.
    if not step and not observations:
        return states
    possible = set()
    for state in states:
        if state == "closed":
            continue
        available = step + int(state == "pending")
        if step and observations == available - 1:
            possible.add("pending")
        if observations == available:
            if blocked:
                possible.add("early")
            if observations > blocked:
                possible.add("closed")
    _require(bool(possible))
    return possible


class Alignment:
    """Hold a single poll and at most one provisional (band, VAD) pair.

    span_frames and guard totals are deltas from the first poll. Duplicates
    include same-frame flushes. gap_frames sums whole advances larger than
    one. Only confirmed pairs contribute to levels and sliding windows.
    unconfirmed counts a final provisional pair only if another frame
    from the same owner could still have confirmed it.
    """

    __slots__ = ("_last", "_states", "_pending", "_runs", "_counts")

    def __init__(self) -> None:
        self._last = None
        self._states = set()
        self._pending = None
        self._runs = [0] * len(_VOICES)
        self._counts = dict.fromkeys(FIELDS, 0)

    def _confirm(self, band, voice):
        counts = self._counts
        counts["aligned"] += 1
        counts["aligned_voice"] += voice
        for i, name in enumerate(_VOICES):
            hit = voice and i <= band
            if i and i <= band:
                counts[f"level_ge{THRESHOLDS[i - 1]}"] += 1
                counts[name] += voice
            length = min(10, self._runs[i] + 1) if hit else 0
            self._runs[i] = length
            for size in (3, 10):
                counts[f"{name}_windows_{size}"] += int(length >= size)

    def add(self, frames: int, rms: float, guard: dict[str, int]) -> None:
        counts = self._counts
        _require("polls" in counts and counts["polls"] < POLLS)
        new = _poll(frames, rms, guard)
        old = self._last
        if old is None:
            # Previous capture owners may have retired before observing a
            # frame. The absolute frame/guard offset need not be one.
            seen = sum(new.cells)
            denied = sum(new.cells[-4:])
            if seen < frames:
                self._states.add("pending")
            if denied:
                self._states.add("early")
            if seen > denied:
                self._states.add("closed")
        else:
            step = frames - old.frames
            _require(0 <= step <= 12 and (step != 0 or new.rms == old.rms))
            delta = tuple(a - b for a, b in zip(new.cells, old.cells, strict=True))
            _require(min(delta) >= 0)
            seen, voice = sum(delta), sum(delta[::2])
            denied = sum(delta[-4:])
            self._states = _advance(self._states, step, seen, denied)

            counts["span_frames"] += step
            counts["observations"] += seen
            counts["voice_observations"] += voice
            counts["blocked"] += denied
            counts["blocked_voice"] += sum(delta[-4::2])
            if not step:
                counts["duplicates"] += 1
                counts["duplicate_flushes"] += seen
            else:
                # A -> B is ambiguous until a later frame rules out Drop
                # at B. Identical polls or a flush at B cannot confirm A.
                if self._pending is not None:
                    self._confirm(*self._pending)
                if step == 1 and seen == 1 and denied == 0:
                    self._pending = (old.band, voice)
                else:
                    self._pending = None
                    self._runs = [0] * len(_VOICES)
                    if step > 1:
                        counts["gaps"] += 1
                        counts["gap_frames"] += step
            # A forced Drop rules out any successor to the current frame.
            # An advance to that frame can still confirm the preceding pair.
            if self._states == {"closed"}:
                self._pending = None
        counts["polls"] += 1
        if counts["polls"] == POLLS:
            counts["unconfirmed"] = int(self._pending is not None)
            self._release()
        else:
            self._last = new

    def _release(self) -> None:
        self._last = self._pending = None
        self._states.clear()
        self._runs.clear()

    def abort(self) -> None:
        """Discard the series permanently. Safe in finally after copying a report."""
        self._release()
        self._counts.clear()

    def report(self) -> dict[str, int]:
        _require(self._counts.get("polls") == POLLS)
        return self._counts.copy()
