"""Current ticks and occupancy notices only. No reference labels or future releases."""

from dataclasses import dataclass
from itertools import tee

import carryover_stream as acoustic
import causal_cover_stream as live
from experiment import require

VERIFY_MS = (0, 640, 1800)
FRAME_MS = 80


def frames(ms):
    return (ms + FRAME_MS - 1) // FRAME_MS


MAX_HOLD = 10 + live.MAX_POST_FRAMES + live.TAIL + frames(max(VERIFY_MS))


@dataclass(frozen=True, slots=True)
class Notice:
    opens: bool = False
    # Available only upon observing a close. An absent close never expires.
    remaining: int | None = None


def observe(ticks, notice=None):
    """Consume one acoustic frame, then the notice for this same frame.

    The timer variant has no notice source. A notification can suppress
    future reservations, never create one or select the opening crossing.
    """
    direct, base = tee(ticks)
    pending = quiet = 0
    through = -1
    locked_since = -1  # None means armed
    for i, (f, raw) in enumerate(zip(direct, acoustic.observe(base), strict=True)):
        event = acoustic.NONE
        quiet = quiet + 1 if f.quiet else 0
        if f.ordinary or f.probe or f.blank:
            # Decide before reading notice(i). The acoustic baseline supplies
            # the original VAD history and exact wait, even across joins.
            event = raw
            if locked_since is None:
                locked_since = i
            elif f.probe and not f.ordinary and not f.blank:
                if pending or i <= through:
                    event = acoustic.Event("blocked_occupied")
                elif raw.wait or raw.result == "no_prior_vad":
                    event = acoustic.Event("blocked_renew_silence")
        if notice is None:
            if f.ordinary or f.probe:
                through = i + MAX_HOLD
        else:
            mark = notice(i)
            if mark.opens:
                require(f.ordinary or f.probe, "opening_without_crossing")
                pending += 1
            if mark.remaining is not None:
                require(pending > 0 and mark.remaining >= live.TAIL, "invalid_release")
                pending -= 1
                through = max(through, i + mark.remaining)
        # The last occupied frame itself cannot reserve. Its trailing edge
        # may arm if, and only if, the last 24 frames are still all quiet.
        if (
            locked_since is not None
            and not pending
            and i >= through
            and quiet >= live.TAIL
        ):
            event = acoustic.Event(armed_after=i - locked_since)
            locked_since = None
        yield event
