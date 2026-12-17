"""HF15. Synthetic peer observations selected by the active channel alone."""

from collections import Counter
from functools import lru_cache

from experiment import require
from peer_phase_events import Check, FRAME, FRAMES, N, TAIL

ARMS = ("current", "edge", "joint")
COUNTS = (
    "opportunities floor soft mixed observed unavailable padded all_zero touching "
    "tail_only positive positive_outside outside_hit any_hit hit control_hit "
    "first_ready_frame_sum no_opportunity incomplete no_contact negative"
).split()
PAIR = (
    "gained lost new_outside_hit lost_outside_hit new_control_hit lost_control_hit "
    "both_hit advance_frames earlier later gained_incomplete lost_incomplete"
).split()


@lru_cache(maxsize=512, typed=True)
def schedule(bands: str, arm: str) -> tuple[tuple[int, int, str], ...]:
    """Return (end, ready, kind) in exclusive frames. The observed span is [end-25,end)."""
    require(type(bands) is str and type(arm) is str and arm in ARMS, "hf15_schedule")
    slots = []
    available = streak = 0
    for k, band in enumerate(bands):
        if band == "x":
            available, streak = k + 1, 0
            continue
        require(band in ("f", "s"), "hf15_band")
        if streak and band != bands[k - 1]:
            # All full homogeneous blocks have already been consumed. Any
            # remaining span of 25 ending here must therefore be mixed.
            if arm == "edge" and k - available >= FRAMES:
                slots.append((k, k + 1, "mixed"))
                available = k
            streak = 0
        streak += 1
        end = k + 1
        due = end - available == FRAMES if arm == "joint" else streak % FRAMES == 0
        if due:
            kind = "floor" if band == "f" else "soft"
            slots.append((end, end, "mixed" if streak < FRAMES else kind))
            available = end
    return tuple(slots)


def _count(tally, key, plan, answers, start, length):
    for end, ready, kind in plan:
        tally[key + "opportunities"] += 1
        tally[key + kind] += 1
        obs = answers[end]
        if obs.bit is None:
            tally[key + "unavailable"] += 1
            continue
        tally[key + "observed"] += 1
        if obs.padded:
            tally[key + "padded"] += 1
        if obs.silent:
            tally[key + "all_zero"] += 1
        # Relative to the mark, Silero scores [delta-N,delta-TAIL).
        delta = end * FRAME - start
        raw = length > 0 and delta > 0 and delta - N < length
        touches = raw and delta > TAIL
        if touches:
            tally[key + "touching"] += 1
        elif raw:
            tally[key + "tail_only"] += 1
        if not obs.bit:
            continue
        tally[key + "positive"] += 1
        tally[key + "any_hit"] = 1
        if touches:
            tally[key + "hit"] = 1
            tally.setdefault(key + "first_ready_frame_sum", ready)
        elif length:
            tally[key + "positive_outside"] += 1
            tally[key + "outside_hit"] = 1
        else:
            tally[key + "control_hit"] = 1

    if tally[key + "hit"] or tally[key + "control_hit"]:
        return
    if not tally[key + "opportunities"]:
        tally[key + "no_opportunity"] = 1
    elif tally[key + "unavailable"]:
        tally[key + "incomplete"] = 1
    elif length and not tally[key + "touching"]:
        tally[key + "no_contact"] = 1
    else:
        tally[key + "negative"] = 1


def _compare(tally, key):
    # Retain observed changes even if the other arm was only partly assessed.
    if tally[key + "hit"] and not tally["current_hit"]:
        tally[key + "gained"] = 1
        tally[key + "gained_incomplete"] = tally["current_incomplete"]
    elif tally["current_hit"] and not tally[key + "hit"]:
        tally[key + "lost"] = 1
        tally[key + "lost_incomplete"] = tally[key + "incomplete"]
    elif tally["current_hit"]:
        advance = (
            tally["current_first_ready_frame_sum"]
            - tally[key + "first_ready_frame_sum"]
        )
        tally[key + "both_hit"] = 1
        tally[key + "advance_frames"] = advance
        tally[key + "earlier"] = int(advance > 0)
        tally[key + "later"] = int(advance < 0)
    for kind in ("outside_hit", "control_hit"):
        change = tally[key + kind] - tally["current_" + kind]
        if change:
            tally[key + ("new_" if change > 0 else "lost_") + kind] = 1


def classify(bands: str, start: int, length: int, lookup) -> dict:
    """One synthetic mark [start,start+length) in samples, or a length-zero control.

    Use Counter.update to aggregate. Signed advance is relative to current and
    first_ready_frame_sum is defined only for positives touching a mark.
    """
    require(
        type(start) is int and type(length) is int and length >= 0 and callable(lookup),
        "hf15_case",
    )
    plans = {a: schedule(bands, a) for a in ARMS}
    answers = {}
    for end in sorted({end for plan in plans.values() for end, _, _ in plan}):
        obs = lookup(end * FRAME - start)
        require(
            type(obs) is Check
            and (obs.bit is None or type(obs.bit) is bool)
            and type(obs.padded) is bool
            and type(obs.silent) is bool,
            "hf15_check",
        )
        answers[end] = obs
    tally = Counter(events=1, marked=int(length > 0), controls=int(length == 0))
    for arm, plan in plans.items():
        key = arm + "_"
        _count(tally, key, plan, answers, start, length)
        if arm != "current":
            _compare(tally, key)
    return tally
