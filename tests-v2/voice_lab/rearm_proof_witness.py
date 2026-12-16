"""Necessary acoustic checks only. No replay of wall time, guards or permits."""

import math

from causal_cover_stream import FRAME, HISTORY, MAX_POST_SAMPLES, MIN_RMS, TAIL, VAD
from name_cover import BANK_MIN, native_score
from rebind_reads import PROBE_MIN, THRESHOLD

QUIET_VAD = native_score(0.20)
STRONG = native_score(0.006)


def ordinary(t):
    return t.primary >= THRESHOLD or t.bank >= BANK_MIN


def voiced(t):
    return t.vad >= VAD and t.rms >= MIN_RMS


def adjacent(ticks, test):
    return any(test(a) and test(b) for a, b in zip(ticks, ticks[1:]))


def quiet(t):
    return (
        t.vad < QUIET_VAD
        and 0 < t.rms < MIN_RMS
        and not ordinary(t)
        and t.probe < BANK_MIN
    )


def wait(ticks, armed, earlier, events, follow):
    """A one-based arm index names the first eligible frame, outside the wait."""
    a = armed - 1
    q = a - HISTORY
    hits = ticks[:q]
    issues = []
    if not adjacent(hits, voiced):
        issues.append("no_prior_episode")
    if not any(ordinary(t) or t.probe >= PROBE_MIN for t in hits):
        issues.append("unspent_first_attempt")
    if not all(map(quiet, ticks[q:a])):
        issues.append("unsafe_wait")
    if ordinary(ticks[a]) or not ticks[a].rms:
        issues.append("veto_at_rearm")
    if any(c["end"] + TAIL * FRAME > q * FRAME for c in earlier):
        issues.append("previous_probe_tail_in_wait")
    # An endpoint reaching into this run contradicts availability. An ordinary
    # *later* activation may legitimately retain preceding quiet as pre-roll.
    if any(
        q * FRAME < c["end"] <= a * FRAME
        for c in events["clips"] + follow
        if c["end"] is not None
    ):
        issues.append("endpoint_in_wait")
    return issues


def trigger(ticks, first):
    """SecondaryWake uses the history before the first crossing."""
    begin = max(0, first - HISTORY)
    lead = next((i for i in range(begin, first) if ticks[i].vad >= VAD), None)
    if lead is not None:
        delay = max(3, min(10, 18 - (first - lead)))
        return first + delay
    return None


def onset(history):
    active = [i for i, t in enumerate(history) if t.vad >= VAD]
    # The running floor may be higher. Check the unconditional lower bound
    # on strong frames without inventing its prior update schedule.
    return (
        len(history) == HISTORY
        and len(active) >= 4
        and active[0] >= 4
        and active[-1] >= HISTORY - 5
        and adjacent(history, lambda t: t.vad >= VAD and t.rms >= STRONG)
    )


def verify(ticks, first, fire, through, clip, issues):
    """through is the number of frames consumed, equal to the 1-based enqueue."""
    end = through - TAIL
    if (
        fire is None
        or fire <= HISTORY
        or not 0 < (end - fire - 1) * FRAME <= MAX_POST_SAMPLES
        or through > len(ticks)
    ):
        issues.append("unanchored_delivery")
        return None
    start = fire - HISTORY
    if not onset(ticks[start:fire]):
        issues.append("unsafe_onset")
    tail = ticks[end:through]
    if adjacent(tail, voiced) or voiced(tail[-1]) or not all(t.rms > 0 for t in tail):
        issues.append("unsafe_tail")
    if clip is not None:
        level = ticks[fire - 15 : end]
        energy = sum(t.energy for t in level)
        rms = native_score(math.sqrt(energy / (len(level) * FRAME)) / 32768)
        if not (
            clip["start"] == start * FRAME
            and clip["end"] == end * FRAME
            and native_score(clip["score"])
            == max(t.probe for t in ticks[first : fire + 1])
            and native_score(clip["rms"]) == rms
        ):
            issues.append("different_payload")
        if (
            clip["kind"] != 5
            or not clip["solo"]
            or clip["leading_speech_cut"]
            or not clip["shadow"].strip()
            or clip["command_tail"] != "quiet"
        ):
            issues.append("unverified_delivery")
    return [start * FRAME, end * FRAME]


def inspect(ticks, *, armed, enqueued, added, initial=False):
    """Examine the first new crossing only. Do not pick a better later peak."""
    issues = []
    result = dict(
        armed=armed,
        enqueued=enqueued,
        first_probe=None,
        first_veto=None,
        trigger=None,
        span=None,
        published=len(added),
        issues=issues,
    )
    if len(added) > 1:
        issues.append("multiple_deliveries")
    if not initial and added and enqueued is None:
        issues.append("delivery_without_enqueue")
    if not initial and armed is None:
        result["outcome"] = "not_armed"
        return result
    left = 0 if initial else armed - 1
    first = next(
        (i for i in range(left, len(ticks)) if ticks[i].probe >= PROBE_MIN), None
    )
    veto = next(
        (
            i
            for i in range(left, len(ticks))
            if ordinary(ticks[i]) or (not initial and not ticks[i].rms)
        ),
        None,
    )
    fire = trigger(ticks, first) if first is not None else None
    result.update(
        first_probe=None if first is None else first + 1,
        first_veto=None if veto is None else veto + 1,
        trigger=None if fire is None else fire + 1,
    )
    clip = added[0] if len(added) == 1 else None
    through = enqueued
    if initial and clip is not None:
        through = clip["end"] // FRAME + TAIL
    if through is not None:
        if veto is not None and veto < through:
            issues.append("veto_through_tail")
        result["span"] = verify(ticks, first, fire, through, clip, issues)
        result["outcome"] = "published" if clip else "queued_unpublished"
    elif veto is not None and (first is None or veto <= first):
        result["outcome"] = "veto_before_probe"
    elif first is None:
        result["outcome"] = "no_probe"
    elif fire is None:
        result["outcome"] = "no_prior_vad"
    elif veto is not None and veto <= fire:
        result["outcome"] = "veto_before_trigger"
    else:
        result["outcome"] = "not_enqueued"
    return result
