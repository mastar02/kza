"""HX860. Check one synthetic native replay against its signed GP789 control.

The launcher authenticates the mode and effective pulse plan, checks pulse
consumption in Rust and binds each clip to a unique PCM interval. The JSONL
contains none of those proofs. In particular an unobserved pulse can have
been vetoed. Preserve all publications for the paired comparison.
"""

import json

from bridge_proof_inputs import COUNTERS, EVENT, FRAME, validate_events
from experiment import Invalid, require
from guard_pressure import FLOOR, unique
from guard_pressure_score import observation
from name_cover import BANK_MIN, native_score
from rebind_reads import PROBE_MIN, same

_FIXED = EVENT.difference(COUNTERS, {"clips"})
_HISTORY = 24
_TAIL = 24
# PostWakeEndpoint starts empty *after* the trigger. MIN_LISTEN is 1 s.
# lab_probe rejects a partial last frame before the 5 s cap (80 ms frames).
_MIN_POST = 13
_MAX_POST = 62


def _possible(tick, clear):
    """Necessary time for even a dropped selection on the auxiliary lane."""
    if tick is None:
        return False
    # lab_probe requires a positive start before the 24 retained frames.
    trigger = max(_HISTORY + 2, tick + 3)
    return trigger <= tick + 10 and trigger + _MIN_POST + _TAIL <= clear


def _bank_scores(trace, trigger, stop, after, start):
    """Possible maxima from the first hit through expiry, not later peaks."""
    for delay in range(3, 11):
        hit = trigger - delay
        if hit < after or hit <= start:
            continue
        # A retired prefix cannot supply the first vote. Its age at the
        # hit is at most hit - start (SecondaryWake::update).
        if (
            delay >= min(10, 18 - (hit - start))
            and native_score(trace[hit][1]) >= BANK_MIN
            and all(native_score(t[0]) < FLOOR[0] for t in trace[hit:stop])
        ):
            yield max(t[1] for t in trace[hit : trigger + 1])


def _prefix_guards(trace, start, trigger, score, ceiling):
    """Return the primary frames that must have been blocked, or None if impossible."""
    # An admitted primary would drain the history. With no playback and
    # only 12 s of replay, even Cooldown cannot expire before this trigger.
    limit = max(f for f in FLOOR.values() if f <= min(score, ceiling))
    blocked = set()
    for i in range(start, trigger):
        primary = native_score(trace[i][0])
        if primary >= limit:
            return None
        if primary >= FLOOR[0]:
            blocked.add(i)
    return blocked


def _prior_bank(trace, stop, after, previous, floor, ceiling):
    """Minimum guards for an unseen bank ending at stop, or None if impossible."""
    # Primaries empty the deque. Banks keep it but exclude spent speech.
    # A cap at 62.5 post-trigger frames spends its entire last frame.
    earliest = _HISTORY + (after if previous == 1 else 0)
    # Later possible triggers need a subset of the same guard frames:
    # _bank_scores excludes every raw primary from the hit through stop.
    first = max(earliest, stop - _MAX_POST - 2)
    for trigger in reversed(range(first, stop - _MIN_POST)):
        start = max(trigger - _HISTORY, after if previous == 5 else 0)
        scores = _bank_scores(trace, trigger, stop, after, start)
        peak = native_score(max(scores, default=0))
        if peak >= max(floor, BANK_MIN):
            blocked = _prefix_guards(trace, start, trigger, peak, ceiling)
            if blocked is not None:
                return blocked
    return None


def _ordinary(trace, clip, after, ceiling):
    """Find a possible zero-based trigger and its guards, preferring a full prefix."""
    start, end = clip["start"] // FRAME, clip["end"]
    stop = (end + FRAME - 1) // FRAME
    score = clip["score"]
    for trigger in range(start + _HISTORY, max(start, after) - 1, -1):
        # Both ordinary endpoints start *after* the trigger. Their only
        # possible partial frame exhausts the five-second capture budget.
        post = end - (trigger + 1) * FRAME
        if post != _MAX_POST * FRAME + FRAME // 2 and (
            post % FRAME or not _MIN_POST * FRAME <= post <= _MAX_POST * FRAME
        ):
            continue
        if clip["kind"] == 1:
            # primary_preroll_start keeps up to 15, the old 20, or at
            # least 15 + two onset frames + two quiet frames.
            if 15 < trigger - start < 19 or trace[trigger][0] != score:
                continue
        elif trigger < _HISTORY or score not in _bank_scores(
            trace, trigger, stop, after, start
        ):
            continue
        blocked = _prefix_guards(trace, start, trigger, score, ceiling)
        if blocked is not None:
            return trigger, blocked
    return None


def _clips(event, tick, clear, floor, ceiling):
    """Bound support, never infer origin from MultiRateWake alone."""
    trace = event["trace"]
    extra = after = 0
    previous = None
    required_guards = set()
    unreported = event["selected"] - len(event["clips"])
    for c in event["clips"]:
        start, end = c["start"], c["end"]
        primary = c["kind"] == 1
        # serde_json strings cannot contain unpaired UTF-16 surrogates.
        c["shadow"].encode("utf8")
        require(
            end % (FRAME // 2) == 0
            and c["score"] >= (floor if primary else max(floor, BANK_MIN))
            and (c["shadow"] == "" if primary else bool(c["shadow"].strip())),
            "hx860_clip",
        )
        # A primary drains its prefix and does not replenish it while
        # recording. Banks retire PCM on enqueue, but a following primary
        # can still see it until the verifier posts its delivery receipt.
        begin = start // FRAME
        if previous == 1 or (previous == 5 and not primary):
            require(begin >= after, "hx860_unanchored")
        ordinary = _ordinary(trace, c, after, ceiling)
        if ordinary is not None:
            trigger, blocked = ordinary
            required_guards.update(blocked)
            if (
                not primary
                and trigger - begin < _HISTORY
                and not (previous == 5 and begin == after)
            ):
                # A selection alone says neither which lane nor when.
                # Each otherwise unexplained retirement needs a distinct
                # possible bank submission ending at exactly this boundary.
                require(unreported > 0, "hx860_unanchored")
                prior = _prior_bank(trace, begin, after, previous, floor, ceiling)
                require(prior is not None, "hx860_unanchored")
                required_guards.update(prior)
                unreported -= 1
            # A shared preroll can contain the same blocked frame twice.
            require(len(required_guards) <= event["guard"], "hx860_unanchored")
            after = (end + FRAME - 1) // FRAME
            previous = c["kind"]
            continue
        # Coordinates below count frames consumed, including the trigger.
        trigger = start // FRAME + _HISTORY + 1
        require(
            after == 0
            and tick is not None
            and not primary
            and c["score"] == PROBE_MIN
            and c["solo"]
            and not c["leading_speech_cut"]
            and c["command_tail"] == "quiet"
            and start > 0
            and 3 <= trigger - tick <= 10
            and end % FRAME == 0
            and _MIN_POST <= end // FRAME - trigger <= _MAX_POST
            and end // FRAME + _TAIL <= clear,
            "hx860_unanchored",
        )
        extra = 1
        after = end // FRAME + _TAIL
    return extra


def _check(event, base, tick, count):
    floor = FLOOR[count]
    require(
        same({k: event[k] for k in _FIXED}, {k: base[k] for k in _FIXED}),
        "hx860_trace",
    )
    if tick is None:
        # observation retains all counters and every clip field except shadow_ms.
        require(observation(event) == observation(base), "hx860_control")
    else:
        require(type(tick) is int and 1 <= tick <= event["frames"], "hx860_tick")

    trace = event["trace"]
    # A raw ordinary hit spends this one opportunity even if Strict or
    # Cooldown blocks it. 'clear' counts frames before the first hit.
    clear = next(
        (
            i
            for i, (p, b, _) in enumerate(trace)
            if native_score(p) >= FLOOR[0] or native_score(b) >= BANK_MIN
        ),
        len(trace),
    )
    ordinary = sum(p >= floor or b >= max(floor, BANK_MIN) for p, b, _ in trace)
    selected = event["selected"]
    published = len(event["clips"])
    resolved = published + event["dropped"]
    endpoints = event["incomplete"] + event["no_speech"]
    # The frozen primary can tighten its guard after 3 and then 6 rejections.
    # Only failed endpoints and expired arbitrations record Rejected. Counting
    # all drops here is conservative because the row omits their reasons.
    budget = count + endpoints + event["dropped"]
    ceiling = FLOOR[max(n for n in FLOOR if n <= budget)]
    extra = _clips(event, tick, clear, floor, ceiling)
    # Only a submitted auxiliary clip increments detected and selected.
    # A drop may precede selection. EOF can leave an ordinary detection open.
    require(
        event["guard"] <= sum(FLOOR[0] <= p < ceiling for p, _, _ in trace)
        and selected <= resolved
        and resolved + endpoints <= event["detected"]
        and event["detected"]
        <= ordinary + int(_possible(tick, clear) and selected > published - extra),
        "hx860_counts",
    )


def read(raw, cases, base, pulses, count, reverse):
    """Read native LF-delimited bytes and restore direct manifest order."""
    require(
        type(raw) is bytes
        and raw.endswith(b"\n")
        and b"\r" not in raw
        and type(reverse) is bool
        and type(count) is int
        and count in FLOOR
        and type(cases) is type(base) is type(pulses) is dict
        and cases
        and list(cases) == list(base) == list(pulses),
        "hx860_inventory",
    )
    lines = raw[:-1].split(b"\n")
    require(len(lines) == len(cases), "hx860_rows")
    if reverse:
        lines.reverse()
    try:
        events = {}
        for key, line in zip(cases, lines, strict=True):
            row = json.loads(line.decode("utf8"), object_pairs_hook=unique)
            require(
                type(row) is dict
                and type(key) is str
                and row["id"] == cases[key]["id"] == base[key]["id"] == key,
                "hx860_order",
            )
            events[key] = row
        validate_events(events, cases)
        for key, event in events.items():
            _check(event, base[key], pulses[key], count)
        return events
    except (
        AttributeError,
        KeyError,
        OverflowError,
        RecursionError,
        TypeError,
        ValueError,
    ):
        raise Invalid("hx860_input") from None
