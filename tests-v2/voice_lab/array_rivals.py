"""AR378. Passive synthetic objections to a single, clear publication.

The producers supply primary crossings in role order, on a common frame
clock. AR228 uses detections over the entire trial. The two new objections
use evidence only through W+3 and never elect a role or grant authority.
"""

import array_objection as ar
from experiment import require


def _clock(slot, hits, vads):
    require(type(slot) is dict, "ar378_slot")
    active, events = slot.get("detected"), slot.get("events")
    clock = slot.get("clock_ok", True)
    require(
        type(active) is list
        and len(active) == 4
        and all(type(d) is bool for d in active)
        and type(events) is list
        and type(clock) is bool,
        "ar378_slot",
    )
    require(
        type(hits) in (tuple, list)
        and type(vads) in (tuple, list)
        and len(hits) == len(vads) == 4
        and all(type(v) is list and len(v) == len(vads[0]) > 0 for v in vads),
        "ar378_tracks",
    )
    frames = len(vads[0])
    for track in hits:
        require(
            type(track) is list
            and all(type(t) is int and 0 <= t < frames for t in track)
            and all(a < b for a, b in zip(track, track[1:])),
            "ar378_crossings",
        )
    # A rejected AR231 clock may have inconsistent detection counts.
    if not clock:
        return None
    require([bool(t) for t in hits] == active, "ar378_detected")
    if len(events) != 1:
        return None
    event = events[0]
    require(
        type(event) is dict
        and all(
            type(event.get(k)) is bool for k in ("ambiguous", "recovered", "clipped")
        )
        and ("solo" not in event or type(event["solo"]) is bool),
        "ar378_event",
    )
    if event["ambiguous"] or event["recovered"] or event["clipped"]:
        return None
    winner = event.get("winner")
    require(type(winner) is int and 0 <= winner < 4 and active[winner], "ar378_winner")
    at = hits[winner][0]
    start, samples = event.get("start"), event.get("samples")
    require(
        type(start) is type(samples) is int
        and start >= 0
        and start % ar.FRAME == 0
        and 0 < samples <= 112000
        and samples % 640 == 0
        and start <= at * ar.FRAME < start + samples <= frames * ar.FRAME,
        "ar378_interval",
    )
    return winner, at, start + samples


def _rivals(mixes, hits, vads, winner, at):
    own = list(ar._triples(mixes[winner], vads[winner], at))
    raw_bound = ar.f32(ar._LEAD * max(raw for _, raw, _ in own))
    relative_bound = ar.f32(ar._LEAD * max(q for _, _, q in own))
    sustained = {i for end, _, _ in own for i in range(end - 2, end + 1)}
    seen = set()
    for role, track in enumerate(hits):
        if role == winner or (track and track[0] <= at + ar._AFTER):
            continue
        # Keep frames common to a qualifying triple and the winner. Only
        # intersect across roles, so a long run cannot corroborate itself.
        shared = {
            i
            for end, raw, q in ar._triples(mixes[role], vads[role], at)
            if raw >= raw_bound and q >= relative_bound
            for i in range(end - 2, end + 1)
            if i in sustained
        }
        if not seen.isdisjoint(shared):
            return True, True
        seen.update(shared)
    return bool(seen), False


def assess(slot, mixes, hits, vads):
    """Return AR228 and causal bits. A short publication retains only AR228."""
    clock = _clock(slot, hits, vads)
    if clock is None:
        require(slot.get("objection") is None, "ar378_previous")
        return dict.fromkeys(
            ("eligible", "relative", "joint", "one", "two", "short"), False
        )
    winner, at, end = clock
    previous = ar.objection(mixes, vads, slot["detected"], winner, at)
    if "objection" in slot:
        stamp = slot["objection"]
        require(
            type(stamp) is dict
            and stamp.keys() == previous.keys()
            and all(stamp[k] is value for k, value in previous.items()),
            "ar378_previous",
        )
    short = end < (at + ar._AFTER + 1) * ar.FRAME
    one = two = False
    if previous["eligible"] and not short:
        one, two = _rivals(mixes, hits, vads, winner, at)
    return dict(previous, one=one, two=two, short=short)
