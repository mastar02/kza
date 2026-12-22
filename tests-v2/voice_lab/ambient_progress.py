"""AM552. Differences of two completed AM1 totals from one microphone.

The caller must authenticate and guard each read, including a final check
before use. Require the same service instance, room, physical source, capture
epoch and continuous review permission and demand. Check health, pauses, public
counter progress, retrieval order and bounded poll times independently. AM1
carries no such identity. A normal renewal may keep the meter. A new grant,
generation or six-hour horizon can discard it. End the series on any absence,
loss of those guarantees or rejected comparison. Never bridge a missing poll.

Use the first fresh, decoded block (including measured_frames == 750) only
as a baseline, never as a delta from zero. A new 750 after a reset must
start a new series. Bracket each poll with public frames_captured. Compare
adjacent polls using the earlier poll's PRE count and the later poll's POST
count. Never use a cached reply. Advance the baseline and its PRE count on
each fresh valid poll, even when the private block repeats. If a closure
overtakes its own PRE count, conservatively discard that bracket and start
again with a fresh baseline that fits its own PRE. Substituting POST would
shrink the budget used to exclude a replacement. Sum only differences of
decoded counters. The two open indicators describe witnessed openings
still unresolved at the block edges. They do not identify current recorder state.
Published counts refer exclusively to the ambient route.

The counted interval runs between block closures. It may extend beyond the
public time bracket by up to 749 prior measurements. Routes lag one measured
frame. Unknown predecessors and censored openings stay visible in the delta.
Even zero unknowns cannot certify the unreported edges, identify a request,
or attribute any missing observations to a cause.
"""

_BLOCK = 750
_SEGMENT_CAP = 150  # runtime.rs AMBIENT_MAX_FRAMES, including any pre-roll.
_PARTITION = (
    "unknown",
    "excluded",
    "cooldown",
    "vad_rejected",
    "level_rejected",
    "opened",
    "ongoing",
)
_TERMINALS = ("too_short", "published", "unsent", "interrupted", "censored")
_FIELDS = (
    "measured_frames",
    *_PARTITION,
    "cooldown_voice",
    *_TERMINALS,
    "near_minimum",
    "bridgeable_pairs",
)


def _need(ok):
    if not ok:
        raise ValueError("ambient_progress_invalid")


def _minimum(short, near, pairs, complete):
    # Same lower bound as watch_audio._ambient_counts. Near closures may
    # witness part of a pair's votes. Each opening paid its first vote.
    return 8 * short + 17 * complete + max(6 * near, 8 * pairs, 4 * (near + pairs))


def _with_prior(short, near, pairs, complete, prior_votes):
    # The cheapest mate for a carried short has 10 - prior_votes votes
    # (one paid on opening). If the mate is near, budget seven votes for it
    # and remove one near from the remaining internal obligations.
    if not pairs or not prior_votes:
        return _minimum(short, near, pairs, complete)
    costs = []
    if near < short:
        costs.append(
            8 + 9 - prior_votes + _minimum(short - 1, near, pairs - 1, complete)
        )
    if near:
        costs.append(14 + _minimum(short - 1, near - 1, pairs - 1, complete))
    return min(costs)


def _check(counts, *, pending=0, before=None):
    short, near = counts["too_short"], counts["near_minimum"]
    pairs = counts["bridgeable_pairs"]
    complete = counts["published"] + counts["unsent"]
    # Ordering and expiry are hidden. Allow the highest possible vote count
    # for one unpaired predecessor, without asserting it was still eligible.
    prior = 0
    if before is not None and before["too_short"] > 2 * before["bridgeable_pairs"]:
        prior = 9 if before["near_minimum"] else 6
    # The mandatory first unknown predates every left edge by at least
    # 749 measured frames. A 150-frame segment cannot survive that long.
    # Only a witnessed pending opening or a later unknown can carry one
    # segment across the edge. Tracker counts ongoing for a hidden start
    # but never its terminal, so only pending can lower the cost below.
    carry = pending or (before is not None and before["unknown"] > 1)
    starts = counts["opened"] + counts["unknown"] + int(carry)
    _need(
        sum(counts[k] for k in _PARTITION) == counts["measured_frames"]
        and counts["cooldown_voice"] <= counts["cooldown"]
        and counts["interrupted"] <= counts["excluded"]
        and counts["censored"] <= counts["unknown"]
        and near <= short
        and 2 * pairs <= short + int(prior > 0)
        and counts["ongoing"] <= (_SEGMENT_CAP - 1) * starts
    )
    if not pending:
        cost = _with_prior(short, near, pairs, complete, prior)
    else:
        # The 150-frame cap forces a witnessed opening to resolve within
        # a full 750-frame step.
        # A gap censors it, an interruption ends it, and neither can carry
        # a prior match. A completed segment may pay only its last frame.
        _need(any(counts[k] for k in _TERMINALS))
        cost = _minimum(short, near, pairs, complete)
        if complete and 2 * pairs <= short:
            cost -= 16
        if short:
            # Only one pair can cross the edge. If it consumes a prior
            # short, the pending short is its mate. Otherwise the pending
            # short may pair with a later one. A near carry minimizes cost.
            rest = short - 1, max(0, near - 1)
            if prior and pairs:
                remaining = _minimum(*rest, pairs - 1, complete)
            else:
                remaining = _with_prior(*rest, pairs, complete, 9 if near else 6)
            cost = min(cost, 1 + remaining)
    _need(counts["ongoing"] >= cost)


def _block(row, frames):
    _need(
        type(row) is dict
        and len(row) == len(_FIELDS)
        and all(type(k) is str for k in row)
        and row.keys() == set(_FIELDS)
        and all(type(v) is int and 0 <= v < 1 << 64 for v in row.values())
        and 0 < row["measured_frames"] <= frames
        and row["measured_frames"] % _BLOCK == 0
        and row["censored"] < row["unknown"]
    )
    _check(row)
    pending = row["opened"] - sum(row[k] for k in _TERMINALS)
    _need(pending in (0, 1))
    return pending


def delta(before, after, frames_before, frames_after):
    """Return AM1 increments plus open_before/after (0 or 1), None for a repeat.

    Both arguments are decoded AM1 dicts. Reject absence, incompatible bounds,
    or a bracket wide enough to hide a whole replacement meter. The public
    denominator is updated before private inference, leaving at most one
    in-flight frame at the left edge. For public advance D > 0 the private
    increment can therefore reach D + 1 + 749. Require D + 1 strictly below
    the final cumulative measurement, without relying on a fresh warm-up.
    Reject saturated public counters and require each block to fit its
    supplied public count. These checks alone cannot establish lineage.
    """
    _need(
        type(frames_before) is int
        and type(frames_after) is int
        and 0 < frames_before < frames_after < (1 << 64) - 1
    )
    left = _block(before, frames_before)
    right = _block(after, frames_after)
    budget = frames_after - frames_before + 1
    _need(budget < after["measured_frames"])
    out = {k: after[k] - before[k] for k in _FIELDS}
    _need(min(out.values()) >= 0 and out["measured_frames"] <= budget + _BLOCK - 1)
    if not out["measured_frames"]:
        _need(not any(out.values()))
        return None
    _check(out, pending=left, before=before)
    return dict(out, open_before=left, open_after=right)
