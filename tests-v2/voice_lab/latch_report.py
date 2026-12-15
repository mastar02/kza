"""Construct occupancy notices, then score frozen decisions against native windows."""

from collections import Counter

import carryover_report as audit
import carryover_stream as acoustic
import causal_cover_stream as live
import latch_stream as latch
from experiment import require

EMPTY = latch.Notice()


def oracle(parts, delay):
    marks = {}
    for p in parts:
        w = p.item.window
        if w is None:
            continue
        require(p.left <= w.first < p.stop, "missing_crossing")
        start = p.offset + w.first
        marks[start] = latch.Notice(opens=True)
        if w.close < p.stop:
            at = p.offset + w.close
            marks[at] = latch.Notice(
                opens=at == start,
                remaining=live.TAIL + (delay if w.extra else 0),
            )
    # No end markers for truncated windows. No IDs or labels to the gate.
    return lambda i: marks.get(i, EMPTY)


def evidence(parts, ticks, events, delay):
    """Audit known windows. Keep a missing close distinct from known overlap."""
    contested = set()
    uncertain = len(ticks)
    for p in parts:
        begin = p.offset + p.left
        stop = p.offset + p.stop
        pulse = events[begin:stop]
        reserved = [i for i, e in enumerate(pulse, begin) if e.wait]
        info = dict(
            reservations=reserved,
            arms=[
                [i, e.armed_after] for i, e in enumerate(pulse, begin) if e.armed_after
            ],
            uncertain_reservations=[i for i in reserved if i >= uncertain],
            uncertain_arms=sum(
                bool(e.armed_after) for e in events[max(begin, uncertain) : stop]
            ),
            censored_frames=max(0, stop - max(begin, uncertain)),
            window=None,
        )
        window = audit.window(p, ticks, events)
        if not window:
            yield info
            continue
        first, close = window["first"], window["close"]
        extra = window["kind"] == "extra"
        # Stage timestamps are integers in the session, inclusive of the last
        # protected sample. Never infer an endpoint beyond a trimmed piece.
        partial = None
        if close is None:
            partial = "missing_close"
            uncertain = min(uncertain, stop)
            limit = stop
        else:
            limit = close + live.TAIL + (delay if extra else 0)
            if close + live.TAIL >= len(ticks):
                partial = "short_tail"
            elif limit >= len(ticks):
                partial = "short_verification"
        end = min(len(ticks), limit + int(close is not None))
        early = [j for j in range(first + 1, min(limit, end)) if events[j].armed_after]
        overlap = [j for j in range(first + 1, end) if events[j].wait]
        ref = dict(
            kind=window["kind"],
            first=first,
            partial=partial,
            through=None if partial else limit,
            early=early,
            overlap=overlap,
            tail_crosses_join=window["tail_crosses_join"],
        )
        if extra:
            flags = list(window["failures"])
            if first in contested:
                flags.append("prior_overlap")
            if first >= uncertain:
                flags.append("prior_close_unknown")
            if partial == "short_verification":
                flags.append(partial)
            if close is not None:
                checking = ticks[close + live.TAIL + 1 : end]
                if any(f.ordinary for f in checking):
                    flags.append("ordinary_during_verification")
                if any(f.blank for f in checking):
                    flags.append("blank_during_verification")
                if any(j > close + live.TAIL for j in overlap):
                    flags.append("verification_overlap")
            if not partial:
                later = ticks[end : end + live.TAIL]
                ref.update(
                    late_ordinary=any(f.ordinary for f in later), late_frames=len(later)
                )
            ref.update(flags=flags, reservation=window["reservation"])
        contested.update(overlap)
        info["window"] = ref
        yield info


def eligible(row):
    return row["window"] is not None and not row["window"]["flags"]


def group(rows, request):
    pairs = [
        (old, equal, new)
        for old, equal, new in rows
        if old["request"] is request
        and old["window"]
        and old["window"]["kind"] == "extra"
    ]
    refs = [
        (not old["window"]["failures"], eligible(eq), eligible(new))
        for old, eq, new in pairs
    ]
    windows = [new["window"] for _, _, new in pairs]
    ready = [w for w in windows if not w["flags"]]
    return dict(
        isolated=len(pairs),
        reserved=sum(w["reservation"] == "reserved" for w in windows),
        baseline=sum(b for b, _, _ in refs),
        same_horizon_baseline=sum(h for _, h, _ in refs),
        eligible=len(ready),
        eligible_across_join=sum(w["tail_crosses_join"] for w in ready),
        lost_isolated=len(windows) - len(ready),
        lost_vs_baseline=sum(b and not n for b, _, n in refs),
        lost_vs_equal=sum(h and not n for _, h, n in refs),
        new_vs_baseline=sum(n and not b for b, _, n in refs),
        new_vs_equal=sum(n and not h for _, h, n in refs),
        flags=dict(Counter(f for w in windows for f in w["flags"])),
        release_frames=audit.distribution(w["through"] - w["first"] for w in ready),
        late_ordinary=sum(w["late_ordinary"] for w in ready),
        incomplete_late_horizon=sum(w["late_frames"] < live.TAIL for w in ready),
    )


def summarize(reference, equal, candidate, policy, ms):
    pairs = list(zip(reference, equal, candidate, strict=True))
    windows = [r["window"] for r in candidate if r["window"]]
    requests, controls = (group(pairs, request) for request in (True, False))
    after = 0
    for old, _, row in pairs:
        require(set(row["reservations"]) <= set(old["reservations"]), "new_reservation")
        after += old["ordinary"] is not None and any(
            i > old["ordinary"] for i in row["reservations"]
        )
    checks = dict(
        early_rearms=sum(len(w["early"]) for w in windows),
        protected_reservations=sum(len(w["overlap"]) for w in windows),
        uncertain_reservations=sum(len(r["uncertain_reservations"]) for r in candidate),
        uncertain_rearms=sum(r["uncertain_arms"] for r in candidate),
        repeated=sum(max(len(r["reservations"]) - 1, 0) for r in candidate),
        after_ordinary=after,
        new_controls=controls["new_vs_baseline"],
        new_controls_equal=controls["new_vs_equal"],
        lost_full_requests=requests["lost_isolated"]
        if reference[0]["target"] is None
        else 0,
    )
    partial = Counter(w["partial"] for w in windows if w["partial"])
    return dict(
        policy=policy,
        verification_ms=ms,
        verification_frames=latch.frames(ms),
        reservations=sum(len(r["reservations"]) for r in candidate),
        censored_frames=sum(r["censored_frames"] for r in candidate),
        partial=dict(partial),
        arm_wait_frames=audit.distribution(
            t for row in candidate for _, t in row["arms"]
        ),
        requests=requests,
        controls=controls,
        checks=checks,
        counterexample=any(checks.values()),
        assessment="refuted"
        if any(checks.values())
        else "partial"
        if partial
        else "no_counterexample",
    )


def contrast(entries, first, target, reference):
    parts = list(audit.pieces(entries, target))
    ticks = [f for p in parts for f in p.item.pulses[p.left : p.stop]]
    raw = list(acoustic.observe(ticks))
    rows = [
        dict(
            id=r["id"],
            index=r["index"],
            request=r["request"],
            first=first,
            target=target,
            gap=r["gap"],
            baseline_reservations=r["reservations"],
            baseline=r["window"],
            trials=[],
        )
        for r in reference
    ]
    trials = []
    for ms in latch.VERIFY_MS:
        delay = latch.frames(ms)
        equal = list(evidence(parts, ticks, raw, delay))
        policies = [("oracle", oracle(parts, delay))]
        if ms == max(latch.VERIFY_MS):
            policies.append(("fixed", None))
        for policy, notice in policies:
            frozen = list(latch.observe(ticks, notice))
            candidate = list(evidence(parts, ticks, frozen, delay))
            trials.append(summarize(reference, equal, candidate, policy, ms))
            for row, baseline, result in zip(rows, equal, candidate, strict=True):
                w = baseline["window"]
                row["trials"].append(
                    dict(
                        policy=policy,
                        verification_ms=ms,
                        equal_flags=w.get("flags") if w else None,
                        **result,
                    )
                )
    return dict(
        first=first, target=target, baseline=audit.summarize(reference), trials=trials
    ), rows
