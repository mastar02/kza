"""Offline schedule and audit. No audit output feeds the acoustic gate."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from itertools import takewhile

import causal_cover_stream as live
from carryover_inputs import Entry
from carryover_stream import observe
from experiment import require

ORDERS = ("tune", "guard")
GAPS = (None, 0, 8, 23, 24, 40)
SEED = "carryover-v1"


def schedule(banks, first):
    def rank(item):
        return hashlib.sha256(f"{SEED}/{first}/{item.key}".encode()).digest()

    a = sorted(banks[first], key=rank)
    b = sorted(banks[next(k for k in ORDERS if k != first)], key=rank)
    return [seq[i % len(seq)] for i in range(max(len(a), len(b))) for seq in (a, b)]


@dataclass(frozen=True, slots=True)
class Piece:
    item: Entry
    left: int
    stop: int
    offset: int  # maps original indices to the session
    gap: int | None


def pieces(entries, target):
    left = position = previous_end = 0
    for i, item in enumerate(entries):
        stop = len(item.pulses)
        following = 0
        if target is not None and i + 1 < len(entries):
            other = entries[i + 1]
            suffix = reversed(item.pulses[item.end :])
            prefix = iter(other.pulses[: other.onset])
            before, after = (
                sum(1 for _ in takewhile(lambda f: f.quiet, margin))
                for margin in (suffix, prefix)
            )
            # Never shorten fixed activity in either margin. Retain only
            # enough additional silence to reach the target, when possible.
            fixed = stop - item.end + other.onset - before - after
            need = max(0, target - fixed)
            keep_before = min(before, max((need + 1) // 2, need - after))
            keep_after = min(after, need - keep_before)
            stop -= before - keep_before
            following = after - keep_after
        offset = position - left
        gap = offset + item.onset - previous_end if i else None
        require(0 <= left <= item.onset < item.end <= stop, "truncated_activity")
        yield Piece(item, left, stop, offset, gap)
        left, position, previous_end = following, offset + stop, offset + item.end


def window(piece, ticks, events):
    """Audit the isolated published window only after all decisions are fixed."""
    w = piece.item.window
    if not w:
        return None
    first = piece.offset + w.first
    require(piece.left <= w.first < piece.stop, "removed_crossing")
    close = piece.offset + w.close
    through = close + live.TAIL
    cut = w.close >= piece.stop
    # A missing close only proves that the retained prefix was incomplete.
    limit = piece.offset + piece.stop if cut else through
    early = [
        i for i in range(first + 1, min(limit, len(events))) if events[i].armed_after
    ]
    overlap = [
        i
        for i in range(first + 1, min(limit + int(not cut), len(events)))
        if events[i].wait
    ]
    data = dict(
        kind="extra" if w.extra else "ordinary",
        first=first,
        close=None if cut else close,
        early_rearm=early,
        overlapping_reservations=overlap,
        tail_crosses_join=not cut
        and through >= piece.offset + piece.stop
        and piece.offset + piece.stop < len(ticks),
    )
    if not w.extra:
        return data
    event = events[first]
    failures = []
    if not event.wait:
        failures.append(event.result)
    elif w.first + event.wait != w.trigger:
        failures.append("different_trigger")
    if w.start < piece.left:
        failures.append("missing_preroll")
    if overlap:
        failures.append("overlapping_reservation")
    if cut:
        failures.append("missing_close")
    elif through >= len(ticks):
        failures.append("short_tail")
    else:
        observed = ticks[first : through + 1]
        tail = ticks[close + 1 : through + 1]
        if any(f.ordinary for f in observed):
            failures.append("ordinary_through_tail")
        if any(
            f.blank
            for f in ticks[max(piece.left, w.start) + piece.offset : through + 1]
        ):
            failures.append("digital_blank")
        if any(x.voiced and y.voiced for x, y in zip(tail, tail[1:])):
            failures.append("continued")
        if tail[-1].voiced:
            failures.append("final_voice")
        # A bounded diagnostic only. It must never alter the preceding decision.
        later = ticks[through + 1 : through + 1 + live.TAIL]
        data.update(
            late_observed=len(later),
            late_ordinary=any(f.ordinary for f in later),
            resolution=through,
        )
    return data | dict(reservation=event.result, failures=failures)


def replay(entries, first, target):
    parts = list(pieces(entries, target))
    ticks = [f for p in parts for f in p.item.pulses[p.left : p.stop]]
    events = list(observe(ticks))
    contested = set()
    for i, piece in enumerate(parts):
        start = piece.offset + piece.left
        stop = piece.offset + piece.stop
        item = piece.item
        reserved = [j for j in range(start, stop) if events[j].wait]
        ordinary = next((j for j in range(start, stop) if ticks[j].ordinary), None)
        reference = window(piece, ticks, events)
        if reference:
            if reference["kind"] == "extra" and reference["first"] in contested:
                reference["failures"].append("prior_overlap")
            # Distinguish reservations inside a still protected ordinary
            # window from a new isolated crop with a valid tail of its own.
            contested.update(reference["overlapping_reservations"])
        yield dict(
            first=first,
            target=target,
            index=i,
            id=item.key,
            request=item.request,
            gap=piece.gap,
            begin=start,
            stop=stop,
            trimmed=[piece.left, len(item.pulses) - piece.stop],
            ordinary=ordinary,
            after_ordinary=ordinary is not None and any(j > ordinary for j in reserved),
            digital_blanks=sum(f.blank for f in ticks[start:stop]),
            reservations=reserved,
            arms=[
                [j, events[j].armed_after]
                for j in range(start, stop)
                if events[j].armed_after
            ],
            crossings=dict(
                Counter(events[j].result for j in range(start, stop) if ticks[j].probe)
            ),
            window=reference,
        )


def distribution(values):
    # Nearest rank, integer frames. Include denominators even for empty groups.
    xs = sorted(values)
    if not xs:
        return {"n": 0}
    return dict(n=len(xs), minimum=xs[0], maximum=xs[-1]) | {
        f"p{q}": xs[(q * len(xs) - 1) // 100] for q in (50, 95, 99)
    }


def outcomes(windows):
    windows = list(windows)
    ready = [w for w in windows if not w["failures"]]
    return dict(
        isolated=len(windows),
        reserved=sum(w["reservation"] == "reserved" for w in windows),
        trace_ready=len(ready),
        ready_across_join=sum(w["tail_crosses_join"] for w in ready),
        lost=len(windows) - len(ready),
        loss_flags=dict(Counter(f for w in windows for f in w["failures"])),
        through_tail_frames=distribution(w["resolution"] - w["first"] for w in ready),
        late_ordinary=sum(w["late_ordinary"] for w in ready),
        partial_late_horizon=sum(w["late_observed"] < live.TAIL for w in ready),
    )


def summarize(rows):
    target = rows[0]["target"]
    gaps = [row["gap"] for row in rows[1:]]
    windows = [row["window"] for row in rows if row["window"]]
    extra = [w for w in windows if w["kind"] == "extra"]
    checks = dict(
        early_rearms=sum(len(w["early_rearm"]) for w in windows),
        overlapping_reservations=sum(
            len(w["overlapping_reservations"]) for w in windows
        ),
        repeated_reservations=sum(max(0, len(row["reservations"]) - 1) for row in rows),
        after_ordinary=sum(row["after_ordinary"] for row in rows),
    )
    if target is None:
        checks["lost_full"] = outcomes(extra)["lost"]
    return dict(
        first=rows[0]["first"],
        target=target,
        entries=len(rows),
        unique_ids=len({row["id"] for row in rows}),
        frames=rows[-1]["stop"],
        gap_frames=distribution(gaps),
        gap_mismatches=sum(g != target for g in gaps) if target is not None else 0,
        digital_blanks=sum(row["digital_blanks"] for row in rows),
        crossings=dict(sum((Counter(row["crossings"]) for row in rows), Counter())),
        arm_wait_frames=distribution(delay for row in rows for _, delay in row["arms"]),
        reservations=sum(len(row["reservations"]) for row in rows),
        unmatched_reservations=sum(len(row["reservations"]) for row in rows)
        - sum(w["reservation"] == "reserved" for w in extra),
        missing_closes=sum(w["close"] is None for w in windows),
        ordinary_windows=len(windows) - len(extra),
        early_extra=sum(len(w["early_rearm"]) for w in extra),
        early_reserved_extra=sum(
            len(w["early_rearm"]) for w in extra if w["reservation"] == "reserved"
        ),
        prior_to_ordinary=sum(
            bool(row["reservations"])
            and row["ordinary"] is not None
            and row["reservations"][0] < row["ordinary"]
            for row in rows
        ),
        checks=checks,
        counterexample=any(checks.values()),
        **{
            label: outcomes(
                row["window"]
                for row in rows
                if row["window"]
                and row["window"]["kind"] == "extra"
                and row["request"] is request
            )
            for label, request in (("requests", True), ("controls", False))
        },
    )
