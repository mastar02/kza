"""VT1. Paired verifier timings on the authenticated MA1 forward-single stream.

These are model calls, not end-to-end latency or evidence of actions. The
four previously observed losses are exploratory. Only the remaining 125
clips enter percentile gates, but every clip can veto a candidate.
"""

from experiment import Invalid, require
from phase_repeat_inputs import parse

ORDERS = ("forward", "reverse")
THREADS = (1, 2, 4)
LOSSES = {"blind-0-705-0", "blind-0-705-2", "blind-0-710-0", "blind-0-711-2"}
FIELDS = {"id", "clip", "start", "end", "threads", "reverse", "text", "elapsed_ns"}
LIMITS = (900, 1500, 1800)
MS = 1_000_000


def _original(events):
    require(type(events) is list and len(events) == 640, "events")
    slots = []
    for i, event in enumerate(events):
        # ma1_reserve.grid order, including waves without a verifier call.
        key = f"blind-0-{700 + i // 4}-{i % 4}"
        require(
            type(event) is dict and event["id"] == key and type(event["clips"]) is list,
            "wave",
        )
        for j, c in enumerate(event["clips"]):
            require(
                type(c) is dict and type(c["kind"]) is int and c["kind"] in (1, 5),
                "kind",
            )
            if c["kind"] != 5:
                continue
            start, end, text, ms = c["start"], c["end"], c["shadow"], c["shadow_ms"]
            require(
                type(start) is type(end) is int
                and 0 <= start < end
                and type(text) is str
                and type(ms) is int
                and 0 <= ms < 2**32,
                "clip",
            )
            text.encode("utf-8")
            slots.append((key, j, start, end, text, ms * MS))
    lost = [i for i, s in enumerate(slots) if s[0] in LOSSES]
    require(
        len(slots) == 129 and len(lost) == 4 and {slots[i][0] for i in lost} == LOSSES,
        "population",
    )
    indices = list(range(len(slots)))
    groups = dict(
        all=indices, sf2_losses=lost, other=[i for i in indices if i not in lost]
    )
    return slots, groups


def _read(raw, slots, order, threads):
    require(type(raw) is bytes and raw.endswith(b"\n") and b"\r" not in raw, "ledger")
    reverse = order == "reverse"
    lines = raw[:-1].split(b"\n")
    # Restore forward order only after preserving every original ordinal.
    if reverse:
        lines.reverse()
    result = []
    for line, (key, j, start, end, _, _) in zip(lines, slots, strict=True):
        row = parse(line.decode("utf-8"))
        require(
            row.keys() == FIELDS
            and row["id"] == key
            and all(
                type(row[k]) is int
                for k in ("clip", "start", "end", "threads", "elapsed_ns")
            )
            and (row["clip"], row["start"], row["end"], row["threads"])
            == (j, start, end, threads)
            and row["reverse"] is reverse
            and type(row["text"]) is str
            and 0 < row["elapsed_ns"] < 2**64,
            "slot",
        )
        row["text"].encode("utf-8")
        result.append((row["text"], row["elapsed_ns"]))
    return result


def _ranks(values, qs):
    ordered = sorted(values)
    return {q: ordered[(len(ordered) * q - 1) // 100] for q in qs}


def _timings(times):
    ranks = _ranks(times, (50, 95, 99))
    return dict(
        n=len(times),
        max_ns=max(times),
        **{f"p{q}_ns": n for q, n in ranks.items()},
        **{f"ge_{limit}ms": sum(t >= limit * MS for t in times) for limit in LIMITS},
    )


def _paired(one, current):
    # Ratio per matched clip before nearest-rank aggregation. 1000 means
    # parity. Flooring this diagnostic never enters a percentile gate.
    pairs = list(zip(one, current, strict=True))
    ratios = _ranks([a * 1000 // b for a, b in pairs], (5, 50, 95))
    return dict(
        faster=sum(b < a for a, b in pairs),
        equal=sum(a == b for a, b in pairs),
        slower=sum(b > a for a, b in pairs),
        slower_ge_100ms=sum(b - a >= 100 * MS for a, b in pairs),
        max_slowdown_ns=max(0, max(b - a for a, b in pairs)),
        **{f"p{q}_speedup_milli": v for q, v in ratios.items()},
        **{f"new_ge_{k}ms": sum(a < k * MS <= b for a, b in pairs) for k in LIMITS},
        **{f"cleared_ge_{k}ms": sum(b < k * MS <= a for a, b in pairs) for k in LIMITS},
    )


def _cell(indices, original, rows, one, opposite):
    times = [rows[i][1] for i in indices]
    return dict(
        **_timings(times),
        text_vs_original=sum(rows[i][0] != original[i][4] for i in indices),
        text_vs_other_order=sum(rows[i][0] != opposite[i][0] for i in indices),
        text_vs_one=sum(rows[i][0] != one[i][0] for i in indices),
        vs_one=_paired([one[i][1] for i in indices], times),
    )


def _blockers(cells, threads):
    reasons = []
    for order, run in cells.items():
        all_clips = run[threads]["all"]
        for key in (
            "text_vs_original",
            "text_vs_other_order",
            "text_vs_one",
            "ge_1800ms",
        ):
            if all_clips[key]:
                reasons.append(f"{order}_{key}")
        one, candidate = run["1"]["other"], run[threads]["other"]
        for key in ("p50_ns", "p95_ns"):
            if 100 * candidate[key] > 85 * one[key]:
                reasons.append(f"{order}_{key}_insufficient_gain")
        if candidate["p99_ns"] > one["p99_ns"]:
            reasons.append(f"{order}_p99_ns_regression")
    return reasons


def summarize(events, ledgers):
    """Return counts and timings, never clip identifiers, text or a release decision."""
    try:
        slots, groups = _original(events)
        require(
            type(ledgers) is dict
            and all(
                type(k) is tuple
                and len(k) == 2
                and type(k[0]) is str
                and type(k[1]) is int
                for k in ledgers
            )
            and ledgers.keys() == {(o, n) for o in ORDERS for n in THREADS},
            "grid",
        )
        rows = {
            (o, n): _read(ledgers[o, n], slots, o, n) for o in ORDERS for n in THREADS
        }
        cells = {
            o: {
                str(n): {
                    group: _cell(indices, slots, rows[o, n], rows[o, 1], rows[other, n])
                    for group, indices in groups.items()
                }
                for n in THREADS
            }
            for o, other in zip(ORDERS, reversed(ORDERS), strict=True)
        }
        return dict(
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            original={
                name: _timings([slots[i][5] for i in indices])
                for name, indices in groups.items()
            },
            cells=cells,
            blocked_by={key: _blockers(cells, key) for key in ("2", "4")},
        )
    except (Invalid, KeyError, TypeError, ValueError, OverflowError, RecursionError):
        raise Invalid("verifier_cpu") from None
