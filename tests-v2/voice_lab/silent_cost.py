"""CP289. Compare eight synthetic CPU traversals of one model against RW286.

The caller authenticates the model, widths, crop recipe and LP200 inventory.
Here each order retains its own clocks, including a distinct first read. A
blank transcript after stripping whitespace counts as an abstention. It
cannot establish silence. Scores are compared numerically at their wire precision.
No observation here establishes correctness or grants permission.
"""

from experiment import require
import read_capacity as cap

WIDTHS = (3000, 500, 800, 1500)
ORDERS = cap.ORDERS
_FULL = WIDTHS[0]
_COLUMNS = tuple((w, order) for w in WIDTHS for order in ORDERS)
_FIELDS = ("text", *cap.cpu.cost.SCORES)


def _validate(pcm, payloads):
    require(
        type(payloads) is dict
        and all(
            type(k) is tuple and len(k) == 2 and type(k[0]) is int and type(k[1]) is str
            for k in payloads
        )
        and payloads.keys() == set(_COLUMNS),
        "cp289_columns",
    )
    require(type(pcm) is dict and len(pcm) == 22, "cp289_inventory")
    for column in _COLUMNS:
        cap.cpu._validate(payloads[column], pcm, column[1])
    # The caller already filtered the complete LP200 grid. Never silently
    # filter a supplied traversal or match it to a different subset.
    require(all(5120 <= wave.size <= 64000 for wave in pcm.values()), "cp289_inventory")


def _run(payload):
    rows = payload["rows"]
    all_reads = cap.cpu.cost._times(rows)
    first = cap.cpu.cost._times(rows[:1])
    rest = cap.cpu.cost._times(rows[1:])
    return dict(
        load_ns=payload["load_ns"],
        cold_ns=payload["load_ns"] + first["wall_ns"]["total"],
        rss_kib=payload["rss_kib"],
        all=all_reads,
        first=first,
        rest=rest,
        abstentions=sum(not row["text"].strip() for row in rows),
        p95_veto=rest["wall_ns"]["p95"] >= 1_500_000_000,
        max_veto=all_reads["wall_ns"]["max"] > 1_900_000_000,
    )


def _compare(left, right):
    summary = cap.cpu.cost._stability(left, right)
    other = {row["key"]: row for row in right}
    to_blank = from_blank = 0
    changed = set()
    for before in left:
        after = other[before["key"]]
        if any(before[k] != after[k] for k in _FIELDS):
            changed.add(before["key"])
        a, b = bool(before["text"].strip()), bool(after["text"].strip())
        to_blank += a and not b
        from_blank += not a and b
    return dict(
        **summary,
        abstention_changed=to_blank + from_blank,
        to_abstention=to_blank,
        from_abstention=from_blank,
    ), changed


def report(pcm, payloads):
    """Return aggregate differences by width. The two orders are paired repeats.

    vs_full compares matching orders, including the self-control at 3000.
    Stability compares forward to reverse within each width. A drifting
    reference vetoes all transparent substitutions. Cost tests only the
    width's own stability and wall times, excluding load and queueing.
    """
    _validate(pcm, payloads)
    stability = {
        width: _compare(
            payloads[width, "forward"]["rows"], payloads[width, "reverse"]["rows"]
        )[0]
        for width in WIDTHS
    }
    widths = {}
    for width in WIDTHS:
        runs, vs_full, changed = {}, {}, set()
        for order in ORDERS:
            payload = payloads[width, order]
            runs[order] = _run(payload)
            vs_full[order], keys = _compare(
                payloads[_FULL, order]["rows"], payload["rows"]
            )
            changed.update(keys)
        checks = (stability[_FULL], stability[width], *vs_full.values())
        transparent_veto = any(c["any_changed"] for c in checks)
        cost_veto = bool(stability[width]["any_changed"]) or any(
            r["p95_veto"] or r["max_veto"] for r in runs.values()
        )
        widths[str(width)] = dict(
            runs=runs,
            stability=stability[width],
            vs_full=vs_full,
            vs_full_distinct_changed=len(changed),
            texts_preserved=not any(c["text_changed"] for c in checks),
            transparent_veto=transparent_veto,
            cost_veto=cost_veto,
            veto=transparent_veto or cost_veto,
        )
    return dict(**cap.FLAGS, distinct_pcm=len(pcm), widths=widths)
