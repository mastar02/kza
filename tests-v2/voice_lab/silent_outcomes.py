"""CP290. Linguistic differences at a fixed LP200 start, reader and order.

The driver authenticates the complete LP200 grid, synthetic inputs, CP289 tapes
and inert router receipts. True denotes a returned string, not decoder EOS.
The veto here is linguistic only. It cannot lift an independent CP289 veto,
establish functional success or authorize production use.
"""

import edge_reads as lp
from experiment import Invalid, require
from voice_design_capture import BAD

WIDTHS = (3000, 500, 800, 1500)
_STARTS = ("current", "candidate")


def _domain(mapping, keys):
    return (
        type(mapping) is dict
        and mapping.keys() == set(keys)
        and all(type(k) is type(keys[0]) for k in mapping)
    )


def _inventory(groups, pcm):
    require(
        _domain(groups, tuple(lp.bank.BANKS))
        and all(type(rows) is tuple for rows in groups.values()),
        "cp290_groups",
    )
    # Use original views, including the excluded ones, for LP200's position,
    # tag, bounds and digest checks. Never reconstruct an absent reading.
    complete = {}
    for rows in groups.values():
        for item in rows:
            require(type(item) is tuple and len(item) == 4, "cp290_item")
            _, slot, _, parts = item
            require(type(slot) is tuple and len(slot) == 3, "cp290_slot")
            case, wave, marks = slot
            require(
                lp.bank.selector._mono(wave)
                and type(case) is type(marks) is dict
                and type(case["text"]) is str
                and lp.measure.words(case["text"])
                and all(type(marks[k]) is int for k in ("onset", "end", "samples"))
                and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size
                and _domain(parts, _STARTS),
                "cp290_slot",
            )
            for part in parts.values():
                require(
                    type(part) is dict
                    and type(part["key"]) is str
                    and type(part["start"]) is type(part["end"]) is int,
                    "cp290_part",
                )
                complete[part["key"]] = wave[part["start"] : part["end"]]
    lp.bank.fingerprint(groups, complete)
    eligible = tuple(k for k, x in complete.items() if 5120 <= x.size <= 64000)
    require(
        type(pcm) is dict and len(pcm) == 22 and tuple(pcm) == eligible,
        "cp290_pcm",
    )
    for k, x in lp.bank.ct2_reads._plan(pcm, "forward"):
        require(x.tobytes() == complete[k].tobytes(), "cp290_signal")


def _columns(pcm, columns, receipts):
    route = lp.fixture.prior.observer.route
    texts = {}
    require(_domain(columns, WIDTHS), "cp290_widths")
    for width in WIDTHS:
        require(_domain(columns[width], lp.reader.ORDERS), "cp290_orders")
        for order in lp.reader.ORDERS:
            arms = columns[width][order]
            require(_domain(arms, lp.reader.ARMS), "cp290_arms")
            # WT102 columns retain the effective traversal even though lookups
            # and subsequent comparisons are by key.
            keys = tuple(pcm if order == "forward" else reversed(pcm))
            for column in arms.values():
                require(_domain(column, keys) and tuple(column) == keys, "cp290_column")
                for pair in column.values():
                    require(
                        type(pair) is tuple and len(pair) == 2 and pair[1] is True,
                        "cp290_return",
                    )
                    text = pair[0]
                    digest = route.router.key(text)
                    require(texts.setdefault(digest, text) == text, "cp290_collision")
    require(_domain(receipts, tuple(texts)), "cp290_receipts")
    for digest in texts:
        route._receipt(digest, receipts[digest])


def _select(items, name):
    selected = []
    short = long = 0
    for i, slot, tags, parts in items:
        part = parts[name]
        length = part["end"] - part["start"]
        if length < 5120:
            short += 1
        elif length > 64000:
            long += 1
        else:
            selected.append((i, slot, tags, {name: part}))
    return dict(
        n=len(items),
        eligible=len(selected),
        excluded_short=short,
        excluded_long=long,
    ), selected


def _compare(items, name, columns, receipts, veto):
    result = {w: {order: {} for order in lp.reader.ORDERS} for w in veto}
    for order, arm in lp.reader.SCHEDULE:
        cells = {
            width: [
                lp._score(item, columns[width][order][arm], receipts)[2][name]
                for item in items
            ]
            for width in WIDTHS
        }
        for width in WIDTHS[1:]:
            # Only here do current/candidate denote widths rather than starts.
            rows = tuple(
                (item[0], item[2], dict(current=a, candidate=b))
                for item, a, b in zip(items, cells[3000], cells[width], strict=True)
            )
            panel = lp.scoring.report(rows) if rows else None
            result[str(width)][order][arm] = panel
            if panel is not None:
                veto[str(width)][arm] |= panel["veto"]
    return result


def report(groups, pcm, columns, receipts):
    """Compare against 3000 at each start, retaining positions even for shared PCM.

    starts[suite][start] accounts for all LP200 rows, including exclusions.
    contrasts[suite][start][str(width)][order][arm] is a paired LP200 report
    or None for an empty selection. veto[str(width)][arm] unions vetoes
    across suites, starts and passes without pooling positions.
    """
    try:
        _inventory(groups, pcm)
        _columns(pcm, columns, receipts)
        veto = {str(w): dict.fromkeys(lp.reader.ARMS, False) for w in WIDTHS[1:]}
        starts, contrasts = {}, {}
        for suite, items in groups.items():
            starts[suite], contrasts[suite] = {}, {}
            for name in _STARTS:
                starts[suite][name], selected = _select(items, name)
                contrasts[suite][name] = _compare(
                    selected, name, columns, receipts, veto
                )
        return dict(
            distinct_pcm=len(pcm),
            starts=starts,
            contrasts=contrasts,
            veto=veto,
            veto_any=any(any(arms.values()) for arms in veto.values()),
        )
    except BAD:
        pass
    raise Invalid("cp290_input")
