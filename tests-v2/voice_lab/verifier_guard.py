"""VT4-C. Paired control: identical VT3 cohorts with the prefix guard enabled."""

import verifier_rooms as vt
from experiment import Invalid, require
from hybrid_run import encode


def _unguard(raw, waves):
    require(
        type(raw) is bytes and raw.endswith(b"\n") and b"\r" not in raw, "vt4_ledger"
    )
    rows = []
    waits = []
    for line in raw[:-1].split(b"\n"):
        r = vt.parse(line.decode("utf-8"))
        require(
            type(r) is dict and r.keys() == vt.FIELDS | {"prefix_waits"}, "vt4_fields"
        )
        n = r.pop("prefix_waits")
        require(vt._uint(n), "vt4_waits")
        waits.append(n)
        rows.append(encode(r))
    require(len(rows) == len(waves), "vt4_rows")
    return b"".join(rows), waits


def summarize(events, ledgers, guarded):
    try:
        base = vt.summarize(events, ledgers)
        waves, groups = vt._reference(events)
        require(
            type(guarded) is dict and set(guarded) == set(vt.cpu.ORDERS), "vt4_orders"
        )
        pairs = {}
        cells = {}
        blockers = set(base["blocked_by"]["4"])
        if blockers:
            blockers.add("vt3_baseline")
        for order in vt.cpu.ORDERS:
            raw, waits = _unguard(guarded[order], waves)
            rows = vt._read(raw, waves, order, 4)
            if order == "reverse":
                waits.reverse()
            require(
                all(
                    n <= sum(room["selected"] for room in row["rooms"])
                    for n, row in zip(waits, rows, strict=True)
                ),
                "vt4_waits",
            )
            one = vt._read(ledgers[order, 1], waves, order, 1)
            four = vt._read(ledgers[order, 4], waves, order, 4)
            if any(waits):
                blockers.add(f"{order}_unexpected_wait")
            cells[order] = {"1": base["cells"][order]["1"], "4": {}}
            pairs[order] = {}
            for name, indices in groups.items():
                current = vt._group(indices, rows, one)
                cells[order]["4"][name] = current
                pairs[order][name] = dict(
                    **current,
                    vs_four=vt._group(indices, rows, four)["vs_one"],
                    waits=sum(waits[i] for i in indices),
                    delayed=sum(bool(waits[i]) for i in indices),
                )
        blockers.update(vt._blockers(cells, "4"))
        return dict(
            schema="vt4c-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            paired=pairs,
            blocked_by=sorted(blockers),
        )
    except (
        Invalid,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("verifier_guard") from None
