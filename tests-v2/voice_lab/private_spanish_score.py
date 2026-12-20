"""RT55-U. Strict, text-free receipts for two serial REVIEW requests per clip."""

import measure
from experiment import require

RPC = ("ok", "busy", "cancelled", "deadline", "failed")
FIELDS = {
    "status",
    "ns",
    "base",
    "rates",
    "literal",
    "pair",
    "invalid",
    "prepare",
    "native",
    "replay_ms",
}
CLOCK = {"offset_ns", "ns", "warm", "loaded", "returned", "late"}


def _int(x):
    return type(x) is int and x >= 0


def _marks(v):
    a, c, t, f = v
    return (a, c, t, f) == (0, 0, 0, 0) or (
        1 <= a <= 2
        and c <= 4
        and t <= 3
        and (f == 0 or (a == 2 and c == 0 and t > 0 and f <= 4))
    )


def _arm(arm, c):
    require(
        type(c) is dict
        and c.keys() == FIELDS
        and c["status"] in RPC
        and _int(c["ns"])
        and c["ns"] > 0
        and all(type(c[k]) is bool for k in ("base", "rates", "literal", "invalid"))
        and (c["replay_ms"] is None or _int(c["replay_ms"])),
        "rt55u_response",
    )
    pair = c["pair"]
    require(not c["rates"] or c["base"], "rt55u_rates")
    require(not c["literal"] or c["rates"], "rt55u_literal")
    if c["status"] != "ok":
        require(not c["base"] and pair is None, "rt55u_transport")
    last = 0
    for k in ("prepare", "native"):
        t = c[k]
        if t is None:
            continue
        require(
            type(t) is dict
            and t.keys() == CLOCK
            and _int(t["offset_ns"])
            and last <= t["offset_ns"] < c["ns"]
            and _int(t["ns"])
            and all(type(t[b]) is bool for b in ("warm", "loaded", "returned", "late"))
            and (arm == "B" or c["invalid"]),
            "rt55u_clock",
        )
        last = t["offset_ns"] + t["ns"]
        require(t["late"] == (last > c["ns"]), "rt55u_late")
    if pair is None:
        return
    t = c["native"]
    require(
        arm == "B"
        and c["rates"]
        and type(pair) is list
        and len(pair) == 8
        and all(_int(v) for v in pair)
        and _marks(pair[:4])
        and _marks(pair[4:])
        and t is not None
        and t["returned"]
        and t["loaded"]
        and t["warm"]
        and not t["late"],
        "rt55u_codes",
    )


def _times(calls, key):
    return measure.percentiles(
        [c[key]["ns"] / 1e6 for c in calls if c[key] is not None]
    )


def _stats(rows):
    out = {"n": len(rows), "same": 0, "changed": 0, "unknown": 0}
    both = []
    for r in rows:
        out[
            ("same" if r["equal"] else "changed")
            if r["equal"] is not None
            else "unknown"
        ] += 1
        if all(r[k]["status"] == "ok" for k in "AB"):
            both.append((r["B"]["ns"] - r["A"]["ns"]) / 1e6)
    out["delta_ms"] = measure.percentiles(both, signed=True)
    for k in "AB":
        calls = [r[k] for r in rows]
        ok = [c for c in calls if c["status"] == "ok"]
        out[k] = dict(
            rpc={s: sum(c["status"] == s for c in calls) for s in RPC},
            rpc_ms=measure.percentiles([c["ns"] / 1e6 for c in ok]),
            replay_ms=measure.percentiles(
                [c["replay_ms"] for c in ok if c["replay_ms"] is not None]
            ),
            prepare_ms=_times(calls, "prepare"),
            native_ms=_times(calls, "native"),
            late=sum(c["native"] is not None and c["native"]["late"] for c in calls),
            delivered=sum(c["pair"] is not None for c in ok),
            **{
                name: sum(c[name] for c in calls)
                for name in ("base", "rates", "literal", "invalid")
            },
        )
    return out


def _views(items):
    pairs = [row["B"]["pair"] for row in items if row["B"]["pair"] is not None]
    out = {"n": len(items), "delivered": len(pairs)}
    for i, label in ((0, "plain"), (4, "lead160")):
        out[label] = dict(
            initial=sum(c[i] == 2 for c in pairs),
            caution=sum(c[i + 1] > 0 for c in pairs),
            formula=sum(c[i + 3] in (1, 2) for c in pairs),
            infinitive=sum(c[i + 3] in (3, 4) for c in pairs),
            literal_off=sum(c[i + 2 : i + 4] == [1, 2] for c in pairs),
            infinitive_off=sum(c[i + 2 : i + 4] == [1, 4] for c in pairs),
        )
    return out


def report(samples, rows, replica):
    require(
        type(replica) is int
        and replica in (1, 2)
        and type(rows) is list
        and len(rows) == len(samples) == 24
        and len({s.slot for s in samples}) == 24,
        "rt55u_population",
    )
    groups = {"requests": [], "controls": [], "off_literal": []}
    for n, row in enumerate(rows):
        i = n if replica == 1 else len(samples) - 1 - n
        s = samples[i]
        order = "AB" if (i + replica) % 2 else "BA"
        require(
            type(row) is dict
            and row.keys() == {"slot", "order", "A", "B", "equal"}
            and _int(row["slot"])
            and row["slot"] == s.slot
            and row["order"] == order
            and (row["equal"] is None or type(row["equal"]) is bool),
            "rt55u_order",
        )
        for a in "AB":
            _arm(a, row[a])
        if row["equal"] is not None:
            require(
                all(row[a]["status"] == "ok" and not row[a]["invalid"] for a in "AB"),
                "rt55u_equal",
            )
        if row["equal"]:
            require(
                all(row["A"][k] == row["B"][k] for k in ("base", "rates", "literal")),
                "rt55u_parity",
            )
        groups["requests" if s.request else "controls"].append(row)
        if s.slot in (82, 83, 162, 163):
            groups["off_literal"].append(row)
    return dict(
        overall=_stats(rows),
        after_first_pair=_stats(rows[1:]),
        views={k: _views(v) for k, v in groups.items()},
    )


def contrast(first, second):
    a, b = (r["observations"] for r in (first, second))
    require(
        first["identity"] == second["identity"]
        and first["replica"] == 1
        and second["replica"] == 2
        and len(a) == len(b) == 24,
        "rt55u_context",
    )
    result = dict(both=0, changed=0, only_first=0, only_second=0, absent=0)
    for x, y in zip(a, reversed(b), strict=True):
        require(
            x["slot"] == y["slot"] and x["order"] == y["order"][::-1], "rt55u_reverse"
        )
        p, q = x["B"]["pair"], y["B"]["pair"]
        if p is not None and q is not None:
            result["both"] += 1
            result["changed"] += p != q
        elif p is not None:
            result["only_first"] += 1
        elif q is not None:
            result["only_second"] += 1
        else:
            result["absent"] += 1
    return result
