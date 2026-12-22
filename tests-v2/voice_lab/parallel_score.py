"""RV394. One synthetic RT55 traversal, with a concurrent fourth reader in B.

The driver verifies audio, model identities and RV377 before calling report.
A missing probe after launch need not be late. Only the acquisition clock
can distinguish a late native return from failure or an unusable REVIEW.
All four codes describe the surface of a reading, never a user's intent.
These synthetic counts provide no anonymity. The fixed schedule identifies
the single cold pair and its reported characteristics in each traversal.
"""

from experiment import require
from private_spanish_score import RPC, _marks

_ROW = {"slot", "order", "A", "B", "equal", "started", "marks", "probe_ns"}
_PRESENCE = {"peaks": "base", "rates": "rates", "literal": "literal", "pair": "pair"}
_COMPARE = ("core", *_PRESENCE)
_FLAGS = (*_PRESENCE.values(), "invalid")
_ARM = {"status", "ns", *_FLAGS}


def _codes(v):
    # Explicit silence [0, 0, 0, 0] is a measurement. None is absence.
    return v is None or (
        type(v) is list
        and len(v) == 4
        and all(type(n) is int and n >= 0 for n in v)
        and _marks(v)
    )


def _valid(arm):
    return arm["status"] == "ok" and not arm["invalid"]


def _check(row, slot, order):
    require(
        type(row) is dict
        and row.keys() == _ROW
        and type(row["slot"]) is int
        and row["slot"] == slot
        and type(row["order"]) is str
        and row["order"] == order,
        "rv394_order",
    )
    a, b, equal = row["A"], row["B"], row["equal"]
    for arm in (a, b):
        require(
            type(arm) is dict
            and arm.keys() == _ARM
            and type(arm["status"]) is str
            and arm["status"] in RPC
            and type(arm["ns"]) is int
            and arm["ns"] > 0
            and all(type(arm[k]) is bool for k in _FLAGS)
            # Transport errors carry no message to validate or project.
            and (arm["status"] == "ok" or not any(arm[k] for k in _FLAGS))
            and (not arm["rates"] or arm["base"])
            and (not (arm["literal"] or arm["pair"]) or arm["rates"]),
            "rv394_arm",
        )
    if _valid(a) and _valid(b):
        require(
            type(equal) is dict
            and equal.keys() == set(_COMPARE)
            and all(type(x) is bool for x in equal.values()),
            "rv394_equal",
        )
        for field, key in _PRESENCE.items():
            # Different presence is a change. Two absent fields are identical.
            if not (a[key] and b[key]):
                require(equal[field] == (a[key] == b[key]), "rv394_parity")
    else:
        require(equal is None, "rv394_equal")

    started, ns, marks = row["started"], row["probe_ns"], row["marks"]
    require(_codes(marks), "rv394_marks")
    require(
        type(started) is bool
        and (type(ns) is int and 0 < ns <= b["ns"] if started else ns is None)
        and (marks is None or (started and _valid(b) and b["rates"])),
        "rv394_probe",
    )


def _times(ns):
    """Signed nearest ranks in integer nanoseconds, including the veto boundary."""
    values = sorted(ns)
    n = len(values)
    return {
        "n": n,
        **{f"p{q}": values[(n * q - 1) // 100] if n else None for q in (50, 95, 99)},
    }


def _calls(rows, arm):
    calls = [row[arm] for row in rows]
    # Invalid replies may have well-formed fields. Count the attempt and
    # its cost, but only a usable reply contributes reader coverage.
    valid = [c for c in calls if _valid(c)]
    return dict(
        rpc={s: sum(c["status"] == s for c in calls) for s in RPC},
        ns=_times(c["ns"] for c in calls),
        **{k: sum(c[k] for c in valid) for k in _PRESENCE.values()},
        invalid=sum(c["invalid"] for c in calls),
    )


def _panel(rows, expected):
    paired = [r for r in rows if r["equal"] is not None]
    delivered = [r for r in rows if r["marks"] is not None]
    missed = [r for r in rows if r["started"] and r["marks"] is None]
    same = sum(all(r["equal"].values()) for r in paired)
    reference = dict(
        same=0, changed=0, missing_expected=0, missing_actual=0, both_absent=0
    )
    for row in rows:
        x, y = expected[row["slot"]], row["marks"]
        if x is None:
            reference["both_absent" if y is None else "missing_expected"] += 1
        elif y is None:
            reference["missing_actual"] += 1
        else:
            reference["same" if x == y else "changed"] += 1
    return dict(
        n=len(rows),
        A=_calls(rows, "A"),
        B=_calls(rows, "B"),
        delta_ns=_times(r["B"]["ns"] - r["A"]["ns"] for r in paired),
        same=same,
        changed=len(paired) - same,
        unknown=len(rows) - len(paired),
        differences={k: sum(not r["equal"][k] for r in paired) for k in _COMPARE},
        lost={
            k: sum(r["A"][k] and not r["B"][k] for r in paired)
            for k in _PRESENCE.values()
        },
        gained={
            k: sum(r["B"][k] and not r["A"][k] for r in paired)
            for k in _PRESENCE.values()
        },
        started=sum(r["started"] for r in rows),
        not_started=sum(not r["started"] for r in rows),
        probe_ns=_times(r["probe_ns"] for r in rows if r["started"]),
        delivered=len(delivered),
        missing=len(rows) - len(delivered),
        started_without_marks=len(missed),
        started_without_marks_on_valid_rates=sum(
            _valid(r["B"]) and r["B"]["rates"] for r in missed
        ),
        blank=sum(r["marks"][0] == 0 for r in delivered),
        surface=dict(
            initial=sum(r["marks"][0] == 2 for r in delivered),
            caution=sum(r["marks"][1] != 0 for r in delivered),
            formula=sum(r["marks"][3] in (1, 2) for r in delivered),
            infinitive=sum(r["marks"][3] in (3, 4) for r in delivered),
        ),
        rv377=reference,
    )


def _veto(overall, warm):
    reasons = [s for s in RPC if s != "ok" and any(overall[k]["rpc"][s] for k in "AB")]
    if any(overall[k]["invalid"] for k in "AB"):
        reasons.append("invalid")
    if overall["not_started"]:
        reasons.append("saturation")
    reasons.extend("changed_" + k for k in _COMPARE if overall["differences"][k])
    if overall["rv377"]["changed"] or overall["rv377"]["missing_expected"]:
        reasons.append("rv377")
    if overall["delivered"] < 22:
        reasons.append("coverage")
    median = warm["delta_ns"]["p50"]
    if median is not None and median > 500_000_000:
        reasons.append("warm_delta")
    return reasons


def report(samples, rows, replica, expected) -> dict:
    """Count all RPC attempts. Compute B−A only on comparable response pairs."""
    require(
        type(replica) is int
        and replica in (1, 2)
        and type(samples) in (tuple, list)
        and type(rows) is list
        and len(samples) == len(rows) == 24
        and all(
            type(getattr(s, "slot", None)) is int
            and s.slot >= 0
            and type(getattr(s, "request", None)) is bool
            for s in samples
        )
        and sum(s.request for s in samples) == 12,
        "rv394_population",
    )
    slots = [s.slot for s in samples]
    require(slots == sorted(set(slots)), "rv394_population")
    require(
        type(expected) is dict
        and all(type(k) is int for k in expected)
        and expected.keys() == set(slots)
        and all(_codes(c) for c in expected.values()),
        "rv394_expected",
    )
    requests, controls = [], []
    for n, row in enumerate(rows):
        # Match RT55's _agenda without loading the UDS client or opening PCM.
        i = n if replica == 1 else len(samples) - 1 - n
        s = samples[i]
        _check(row, s.slot, "AB" if (i + replica) % 2 else "BA")
        (requests if s.request else controls).append(row)
    overall = _panel(rows, expected)
    warm = _panel(rows[1:], expected)
    return dict(
        overall=overall,
        cold=_panel(rows[:1], expected),
        warm=warm,
        requests=_panel(requests, expected),
        controls=_panel(controls, expected),
        veto=_veto(overall, warm),
    )
