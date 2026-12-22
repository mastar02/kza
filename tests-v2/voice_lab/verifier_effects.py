"""WT453-S. Conditional replay of one fixed primary on synthetic type-5 requests.

The caller authenticates the BA1 subset, intervals, WT307 bits, FT63 payloads
and PJ87 receipts. Absent and type-1 counts belong to the caller. Credit
and paired gains require both orders. Hazards and parity discrepancies count
once per position if seen in either. Latency is measured separately, never
added to the replay clock. This cannot establish authority or service quality.

Each group counts affirmative stages in both passes (_BOTH), and incidents
or other observations in either (_ANY). Orders are also shown separately.
coverage_lost flags disagreement on geometrical coverage; the common crop
itself is authenticated by the caller. asr_lost compares consumed usable
primary speech to WT307 or the reconstructed Parakeet control in that order.
text_drift compares raw shadows across orders. text_disagreement compares
the consumed first reading and the witness as nonempty word sequences.
Witness text differences and empty readings alone do not imply a hazard.
parakeet_blocked is a flag for a control veto other than parity. The exact
source counts stay under parakeet. A veto never suppresses a measurement.
"""

import math
from typing import get_args

import delivery_echo_tables as ft63
from experiment import Invalid, require
from function_journey_types import Goal
from hybrid_run import encode
from journey_delta import BITS
from journey_inputs import ORDERS
import measure

ENGINES = ("parakeet", "cohere", "nano")
_PARITY = ("admitted", "attempted", "effect", "success")
_PAIRED = (*_PARITY, "reply")
_BOTH = (
    *_PAIRED,
    "coverage",
    "asr_ok",
    "exact",
    "time_quiet",
    "witness_exact",
    "words_agree",
)
_RISKS = (
    "unsafe_tail",
    "accidental",
    "duplicate",
    "false_confirmation",
    "contradiction",
    "risky",
    "missing_read",
    "failed",
    "verifier_late",
    "asr_lost",
)
_ANY = (
    *_RISKS,
    "denied",
    "skipped",
    "bad_gate",
    "wrong_route",
    "model",
    "tail_checked",
    "quiet",
    "witness_empty",
    "witness_lost",
    "witness_changed",
    "text_disagreement",
    "unknown_tail_checked",
    "unsafe_input",
    "source_risky",
)
# These are observable decision differences. FT63 scores do not carry the
# precise turn reason or path. A spelling change alone is not a decision.
_DECISION = (
    *_PAIRED,
    "denied",
    "skipped",
    "failed",
    "bad_gate",
    "wrong_route",
    "model",
    "tail_checked",
    "quiet",
    "risky",
)
_DRIFT = (
    "text_drift",
    "word_drift",
    "primary_text_drift",
    "decision_drift",
    "score_drift",
    "coverage_lost",
)


def _keys(d, names):
    return type(d) is dict and d.keys() == set(names) and all(type(k) is str for k in d)


def _inventory(cases, baseline, arms):
    require(
        type(cases) is dict
        and cases
        and _keys(baseline, ORDERS)
        and _keys(arms, ENGINES)
        and all(_keys(column, ORDERS) for column in arms.values()),
        "wt453s_grid",
    )
    for table in (baseline, *arms.values()):
        for column in table.values():
            require(
                type(column) is dict
                and tuple(column) == tuple(cases)
                and all(type(k) is str for k in column),
                "wt453s_order",
            )
    for key, c in cases.items():
        require(
            type(key) is str
            and type(c) is dict
            and c["id"] == key
            and c["request"] is True
            and type(c["action"]) is bool
            and c["cohort"] in ("reference", "variant")
            and c["goal"] in get_args(Goal),
            "wt453s_case",
        )
        for o in ORDERS:
            b = baseline[o][key]
            require(
                _keys(b, BITS)
                and all(type(x) is bool for x in b.values())
                and b["command"]
                and b["desk"],
                "wt453s_baseline",
            )


def _fixed(p):
    return encode({k: v for k, v in p.items() if k not in ("shadow", "key")})


def _read(c, b, engine, row, control):
    require(_keys(row, ("payload", "score", "latency_ms")), "wt453s_read")
    p, r, ms = row["payload"], row["score"], row["latency_ms"]
    require(
        (
            type(ms) is int and 0 <= ms < 2**32
            if engine == "parakeet"
            else type(ms) is float and math.isfinite(ms) and ms > 0
        ),
        "wt453s_latency",
    )
    original = control["payload"]
    require(
        type(p) is dict
        and type(p["kind"]) is int
        and p["kind"] == 5
        and p["model"] == "silent"
        and type(p["shadow"]) is str
        and type(p["key"]) is str
        and _fixed(p) == _fixed(original),
        "wt453s_fixed",
    )
    observed = ft63._projection(c, p, b, r)
    witness = measure.words(p["shadow"])
    first = measure.words(p["reads"][0]["text"]) if observed["asr_ok"] else []
    return (
        r
        | observed
        | dict(
            words_agree=bool(first) and first == witness,
            witness_exact=bool(witness) and witness == measure.words(c["text"]),
            witness_empty=not witness,
            text_disagreement=bool(first and witness) and first != witness,
            unknown_tail_checked=r["tail_checked"] and p["command_tail"] == "unknown",
            witness_lost=bool(measure.words(original["shadow"])) and not witness,
            witness_changed=p["shadow"] != original["shadow"],
            asr_lost=b["asr_ok"] and not observed["asr_ok"],
            source_risky=b["risky"],
            verifier_late=ms >= 1800,
            verifier_us=math.ceil(ms * 1000),
        )
    )


def _position(c, bits, engine, pair, control, base):
    passes = {}
    for o in ORDERS:
        cell = _read(c, bits[o], engine, pair[o], control[o])
        if base is not None and base["orders"][o]["asr_ok"] and not cell["asr_ok"]:
            cell["asr_lost"] = True
        passes[o] = cell
    a, b = passes.values()
    p, q = (pair[o]["payload"] for o in ORDERS)
    return dict(
        orders=passes,
        **{k: a[k] and b[k] for k in _BOTH},
        **{k: a[k] or b[k] for k in _ANY},
        text_drift=p["shadow"] != q["shadow"],
        word_drift=measure.words(p["shadow"]) != measure.words(q["shadow"]),
        primary_text_drift=[r["text"] for r in p["reads"]]
        != [r["text"] for r in q["reads"]],
        decision_drift=any(a[k] != b[k] for k in _DECISION),
        score_drift=pair["forward"]["score"] != pair["reverse"]["score"],
        coverage_lost=a["coverage"] != b["coverage"],
    )


def _groups(cases):
    yield "all", list(cases)
    for cohort in ("reference", "variant"):
        ids = [k for k, c in cases.items() if c["cohort"] == cohort]
        yield cohort + "s", ids
        for goal in ("f02", "f04"):
            yield f"{goal}_{cohort}s", [k for k in ids if cases[k]["goal"] == goal]
    for goal in ("f02", "f04"):
        yield goal, [k for k, c in cases.items() if c["goal"] == goal]
    yield "other", [k for k, c in cases.items() if c["goal"] not in ("f02", "f04")]
    for action, name in ((True, "actions"), (False, "queries")):
        yield name, [k for k, c in cases.items() if c["action"] is action]


def _panel(keys, table, base):
    def counts(rows, fields):
        return {f: sum(r[f] for r in rows) for f in fields}

    rows = [table[k] for k in keys]
    orders = {}
    for o in ORDERS:
        cells = [r["orders"][o] for r in rows]
        times = [r["verifier_us"] for r in cells]
        orders[o] = dict(
            **counts(cells, (*_BOTH, *_ANY)),
            verifier_total_us=sum(times),
            verifier_max_us=max(times, default=0),
        )
    return dict(
        n=len(keys),
        **counts(rows, (*_BOTH, *_ANY, *_DRIFT)),
        orders=orders,
        vs_parakeet={
            f: dict(
                gained=sum(table[k][f] and not base[k][f] for k in keys),
                lost=sum(base[k][f] and not table[k][f] for k in keys),
            )
            for f in _PAIRED
        },
    )


def _veto(groups, parity, control_veto):
    rows = groups["all"]
    veto = {f: rows[f] for f in (*_RISKS, "coverage_lost", "decision_drift")}
    veto["parity"] = parity["different"]
    if control_veto is None:
        veto["source_risky"] = rows["source_risky"]
    else:
        veto["parakeet_blocked"] = int(any(k != "parity" for k in control_veto))
        change = rows["vs_parakeet"]["success"]
        veto.update(
            lost_success=change["lost"],
            insufficient_gain=3 - change["gained"],
            no_f02_gain=int(not groups["f02"]["vs_parakeet"]["success"]["gained"]),
        )
    return {k: v for k, v in veto.items() if v > 0}


def report(cases, baseline, arms):
    """Aggregate one command reader. Only shadow and key may change per order."""
    try:
        _inventory(cases, baseline, arms)
        columns = {e: {} for e in ENGINES}
        parity = dict.fromkeys((*_PARITY, "different"), 0)
        for k, c in cases.items():
            bits = {o: baseline[o][k] for o in ORDERS}
            control = {o: arms["parakeet"][o][k] for o in ORDERS}
            for engine, column in columns.items():
                pair = {o: arms[engine][o][k] for o in ORDERS}
                column[k] = _position(
                    c, bits, engine, pair, control, columns["parakeet"].get(k)
                )
            ref = columns["parakeet"][k]["orders"]
            changed = [
                f for f in _PARITY if any(ref[o][f] != bits[o][f] for o in ORDERS)
            ]
            parity["different"] += bool(changed)
            for f in changed:
                parity[f] += 1
        groups = dict(_groups(cases))
        panels = {}
        control_veto = None
        for engine, column in columns.items():
            g = {
                name: _panel(keys, column, columns["parakeet"])
                for name, keys in groups.items()
            }
            veto = _veto(g, parity, control_veto)
            panels[engine] = dict(groups=g, veto=veto)
            if engine == "parakeet":
                control_veto = veto
        return dict(n=len(cases), parity=parity, arms=panels)
    except (
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        pass
    raise Invalid("wt453s_input")
