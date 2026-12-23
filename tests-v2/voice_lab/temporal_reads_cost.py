"""HX918. Synthetic per-PCM costs from already authenticated HX905/HX906 reads.

WLA rows follow execution order. WT453 restores both Nano maps to first use
within each contiguous whole-frame batch. Its process CPU clocks are batch
totals, and one load serves both passes. WLA load clocks stay in the caller's
sealed CP216 envelopes. Neither CPU reader measures actual queueing or GPU
time. Waits are separate hypotheses applied to per-read wall time only.
At each wait, empty (after trimming), available and timeout partition the
eligible digests. An empty result is never counted again as a timeout.
"""

from collections import Counter
from itertools import batched
import math
import re
from types import SimpleNamespace

import ct2_reads
from experiment import require
from measure import words
import resume_cost as cost
from voice_design_words import _valid_text

_ORDERS = ("forward", "reverse")
_WAITS = (0, 100, 300, 800, 1500, 1800)
_BUDGET = 1800
_MS = 1_000_000


def _fields(data, keys):
    return (
        type(data) is dict
        and data.keys() == set(keys)
        and all(type(k) is str for k in data)
    )


def _same(data, expected):
    # Metrics here contain only string-keyed dictionaries and integer counters.
    if type(expected) is dict:
        return _fields(data, expected) and all(
            _same(data[k], v) for k, v in expected.items()
        )
    return type(data) is int and data == expected


def _schedule(column, keys):
    require(
        type(column) is dict
        and all(type(k) is str for k in column)
        and list(column) == keys,
        "hx918_order",
    )


def _sizes(keys, wla):
    require(
        type(keys) is list
        and 1 <= len(keys) <= 4608
        and all(type(k) is str and re.fullmatch("[a-f0-9]{64}", k) for k in keys)
        and len(set(keys)) == len(keys),
        "hx918_keys",
    )
    require(_fields(wla, _ORDERS), "hx918_wla")
    _schedule(wla["forward"], keys)
    _schedule(wla["reverse"], keys[::-1])
    sizes = {}
    for key in keys:
        first = wla["forward"][key]
        require(
            type(first) is dict
            and type(first.get("samples")) is int
            and 0 < first["samples"] <= 112000,
            "hx918_samples",
        )
        sizes[key] = first["samples"]
        # The authenticated caller supplies both WT102 orders. Cross-check lengths here.
        size = SimpleNamespace(size=sizes[key])
        for order in _ORDERS:
            ct2_reads._check(wla[order][key], key, size)
    return sizes


def _times(values):
    ordered = sorted(values)
    n = len(ordered)
    return dict(
        total=sum(ordered),
        **{
            f"p{q}": ordered[(n * q + 99) // 100 - 1] if n else None
            for q in (50, 95, 99)
        },
        max=ordered[-1] if n else None,
    )


def _nano_row(row):
    require(
        _fields(row, ("text", "latency_ms")) and _valid_text(row["text"]),
        "hx918_nano",
    )
    # Recover integer nanoseconds from WT453's wall_ns / 1_000_000.
    ms = row["latency_ms"]
    require(
        type(ms) is float and math.isfinite(ms) and 0 < ms < 2**63 / _MS,
        "hx918_clock",
    )
    # Require a unique integer preimage. Extremely large ns clocks can
    # project to the same float. Avoid rounding the scaled float twice.
    numerator, denominator = ms.as_integer_ratio()
    ns = (2 * numerator * _MS + denominator) // (2 * denominator)
    require(
        0 < ns < 2**63 and ns / _MS == ms and (ns - 1) / _MS < ms < (ns + 1) / _MS,
        "hx918_clock",
    )
    return dict(text=row["text"], wall_ns=ns)


def _pass(rows, stats):
    clocks = [r["wall_ns"] for r in rows.values()]
    times = _times(clocks)
    states = Counter("ok" if r["text"].strip() else "empty" for r in rows.values())
    require(
        type(stats) is dict
        and type(stats.get("cpu_ns")) is int
        and 0 <= stats["cpu_ns"] <= len(rows) * (2**63 - 1),
        "hx918_cpu",
    )
    expected = dict(
        states=dict(states),
        cpu_ns=stats["cpu_ns"],
        wall_ns=times["total"],
        latency_ns={q: times["p" + q] for q in ("50", "95", "99")},
        max_ns=times["max"],
        late=sum(t >= _BUDGET * _MS for t in clocks),
    )
    require(_same(stats, expected), "hx918_pass")
    return stats["cpu_ns"]


def _nano(keys, batches):
    require(
        type(batches) is list and len(batches) == (len(keys) + 221) // 222,
        "hx918_batches",
    )
    columns = {o: {} for o in _ORDERS}
    cpu = dict.fromkeys(_ORDERS, 0)
    loads, peaks = [], []
    fallbacks = 0
    for part, batch in zip(batched(keys, 222), batches, strict=True):
        require(type(batch) is tuple and len(batch) == 2, "hx918_batch")
        orders, metrics = batch
        require(
            _fields(orders, _ORDERS)
            and _fields(
                metrics,
                (
                    *_ORDERS,
                    "load_ns",
                    "rss_kib",
                    "diagnostics",
                    "differences",
                    "divergent",
                ),
            )
            and all(
                type(metrics[k]) is int and 0 < metrics[k] < 2**63
                for k in ("load_ns", "rss_kib")
            ),
            "hx918_metrics",
        )
        diag = metrics["diagnostics"]
        require(
            _fields(diag, ("errors", "non_eos_fallbacks"))
            and type(diag["errors"]) is int
            and diag["errors"] == 0
            and type(diag["non_eos_fallbacks"]) is int
            and diag["non_eos_fallbacks"] >= 0,
            "hx918_diagnostics",
        )
        for d in _ORDERS:
            _schedule(orders[d], list(part))
            rows = {k: _nano_row(r) for k, r in orders[d].items()}
            cpu[d] += _pass(rows, metrics[d])
            columns[d].update(rows)
        a, b = ([rows[k]["text"] for k in part] for rows in columns.values())
        changed = sum(x != y for x, y in zip(a, b, strict=True))
        status = sum(
            bool(x.strip()) != bool(y.strip()) for x, y in zip(a, b, strict=True)
        )
        require(
            _same(metrics["differences"], dict(text=changed, tokens=0, status=status))
            and _same(metrics["divergent"], changed),
            "hx918_differences",
        )
        fallbacks += diag["non_eos_fallbacks"]
        loads.append(metrics["load_ns"])
        peaks.append(metrics["rss_kib"])
    return (
        columns,
        cpu,
        dict(
            batches=len(loads),
            load_ns=_times(loads),
            max_rss_kib=max(peaks, default=None),
            non_eos_fallbacks=fallbacks,
        ),
    )


def _summary(columns, sizes, cpu=None):
    first, second = (columns[o] for o in _ORDERS)
    changes = (
        cost._stability(list(first.values()), list(second.values()))
        if cpu is None
        else dict(
            n=len(first),
            text_changed=sum(
                row["text"] != second[k]["text"] for k, row in first.items()
            ),
            words_changed=sum(
                words(row["text"]) != words(second[k]["text"])
                for k, row in first.items()
            ),
        )
    )
    result = dict(n=len(first), device="cpu", stability=changes)
    present = {}
    for d in _ORDERS:
        rows = columns[d]
        present[d] = {k for k, r in rows.items() if r["text"].strip()}
        if cpu is None:
            values = list(rows.values())
            timing = cost._times(values)
            timing.update(first=cost._times(values[:1]), rest=cost._times(values[1:]))
        else:
            timing = dict(
                n=len(rows),
                samples=sum(sizes[k] for k in rows),
                wall_ns=_times(r["wall_ns"] for r in rows.values()),
                cpu_ns=dict(total=cpu[d]),
            )
        result[d] = dict(**timing, empty=len(rows) - len(present[d]), waits_ms={})
    a, b = (present[d] for d in _ORDERS)
    changes.update(became_empty=len(a - b), became_nonempty=len(b - a), waits_ms={})
    for wait in _WAITS:
        available = {}
        for d in _ORDERS:
            available[d] = {
                k
                for k in present[d]
                if columns[d][k]["wall_ns"] < (_BUDGET - wait) * _MS
            }
            result[d]["waits_ms"][str(wait)] = dict(
                available=len(available[d]), timeout=len(present[d]) - len(available[d])
            )
        a, b = (available[d] for d in _ORDERS)
        changes["waits_ms"][str(wait)] = dict(
            both=len(a & b),
            forward_only=len(a - b),
            reverse_only=len(b - a),
            neither=len(first) - len(a | b),
        )
    return result


def report(keys, wla, nano):
    """Count each digest once per direction, never each delivery as another read."""
    sizes = _sizes(keys, wla)
    compatible = [k for k in keys if sizes[k] % 1280 == 0]
    columns, cpu, resources = _nano(compatible, nano)
    return dict(
        n=len(keys),
        synthetic_only=True,
        production_authorized_by_report=False,
        budget_ms=_BUDGET,
        queue_cost_measured=False,
        wla=dict(**_summary(wla, sizes), load_ns=None),
        nano=dict(
            **_summary(columns, sizes, cpu),
            **resources,
            excluded_partial_frame=len(keys) - len(compatible),
        ),
    )
