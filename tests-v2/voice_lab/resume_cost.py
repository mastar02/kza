"""CR195-K. Cost and repeatability of frozen synthetic CPU command reads.

The caller binds the model, unique PCM inventory and receipts. Each traversal
keeps its own first read and excludes model loading from all read clocks. CPU
is process-wide. Stability compares validated f32 scores numerically and words
per PCM key, with no inference about decoder EOS or task success.
"""

import ct2_reads
from ct2_run import ARMS, ORDERS, SCHEDULE
from experiment import require
from factor_reads import SCORES
from measure import words

_HZ = 16_000
_CLOCKS = {"wall_ns": 1, "cpu_ns": 1, "worker_ms": 1_000_000}


def _grid(columns):
    # Serialized dictionaries may be sorted. Only traversal lists carry order.
    require(
        type(columns) is dict
        and columns.keys() == set(ORDERS)
        and all(
            type(order) is str
            and type(arms) is dict
            and arms.keys() == set(ARMS)
            and all(type(arm) is str for arm in arms)
            for order, arms in columns.items()
        ),
        "cr195_cost_grid",
    )


def _times(rows):
    """Nearest rank, then total clock / total audio rounded half up in ppm."""
    n = len(rows)
    samples = sum(row["samples"] for row in rows)
    audio_ns = samples * 1_000_000_000 // _HZ
    result = dict(n=n, samples=samples)
    for clock, scale in _CLOCKS.items():
        values = sorted(row[clock] for row in rows)
        total = sum(values)
        result[clock] = {
            "total": total,
            **{
                f"p{q}": values[(q * n + 99) // 100 - 1] if n else None
                for q in (50, 95, 99)
            },
            "max": values[-1] if n else None,
            "rtf_ppm": (total * scale * 1_000_000 + audio_ns // 2) // audio_ns
            if n
            else None,
        }
    return result


def _stability(forward, reverse):
    by_key = {r["key"]: r for r in reverse}
    changes = dict.fromkeys(SCORES, 0)
    text = tokens = scores = any_change = 0
    for a in forward:
        b = by_key[a["key"]]
        different = a["text"] != b["text"]
        text += different
        tokens += different and words(a["text"]) != words(b["text"])
        changed = False
        for field in SCORES:
            if a[field] != b[field]:
                changes[field] += 1
                changed = True
        scores += changed
        any_change += different or changed
    return dict(
        n=len(forward),
        text_changed=text,
        words_changed=tokens,
        scores_changed=scores,
        score_changes=changes,
        any_changed=any_change,
    )


def report(pcm, tapes, loads):
    """Return only integer aggregates. Empty rest has no quantiles or ratio."""
    _grid(tapes)
    _grid(loads)
    runs = {order: {} for order in ORDERS}
    for order, arm in SCHEDULE:
        load = loads[order][arm]
        require(type(load) is int and 0 < load < 2**63, "cr195_cost_load")
        rows = ct2_reads.validate(tapes[order][arm], pcm, order)
        runs[order][arm] = dict(
            load_ns=load,
            all=_times(rows),
            first=_times(rows[:1]),
            rest=_times(rows[1:]),
        )
    return dict(
        distinct_pcm=len(pcm),
        samples=sum(x.size for x in pcm.values()),
        runs=runs,
        stability={
            arm: _stability(tapes["forward"][arm], tapes["reverse"][arm])
            for arm in ARMS
        },
    )
