"""RT101-B. Measure two serial SpanishReader passes over synthetic PCM.

Each pass prepares a fresh reader and visits every scheduled position once.
The clocks surround prepare or compare only. CPU and peak RSS are process
metrics, so the high-water mark includes earlier work in this process.

Offline only. Keep pairs even past 210 ms and distinguish equality, where
the live deadline check already expires. Neither RPC eligibility (including
the 64000-sample cap), scheduling, consent nor actions are simulated here.
The caller must authenticate FT97 inputs before measuring. PCM format and
the inventory digest alone cannot establish the source of a waveform.
"""

from pathlib import Path
import resource
import sys
import time

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
from nexa_ml import review, review_spanish as spanish
from nexa_ml.trial_voice import _canonical


ORDERS = ("forward", "reverse")
BUDGET_NS = 210_000_000
PREPARE_BUDGET_NS = 1_000_000_000
SLOTS = 1536


def _identity(row):
    require(type(row) is tuple and len(row) == 2, "rt101b_row")
    slot, x = row
    require(
        type(slot) is int
        and 0 <= slot < SLOTS
        and type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and x.ndim == 1
        and x.flags.c_contiguous
        and not x.flags.writeable
        and spanish.MIN_SAMPLES <= x.size <= spanish.MAX_SAMPLES,
        "rt101b_pcm",
    )
    return slot, x.size, sha(x)


def _catalog(rows):
    require(
        spanish.RECIPE == "es-rnnt-160-v1"
        and (spanish.MIN_SAMPLES, spanish.MAX_SAMPLES) == (5120, 109440)
        and review._SPANISH_MAX_S == BUDGET_NS / 1e9
        and review._SPANISH_PREPARE_MAX_S == PREPARE_BUDGET_NS / 1e9,
        "rt101b_recipe",
    )
    require(type(rows) is list and 0 < len(rows) <= SLOTS, "rt101b_schedule")
    catalog = []
    for row in rows:
        item = _identity(row)
        require(not catalog or item[0] > catalog[-1][0], "rt101b_position")
        require(_canonical(row[1]), "rt101b_s16")
        catalog.append(item)
    return catalog


def _receipt(catalog, passes):
    return dict(
        schema="rt101-compute-v1",
        requires_synthetic_source=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        rpc_limits_applied=False,
        recipe=spanish.RECIPE,
        n=len(catalog),
        catalog_sha256=sha(encode(catalog)),
        prepare_budget_ns=PREPARE_BUDGET_NS,
        budget_ns=BUDGET_NS,
        passes=passes,
    )


def _result(load, peak, records):
    return dict(
        load=load,
        peak_rss_kib=peak,
        failed=sum(r["status"] == "failed" for r in records),
        over_budget=sum(r["wall_ns"] > BUDGET_NS for r in records),
        at_budget=sum(r["wall_ns"] == BUDGET_NS for r in records),
        rows=records,
    )


def _positive(n):
    return type(n) is int and 0 < n < 1 << 63


def _times(obj):
    return _positive(obj["wall_ns"]) and _positive(obj["cpu_ns"])


def _check_record(record, item):
    slot, n, _ = item
    require(
        type(record) is dict
        and record.keys()
        == {"position", "samples", "wall_ns", "cpu_ns", "status", "codes"}
        and type(record["position"]) is type(record["samples"]) is int
        and (record["position"], record["samples"]) == (slot, n)
        and _times(record)
        and type(record["status"]) is str,
        "rt101b_record",
    )
    codes = record["codes"]
    if record["status"] == "failed":
        require(codes is None, "rt101b_unavailable")
        return
    require(
        record["status"] == "ok"
        and type(codes) is list
        and len(codes) == 8
        and spanish.Pair(
            n, spanish.Marks(*codes[:4]), spanish.Marks(*codes[4:])
        ).valid(),
        "rt101b_codes",
    )


def validate(data, rows):
    """Rebind the catalog and check the receipt without opening weights or inferring."""
    catalog = _catalog(rows)
    require(
        type(data) is dict
        and type(data.get("passes")) is dict
        and data["passes"].keys() == set(ORDERS),
        "rt101b_passes",
    )
    peak = 0
    checked = {}
    for order in ORDERS:
        result = data["passes"][order]
        require(
            type(result) is dict and {"load", "peak_rss_kib", "rows"} <= result.keys(),
            "rt101b_pass",
        )
        load, records = result["load"], result["rows"]
        require(
            type(load) is dict
            and load.keys() == {"wall_ns", "cpu_ns", "peak_rss_kib"}
            and _times(load)
            and _positive(load["peak_rss_kib"])
            and _positive(result["peak_rss_kib"])
            and peak <= load["peak_rss_kib"] <= result["peak_rss_kib"]
            and type(records) is list
            and len(records) == len(catalog),
            "rt101b_load",
        )
        peak = result["peak_rss_kib"]
        schedule = catalog if order == "forward" else reversed(catalog)
        for record, item in zip(records, schedule, strict=True):
            _check_record(record, item)
        checked[order] = _result(load, peak, records)
    # Canonical bytes distinguish True from 1, and 1.0 from 1.
    try:
        require(encode(data) == encode(_receipt(catalog, checked)), "rt101b_receipt")
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise Invalid("rt101b_receipt") from None
    return data


def _peak():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(_positive(rss), "rt101b_rss")
    return (rss + 1023) // 1024 if sys.platform == "darwin" else rss


def _timed(operation, *args):
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    try:
        value = operation(*args, stop=lambda: False)
    except Exception:
        raise Invalid("rt101b_native") from None
    elapsed = dict(
        wall_ns=time.perf_counter_ns() - start, cpu_ns=time.process_time_ns() - cpu
    )
    require(_times(elapsed), "rt101b_clock")
    return value, elapsed


def _pass(directory, rows, catalog, order):
    try:
        reader = spanish.SpanishReader(directory)
        require(reader.ready is False, "rt101b_cold")
        ready, load = _timed(reader.prepare)
        require(ready is True and reader.ready is True, "rt101b_prepare")
    except Invalid:
        raise
    except Exception:
        raise Invalid("rt101b_native") from None
    load["peak_rss_kib"] = _peak()
    records = []
    schedule = range(len(catalog))
    for i in schedule if order == "forward" else reversed(schedule):
        slot, n, _ = catalog[i]
        require(
            len(rows) == len(catalog) and _identity(rows[i]) == catalog[i],
            "rt101b_changed",
        )
        row = rows[i]
        value, elapsed = _timed(reader.compare, row[1])
        require(reader.ready is True and _identity(row) == catalog[i], "rt101b_changed")
        codes = None
        if value is not None:
            require(
                type(value) is spanish.Pair and value.valid() and value.samples == n,
                "rt101b_pair",
            )
            codes = list(value.plain + value.lead160)
        records.append(
            dict(
                position=slot,
                samples=n,
                status="ok" if codes is not None else "failed",
                codes=codes,
                **elapsed,
            )
        )
    return _result(load, _peak(), records)


def compute(directory: Path, rows):
    """Measure both traversals, preserving duplicates, sparse positions and failures."""
    require(
        isinstance(directory, Path)
        and directory.anchor == "/"
        and ".." not in directory.parts
        and len(directory.parts) > 1,
        "rt101b_directory",
    )
    catalog = _catalog(rows)
    passes = {order: _pass(directory, rows, catalog, order) for order in ORDERS}
    return validate(_receipt(catalog, passes), rows)
