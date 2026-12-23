"""KS827. Resource census for one authenticated KS824 JSON traversal.

The caller binds the trace to its waves, fit and replica. Signal availability
counts 80 ms frames consumed at a complete close. Calculation is timed around
VAD, optional extraction and scoring. Process CPU can exceed wall time. No
end-to-end latency is inferred, and no signal time is subtracted.
"""

import math

from experiment import require
import ssl_window

_SIZES = {"ba1": 1204, "hf2": 512, "wn4": 384}
_FRAME_NS = 80_000_000
_RESOURCES = {"load_ns", "prepare_ns", "rss_kib", "fitting", "training", "evaluation"}
_TRACE = {"pcm", "p12", "vad", "tick", "score", "features"}


def _elapsed(pair):
    require(
        type(pair) is list
        and len(pair) == 2
        and type(pair[0]) is type(pair[1]) is int
        and pair[0] > 0
        and pair[1] >= 0,
        "ks827_elapsed",
    )
    return pair


def _stats(values):
    ordered = sorted(values)
    n = len(ordered)
    return dict(
        total=sum(ordered),
        max=ordered[-1] if n else None,
        **{f"p{p}": ordered[(n * p - 1) // 100] if n else None for p in (50, 95, 99)},
    )


def _cost(pairs):
    return dict(
        n=len(pairs),
        wall_ns=_stats(wall for wall, _ in pairs),
        cpu_ns=_stats(cpu for _, cpu in pairs),
    )


def _window(row):
    require(type(row) is dict and row.keys() == _TRACE, "ks827_trace")
    first, tick, p12 = row["vad"], row["tick"], row["p12"]
    limit = ssl_window.front.MAX_FRAMES
    require(
        (first is None or type(first) is int and 0 <= first < limit)
        and (p12 is None or type(p12) is int and 12 <= p12 <= limit),
        "ks827_frame",
    )
    end = None if first is None else first + 1 + ssl_window.AFTER
    if tick is None:
        # A P12 crossing at or after the required close proves enough frames.
        require(
            row["score"] is row["features"] is None
            and (end is None or p12 is None or p12 < end),
            "ks827_absent",
        )
    else:
        require(
            type(tick) is int
            and tick == end
            and tick <= limit
            and type(row["score"]) is float
            and math.isfinite(row["score"])
            and type(row["features"]) is str,
            "ks827_window",
        )
    return tick


def _bank(times, rows, n):
    require(
        type(times) is type(rows) is dict
        and len(times) == n
        and times.keys() == rows.keys()
        and all(type(k) is str and k for k in times)
        and all(type(k) is str for k in rows),
        "ks827_cases",
    )
    complete, ticks = [], []
    no_vad = 0
    for key, row in rows.items():
        pair = _elapsed(times[key])
        tick = _window(row)
        if tick is not None:
            complete.append(pair)
            ticks.append(tick)
        elif row["vad"] is None:
            no_vad += 1
    return dict(
        all=_cost(times.values()),
        complete=_cost(complete),
        signal_frames=dict(n=len(ticks), **_stats(ticks)),
        no_vad=no_vad,
        incomplete=n - len(ticks) - no_vad,
    )


def report(resources, trace):
    """Use strict wall p95 > 80 ms for both denominators in each bank.

    cold is training[0], the first timed training window after the tones.
    It is included in training, which is itself included in fitting. RSS is
    the acquisition process high-water mark in KiB on the Linux runner.
    """
    require(
        type(resources) is dict
        and resources.keys() == _RESOURCES
        and type(resources["evaluation"]) is type(trace) is dict
        and resources["evaluation"].keys() == trace.keys() == _SIZES.keys(),
        "ks827_inventory",
    )
    for k in ("load_ns", "prepare_ns", "rss_kib"):
        require(type(resources[k]) is int and resources[k] > 0, "ks827_resource")
    training = resources["training"]
    require(type(training) is list and len(training) == 2916, "ks827_training")
    train = _cost([_elapsed(pair) for pair in training])
    wall, cpu = _elapsed(resources["fitting"])
    require(
        train["wall_ns"]["total"] <= wall and train["cpu_ns"]["total"] <= cpu,
        "ks827_fitting",
    )
    banks, veto = {}, []
    for name, n in _SIZES.items():
        bank = _bank(resources["evaluation"][name], trace[name], n)
        banks[name] = bank
        for subset in ("all", "complete"):
            p95 = bank[subset]["wall_ns"]["p95"]
            if p95 is None:
                veto.append(f"{name}_no_complete")
            elif p95 > _FRAME_NS:
                veto.append(f"{name}_{subset}_p95")
    return dict(
        load_ns=resources["load_ns"],
        prepare_ns=resources["prepare_ns"],
        rss_kib=resources["rss_kib"],
        cold=dict(wall_ns=training[0][0], cpu_ns=training[0][1]),
        training=train,
        fitting=dict(wall_ns=wall, cpu_ns=cpu),
        banks=banks,
        veto=veto,
    )
