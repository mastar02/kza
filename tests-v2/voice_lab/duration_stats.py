"""RT101-T. Aggregate two offline comparisons by scheduled position.

Inputs come from duration_inputs.load and duration_compute.validate. Their
common PCM catalog binds the passes. Only the authenticated input inventory
knows population labels and partial geometry. Repeated PCM keeps all positions.

Time quantiles and budget counts cover all attempts in each direction.
Code counts compare successful reads, even late ones. A nonzero action is
only a diagnostic code. No live RPC, cancellation or effect is measured.
"""

from bisect import bisect_left

import duration_compute as bench
import duration_inputs as inputs
from experiment import Invalid, require


LIMITS = (*inputs._LIMITS, inputs.MAX_SAMPLES)


def _members(mapping, names, scheduled):
    require(type(mapping) is dict and mapping.keys() == set(names), "rt101t_groups")
    for ids in mapping.values():
        require(
            type(ids) is list
            and all(type(i) is int and 0 <= i < scheduled for i in ids)
            and ids == sorted(set(ids)),
            "rt101t_members",
        )


def _groups(info):
    suite, scheduled = info["suite"], info["scheduled"]
    require(
        type(suite) is str
        and suite in inputs._SPLITS
        and type(scheduled) is int
        and 0 < scheduled <= inputs.ft97.COUNTS[suite],
        "rt101t_suite",
    )
    population, excluded, groups = info["population"], info["excluded"], info["groups"]
    splits = tuple("split/" + s for s in inputs._SPLITS[suite])
    _members(population, ("request", "control", "off_literal", *splits), scheduled)
    _members(excluded, ("missing_wave", "no_clip", "too_short", "too_long"), scheduled)
    _members(
        groups, ("all", *population, "partial", "complete", *inputs.BANDS), scheduled
    )
    universe = list(range(scheduled))
    positions = groups["all"]
    eligible = set(positions)
    require(
        type(info["eligible"]) is int
        and 0 < info["eligible"] == len(positions)
        and sorted(population["request"] + population["control"]) == universe
        and set(population["off_literal"]) <= set(population["request"])
        and sorted(i for s in splits for i in population[s]) == universe
        and sorted(positions + [i for ids in excluded.values() for i in ids])
        == universe
        and sorted(groups["partial"] + groups["complete"]) == positions
        and all(
            groups[k] == [i for i in ids if i in eligible]
            for k, ids in population.items()
        ),
        "rt101t_partitions",
    )
    return groups


def _bind(info, data, positions):
    require(
        info["schema"] == "rt101-inputs-v1"
        and data["schema"] == "rt101-compute-v1"
        and info["synthetic_only"] is True
        and data["rpc_limits_applied"] is False
        and data["catalog_sha256"] == inputs.ft97.bank._pin(info["inventory_sha256"])
        and type(data["n"]) is int
        and data["n"] == len(positions)
        and type(data["budget_ns"]) is type(data["prepare_budget_ns"]) is int
        and data["budget_ns"] == bench.BUDGET_NS
        and data["prepare_budget_ns"] == bench.PREPARE_BUDGET_NS
        and data["passes"].keys() == set(bench.ORDERS),
        "rt101t_binding",
    )
    indexed, preparation, lengths = {}, {}, {}
    peak = 0
    for order in bench.ORDERS:
        run = data["passes"][order]
        rows, load = run["rows"], run["load"]
        require(
            type(rows) is list
            and len(rows) == len(positions)
            and bench._times(load)
            and bench._positive(load["peak_rss_kib"])
            and bench._positive(run["peak_rss_kib"])
            and peak <= load["peak_rss_kib"] <= run["peak_rss_kib"],
            "rt101t_load",
        )
        peak = run["peak_rss_kib"]
        preparation[order] = dict(
            wall_ns=load["wall_ns"],
            cpu_ns=load["cpu_ns"],
            before_budget=load["wall_ns"] < bench.PREPARE_BUDGET_NS,
            peak_rss_kib=load["peak_rss_kib"],
            pass_peak_rss_kib=peak,
        )
        schedule = positions if order == "forward" else reversed(positions)
        indexed[order] = {}
        for i, row in zip(schedule, rows, strict=True):
            n = lengths.setdefault(i, row["samples"])
            bench._check_record(row, (i, n, None))
            require(inputs.MIN_SAMPLES <= n <= inputs.MAX_SAMPLES, "rt101t_duration")
            indexed[order][i] = row
    bands = {name: [] for name in inputs.BANDS}
    for i, n in lengths.items():
        bands[inputs.BANDS[bisect_left(inputs._LIMITS, n)]].append(i)
    require(all(info["groups"][k] == ids for k, ids in bands.items()), "rt101t_bands")
    return indexed, preparation, lengths


def _ranks(values):
    ordered = sorted(values)
    n = len(ordered)
    # Nearest rank, including the maximum at the 100th percentile.
    return {
        label: ordered[(n * p - 1) // 100] if n else None
        for label, p in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))
    }


def _timely(row):
    return row["status"] == "ok" and row["wall_ns"] < bench.BUDGET_NS


def _pass(rows):
    codes = [r["codes"] for r in rows if r["status"] == "ok"]
    return dict(
        attempts=len(rows),
        wall_ns=_ranks(r["wall_ns"] for r in rows),
        cpu_ns=_ranks(r["cpu_ns"] for r in rows),
        failed=len(rows) - len(codes),
        ok=len(codes),
        ok_before_budget=sum(map(_timely, rows)),
        at_budget=sum(r["wall_ns"] == bench.BUDGET_NS for r in rows),
        over_budget=sum(r["wall_ns"] > bench.BUDGET_NS for r in rows),
        plain_lead160_disagree=sum(c[:4] != c[4:] for c in codes),
        plain_action_nonzero=sum(c[3] != 0 for c in codes),
        lead160_action_nonzero=sum(c[7] != 0 for c in codes),
        either_action_nonzero=sum(c[3] != 0 or c[7] != 0 for c in codes),
        action_disagree=sum(c[3] != c[7] for c in codes),
    )


def _summary(indexed, positions):
    forward = [indexed["forward"][i] for i in positions]
    reverse = [indexed["reverse"][i] for i in positions]
    pairs = list(zip(forward, reverse, strict=True))
    common = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
    return dict(
        n=len(pairs),
        forward=_pass(forward),
        reverse=_pass(reverse),
        paired=dict(
            both_ok=len(common),
            both_ok_before_budget=sum(_timely(a) and _timely(b) for a, b in common),
            both_failed=sum(a["status"] == b["status"] == "failed" for a, b in pairs),
            status_changed=sum(a["status"] != b["status"] for a, b in pairs),
            codes_changed=sum(a["codes"] != b["codes"] for a, b in common),
        ),
    )


def report(info, data):
    """Return counts and integer ns ranks. RSS is cumulative across the process."""
    try:
        groups = _groups(info)
        indexed, preparation, lengths = _bind(info, data, groups["all"])
        return dict(
            schema="rt101-stats-v1",
            suite=info["suite"],
            synthetic_only=info["synthetic_only"],
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            rpc_limits_applied=False,
            scheduled=info["scheduled"],
            eligible=info["eligible"],
            population={k: len(v) for k, v in info["population"].items()},
            excluded={k: len(v) for k, v in info["excluded"].items()},
            prepare_budget_ns=bench.PREPARE_BUDGET_NS,
            budget_ns=bench.BUDGET_NS,
            preparation=preparation,
            groups={k: _summary(indexed, ids) for k, ids in groups.items()},
            cumulative_samples={
                str(limit): _summary(
                    indexed, [i for i, n in lengths.items() if n <= limit]
                )
                for limit in LIMITS
            },
        )
    except (KeyError, TypeError, AttributeError, ValueError):
        raise Invalid("rt101t_format") from None
