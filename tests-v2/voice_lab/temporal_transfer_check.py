"""WK242. Cross-check sealed WK233 aggregates without fitting or observing again.

The caller authenticates the producer, SC2 reference and pinned files. Neither
individual windows nor coefficients can be reconstructed from these summaries.
"""

from functools import wraps
import math
import re

import adapt_eval as sc2
from experiment import Invalid, require
from hybrid_run import encode
import profile_stage as stage
import temporal_held as held
import temporal_name as name

SIZES = dict(tune=348, guard=576, holdout=280, hf2=512, wn4=384)


def _guard(reason):
    def decorate(f):
        @wraps(f)
        def checked(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except (LookupError, TypeError, AttributeError, ValueError, OverflowError):
                raise Invalid(reason) from None

        return checked

    return decorate


def _digest(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}", s)


def _count(v, n, minimum=0):
    return type(v) is int and minimum <= v <= n


def _finite(x):
    return type(x) is float and math.isfinite(x)


def _metrics(data, prior):
    # SC2 and WK233 use the very same valid windows, not the same crossings.
    for current, base in [
        (data["by_role"], prior["by_role"]),
        *((data["by_voice"][k], v) for k, v in prior["by_voice"].items()),
    ]:
        require(current.keys() == base.keys(), "wk233_roles")
        for role, ref in base.items():
            hits = current[role]["crossings"]
            n, valid = ref["n"], ref["valid"]
            require(_count(hits, valid), "wk233_hits")
            expected = dict(
                n=n,
                valid=valid,
                no_onset=n - valid,
                crossings=hits,
                pct=round(100 * hits / n, 4) if n else None,
                valid_pct=round(100 * hits / valid, 4) if valid else None,
            )
            if role == "initial":
                expected.update(
                    missed_no_onset=n - valid, missed_with_onset=valid - hits
                )
            require(encode(current[role]) == encode(expected), "wk233_metrics")
        require(
            current["controls"]["crossings"]
            == sum(current[k]["crossings"] for k in name.sc2.ROLES[1:]),
            "wk233_controls",
        )
    require(
        data["by_voice"].keys() == prior["by_voice"].keys()
        and all(
            v["crossings"] == sum(c[k]["crossings"] for c in data["by_voice"].values())
            for k, v in data["by_role"].items()
        ),
        "wk233_voices",
    )


@_guard("wk233_training")
def training(raw: bytes, identity, prior):
    doc = stage.record(raw, "wk233_json")
    r = doc["report"]
    pairs, folds = r["pairs"]["valid"], r["oof"]["folds"]
    old = prior["fit"]
    cut, fingerprint = r["calibration"]["cut"], r["model"]["sha256"]
    width = name.WIDTH + 2
    require(
        _finite(cut) and _digest(fingerprint) and _count(pairs, 576, 1),
        "wk233_parameters",
    )
    require(len(folds) == len(old["oof"]["folds"]) == 12, "wk233_folds")
    for f, ref in zip(folds, old["oof"]["folds"], strict=True):
        spec = {
            k: ref[k] for k in ("voice", "template_bin", "train", "train_valid", "test")
        }
        require(
            _finite(f["cut"])
            and _count(f["valid_pairs"], min(288, pairs, f["train_valid"] // 2), 1)
            and encode(f)
            == encode(dict(**spec, cut=f["cut"], valid_pairs=f["valid_pairs"])),
            "wk233_fold",
        )
    # Each complete pair shares a voice and template bin, hence appears
    # in (3-1)*(4-1) outer training sets.
    require(sum(f["valid_pairs"] for f in folds) == 6 * pairs, "wk233_pairs")
    for table, extra in (
        (r["oof"]["selected"], set()),
        (r["training"], set()),
        (r["calibration"], {"cut"}),
    ):
        require(table.keys() == old["training"].keys() | extra, "wk233_metrics")
        _metrics(table, old["training"])
    expected = dict(
        schema="nexa-temporal-name-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        recipe=name.recipe(),
        pairs=dict(total=576, valid=pairs),
        oof=dict(selected=r["oof"]["selected"], folds=folds),
        calibration=r["calibration"],
        selection=dict(name=name.NAME, cut=cut),
        training=r["training"],
        model=dict(
            name=name.NAME,
            sha256=fingerprint,
            coefficients=width,
            parameter_bytes=8 * width,
        ),
    )
    expected_doc = dict(
        identity=identity,
        graph=prior["encoder"],
        training=prior["training"],
        features=sc2.FEATURES,
        valid=prior["valid"],
        report=expected,
    )
    require(raw == encode(expected_doc), "wk233_training")


def _percentiles(p, n, *, delta=False):
    require(
        set(p) == {"n", "p50", "p95", "p99"} and _count(p["n"], n, n), "wk233_quantiles"
    )
    last, value = 0, None
    for q in (50, 95, 99):
        rank, x = (n * q + 99) // 100, p[f"p{q}"]
        if n:
            valid = (
                type(x) is int and x % 80 == 0
                if delta
                else _finite(x) and x >= 0 and x == round(x, 2)
            )
            require(
                valid and (not last or x >= value) and (rank != last or x == value),
                "wk233_quantiles",
            )
        else:
            require(x is None, "wk233_quantiles")
        last, value = rank, x


def _window(window, n):
    counts = [window[k] for k in ("no_anchor", "short_tail", "decisions")]
    require(all(_count(x, n) for x in counts) and sum(counts) == n, "wk233_window")
    return counts[-1]


def _decisions(k, report, n):
    if k == "hf2":
        summary = report["summary"]
        a = summary["anchors"]
        valid = _window(dict(a, decisions=a["decided"]), n)
        require(
            _count(report["cases"], n, n)
            and _count(summary["prefix"]["n"], valid, valid)
            and all(_count(a[t], n) for t in ("positive", "negative", "zero"))
            and a["positive"] + a["negative"] + a["zero"] == valid,
            "wk233_hf",
        )
        return valid
    panel = report["groups"]["all"]
    require(_count(panel["n"], n, n), "wk233_size")
    return _window(panel["window"], n)


@_guard("wk233_budget")
def budget(cost, groups):
    times = cost["groups"]
    require(
        set(cost) == {"setup", "groups", "max_rss_kib"}
        and set(cost["setup"]) == {"load", "features", "fit"}
        and _count(cost["max_rss_kib"], 2**63 - 1, 1)
        and times.keys() == groups.keys() == SIZES.keys(),
        "wk233_budget",
    )
    for setup in cost["setup"].values():
        require(set(setup) == {"wall_ms", "cpu_ms"}, "wk233_setup")
        for q in setup.values():
            _percentiles(q, 1)
    for k, n in SIZES.items():
        d = times[k]
        valid = _decisions(k, groups[k], n)
        ns = ("first_ns", "first_valid_ns", "warm_p95_ns")
        require(
            set(d) == {*ns, "all_ms", "warm_valid_ms"}
            and valid >= 2
            and all(_count(d[t], 2**63 - 1, 1) for t in ns)
            and (valid < n or d["first_ns"] == d["first_valid_ns"]),
            "wk233_clock",
        )
        _percentiles(d["all_ms"], n)
        _percentiles(d["warm_valid_ms"], valid - 1)
        require(
            d["warm_valid_ms"]["p95"] == round(d["warm_p95_ns"] / 1e6, 2),
            "wk233_budget",
        )
    return sorted(k for k, d in times.items() if d["warm_p95_ns"] > 80_000_000)


_STATES = ("missing", "premature", "late")
# Use the producer's empty aggregate to keep the exact set of counters.
_EMPTY = held._group([], {}, {}, {})
_FIELDS = _EMPTY["p12"].keys() - {"timely_from_onset_ms"}


def _panel(g):
    n = g["n"]
    require(
        g.keys() == _EMPTY.keys()
        and _count(n, 384)
        and all(g[k].keys() == v.keys() for k, v in _EMPTY.items() if k != "n"),
        "wk233_panel",
    )
    p12, w, runs, pair = g["p12"], g["window"], g["p12_gate_runs"], g["paired"]
    decisions = _window(w, n)
    require(
        _count(w["left_padded"], decisions)
        and _count(w["tied_margin"], decisions)
        and all(_count(x, 2**63 - 1) for x in runs.values())
        and runs["total"] - runs["extra"] == p12["any"]
        and runs["repeated_waves"] <= min(p12["any"], runs["extra"])
        and bool(runs["repeated_waves"]) == bool(runs["extra"]),
        "wk233_runs",
    )
    for arm in held.grid.ARMS:
        a = g[arm]
        require(
            all(_count(a[k], n) for k in _FIELDS),
            "wk233_counts",
        )
        _percentiles(a["timely_from_onset_ms"], a["timely"])
        gain, lost = a["timely_gained"], a["timely_lost"]
        require(
            a["any"] + a["missed"] == n
            and a["timely"] + a["premature"] + a["late"] == a["any"]
            and a["any"] - p12["any"] == a["any_added"] - a["any_removed"]
            and a["any_added"] <= min(a["any"], p12["missed"])
            and a["timely"] - p12["timely"] == gain - lost
            and gain <= min(a["timely"], n - p12["timely"])
            and gain == sum(a[f"timely_from_{s}"] for s in _STATES)
            and lost == sum(a[f"timely_to_{s}"] for s in _STATES)
            and a["timely_from_missing"] <= a["any_added"]
            and a["timely_to_missing"] <= a["any_removed"]
            and all(
                a[f"timely_from_{s}"] <= p12[s]
                and a[f"timely_to_{s}"] <= a[s + "_added"] <= a[s]
                for s in _STATES[1:]
            ),
            "wk233_changes",
        )
    _percentiles(pair["delta_ms"], pair["both"], delta=True)
    require(
        all(_count(x, n) for k, x in pair.items() if k != "delta_ms")
        and pair["both"]
        == pair["p12_first"] + pair["adapted_first"] + pair["same_frame"]
        == g["intersection"]["any"]
        and pair["neither"] == g["union"]["missed"]
        and pair["p12_only"]
        == g["adapted"]["any_removed"]
        == g["intersection"]["any_removed"]
        and pair["adapted_only"] == g["adapted"]["any_added"] == g["union"]["any_added"]
        and pair["both_timely"] == p12["timely"] - g["adapted"]["timely_lost"]
        and g["adapted"]["any"] <= decisions - w["tied_margin"]
        and not any(
            p12[k] for k in _FIELDS - {"any", "missed", "timely", "premature", "late"}
        )
        and not g["union"]["any_removed"]
        and not g["intersection"]["any_added"],
        "wk233_pair",
    )
    # The union and intersection order the original first crossings.
    # Each wave thus contributes the same two states across these two arms.
    a, u, i = g["adapted"], g["union"], g["intersection"]
    require(
        all(p12[k] + a[k] == u[k] + i[k] for k in _FIELDS)
        and not u["timely_from_premature"]
        and not u["timely_to_late"]
        and not i["timely_from_late"]
        and not i["timely_to_premature"]
        and not i["premature_added"]
        and not i["unsafe_advance"]
        and a["unsafe_advance"] <= pair["adapted_first"],
        "wk233_crossings",
    )
    # Quantiles are not additive. All remaining values partition by the same keys.
    fields = (g[k] for k in _EMPTY if k != "n")
    return [n] + [x for d in fields for _, x in sorted(d.items()) if type(x) is int]


def _partition(total, parts):
    require(total == [sum(v) for v in zip(*parts, strict=True)], "wk233_partition")


@_guard("wk233_held")
def wn4(report):
    g = report["groups"]
    header = dict(
        schema="nexa-synthetic-wk233-held-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        cases=384,
        bank=dict(
            manifest_sha256=held.HELD,
            producer=held.PRODUCER,
            order_sha256=held.held.ORDER,
        ),
    )
    splits = (
        ("by_family", held.FAMILIES, 48, "all"),
        ("by_direct_family", held.FAMILIES, 8, "direct"),
        ("by_profile", held.PROFILES, 192, "all"),
        ("by_voice", range(4), 96, "all"),
    )
    others = {"results_sha256", "groups", "blockers", *(k for k, *_ in splits)}
    require(
        _digest(report["results_sha256"])
        and encode({k: v for k, v in report.items() if k not in others})
        == encode(header),
        "wk233_held",
    )
    partitions = (
        ("directed_veto", ("negated", "cancel")),
        ("addressed", ("direct", "directed_veto")),
        ("unaddressed", ("quoted", "rival", "unnamed")),
        ("all", ("addressed", "unaddressed")),
        ("all", ("above_eight_seconds", "within_eight_seconds")),
    )
    names = {"all", "off_request", *(k for _, parts in partitions for k in parts)}
    require(
        g.keys() == names and all(g[role]["n"] == 64 for role in held.ROLES),
        "wk233_roles",
    )
    totals = {k: _panel(v) for k, v in g.items()}
    for total, parts in partitions:
        _partition(totals[total], [totals[k] for k in parts])
    for key, labels, size, total in splits:
        cells = report[key]
        require(
            set(cells) == set(map(str, labels))
            and all(v["n"] == size for v in cells.values()),
            "wk233_strata",
        )
        _partition(totals[total], [_panel(v) for v in cells.values()])
    require(
        encode(g["off_request"]) == encode(report["by_direct_family"]["off"]),
        "wk233_off",
    )
    require(
        report["blockers"] == {a: held._blockers(g, a) for a in sc2.ARMS}, "wk233_veto"
    )


@_guard("wk233_sc")
def controls(groups):
    """Recompute the inherited SC2 vetoes using each bank's own grader."""
    for k in sc2.SPLITS:
        row = groups[k]
        require(all(row[f] is flag for f, flag in sc2.BASE.items()), "wk233_sc")
        if k == "hf2":
            changes = row["summary"]["full"]["paired"]
            expected = {
                a: sc2.adapt_score._blockers(changes[a])
                for a in sc2.adapt_score.CANDIDATES
            }
        else:
            expected = {a: held.grid._blockers(k, row["groups"], a) for a in sc2.ARMS}
        require(row["blockers"] == expected, "wk233_sc")
