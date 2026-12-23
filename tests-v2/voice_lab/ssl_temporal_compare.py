"""KS849. Read back two synthetic temporal trials and pair them with KS824.

The unit is one waveform. Reversing the traversal checks reproducibility
and never doubles the sample count. Only the primary cut can pass a gate.
"""

from pathlib import Path

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import ssl_temporal_cuts as cuts
import ssl_temporal_deltas as deltas
import ssl_temporal_phases as phases
import ssl_temporal_run as run
import ssl_temporal_seals as seals
import ssl_transfer as transfer

_REPORT = "e9061cd9a9f5edc1bd06bf9e7c2f9c0372ac5d43994da3f5f8d5714b09cbf133"
_STATES = {"no_vad", "vad_no_cross", "premature", "late", "timely"}
_COVERAGE = _STATES | {"n", "reference", "union", "gained", "lost", "added", "advanced"}
_MATRIX = {"both", "lost", "gained", "neither"}
_PAIR = (
    _MATRIX
    | {"n", "control_n", "control_advanced", "control_delayed"}
    | {"control_" + k for k in _MATRIX}
)


def _previous(root, reference):
    pins = {k: dict(fit=run._FIT, json=v) for k, v in run._RUN.items()}
    report = run.banks.grid.sc2.artifact(root / "rc832mh1.json", _REPORT)
    fit, observations = transfer._read(root, run._BASE, pins, "mh")
    require(
        report["pins"] == pins
        and report["campaign"] == run._BASE
        and encode(fit) == encode(reference) == encode(report["fit"])
        and report["trace_sha256"] == sha(encode(observations["forward"]["trace"])),
        "ks849_reference",
    )
    return report, observations


def _counts(row, fields):
    require(
        type(row) is dict
        and row.keys() == fields
        and all(type(v) is int and v >= 0 for v in row.values())
        and row["n"] > 0
        and max(row.values()) <= row["n"],
        "ks849_counts",
    )


def _coverage(row):
    _counts(row, _COVERAGE)
    n, ref, union = row["n"], row["reference"], row["union"]
    gained, lost = row["gained"], row["lost"]
    added, advanced = row["added"], row["advanced"]
    early, timely, late = row["premature"], row["timely"], row["late"]
    changed = added + advanced
    fired = early + timely + late
    require(
        sum(row[k] for k in _STATES) == n
        and union == ref + gained - lost
        # Neither gains nor additions can be timely P12 rows. They can
        # overlap each other. A loss always advances P12 to a premature tick.
        and ref + max(gained, added) <= n
        and lost <= min(ref, early, advanced)
        and gained <= timely
        and gained + lost <= changed <= fired
        # A timely addition is a gain. Losses and additions are disjoint.
        and added + lost <= gained + early + late
        # On changed rows the union is the standalone tick. Only unchanged
        # rows can explain a difference in either direction.
        and union + early <= n
        and union - timely <= n - changed
        and timely - union <= fired - changed,
        "ks849_counts",
    )


def _exposure(a, b, p):
    # Both arms use the same P12 and single optional window. Exposure can
    # change only if P12 never crossed. A shift in either direction needs
    # a P12 crossing and exactly one of the two arms advancing it.
    earlier, later = p["control_advanced"], p["control_delayed"]
    added = a["added"] - p["control_lost"]
    advanced = a["advanced"] - later
    # A timely transition beyond the one-sided exposures must use a
    # shifted common exposure. It cannot reuse a row timely on both sides.
    shifted = sum(max(0, p[k] - p["control_" + k]) for k in ("lost", "gained"))
    require(
        0 <= added == b["added"] - p["control_gained"]
        and 0 <= advanced == b["advanced"] - earlier
        and added + advanced + earlier + later <= p["control_both"]
        and p["both"] + shifted <= p["control_both"]
        and p["control_neither"] <= p["neither"]
        and shifted <= earlier + later,
        "ks849_exposure",
    )


def _partitions(bank, rows, roles):
    require(rows["all"]["n"] == run.banks._SIZES[bank], "ks849_partition")
    for field in rows["all"]:
        c = {group: row[field] for group, row in rows.items()}
        require(
            c["all"] == c["requests"] + c["controls"]
            and c["controls"] == sum(c[role] for role in roles)
            and c["off"] <= c["requests"],
            "ks849_partition",
        )
        if bank == "ba1":
            require(
                c["off"] == c["off_tune"] + c["off_holdout"]
                and c["f02_holdout"] <= c["off_holdout"]
                and (
                    "f02" not in c or 0 <= c["f02"] - c["f02_holdout"] <= c["off_tune"]
                ),
                "ks849_partition",
            )


def _crosscheck(old, new, pairs):
    """Audit KS825 coverage against KS845 transitions on the same waves."""
    require(
        all(
            type(d) is dict and d.keys() == run.banks._SIZES.keys()
            for d in (old, new, pairs)
        ),
        "ks849_banks",
    )
    for bank, groups in old.items():
        now, cells = new[bank], pairs[bank]
        masks = run.banks.scopes._groups(bank, {}).keys()
        roles = run.banks.scopes._CONTROLS[bank]
        require(
            type(groups) is type(now) is type(cells) is dict
            and groups.keys() == now.keys() == masks
            and cells.keys() == masks | ({"f02"} if bank == "ba1" else set()),
            "ks849_groups",
        )
        for group, p in cells.items():
            _counts(p, _PAIR)
            require(p["n"] == sum(p[k] for k in _MATRIX), "ks849_counts")
            control = group == "controls" or group in roles
            require(
                p["control_n"] == sum(p["control_" + k] for k in _MATRIX)
                and p["control_advanced"] + p["control_delayed"] <= p["control_both"]
                and (group == "all" or p["control_n"] == (p["n"] if control else 0)),
                "ks849_exposure",
            )
            if group == "f02":
                continue  # Only the paired matrix has this global BA1 slice.
            a, b = groups[group], now[group]
            _coverage(a)
            _coverage(b)
            require(
                a["n"] == b["n"] == p["n"]
                and a["reference"] == b["reference"]
                and a["no_vad"] == b["no_vad"]
                and a["union"] == p["both"] + p["lost"]
                and b["union"] == p["both"] + p["gained"],
                "ks849_counts",
            )
            if control:
                _exposure(a, b, p)
        for rows in (groups, now, cells):
            _partitions(bank, rows, roles)


def _marginals(reports, pairs, side):
    # Coverage omits global F02 and the absolute any-time exposure counts.
    # WK266 and WK264 both report them independently of the paired matrices.
    def check(value, expected):
        require(type(value) is int and value == expected, "ks849_reports")

    def timely(row, n, hits):
        check(n, row["n"])
        check(hits, row["both"] + row[side])

    ba = reports["ba1"]
    for label, panel in (
        ("f02", ba["groups"]["f02"]),
        ("f02_holdout", ba["splits"]["holdout"]["f02"]),
        ("off", ba["groups"]["off"]),
        ("off_holdout", ba["splits"]["holdout"]["off"]),
        ("off_tune", ba["splits"]["tune"]["off"]),
    ):
        timely(pairs["ba1"][label], panel["n"], panel["union"]["timely"])
    for bank, roles in run.banks.scopes._CONTROLS.items():
        if bank != "ba1":
            grid = reports[bank]["summary"]
            timely(pairs[bank]["off"], grid["off"], grid["arms"]["union"]["timely_off"])
        for role in roles:
            row = pairs[bank][role]
            if bank == "ba1":
                panel = ba["by_control"][role]
                exposed = panel["union"]["any"]
            else:
                panel = reports[bank]["groups"][role]
                exposed = panel["arms"]["union"]["control_exposures"]
            check(panel["n"], row["control_n"])
            check(exposed, row["control_both"] + row["control_" + side])


def _panel(root, prior, obs, fit, old, targets, guard):
    cases = transfer.ssl_traces.validate(
        root, targets, obs["trace"], obs["order"], obs["reverse"]
    )
    require(prior["order"] == obs["order"], "ks849_order")
    base_cut = old["threshold"]
    reference = transfer._score(cases, prior["trace"], base_cut, guard)
    require(encode(reference) == encode(old), "ks849_previous")
    results = {
        label: transfer._score(cases, obs["trace"], fit["fitted"][k], guard)
        for label, k in (("strict", "cut"), ("diagnostic", "loose"))
    }
    primary = results["strict"]
    pairs = deltas.compare(
        cases, prior["trace"], obs["trace"], base_cut, primary["threshold"]
    )
    _crosscheck(reference["coverage"], primary["coverage"], pairs)
    try:
        _marginals(reference["reports"], pairs, "lost")
        _marginals(primary["reports"], pairs, "gained")
    except (KeyError, TypeError):
        raise Invalid("ks849_reports") from None
    return dict(**results, paired=pairs)


def _compare(root, campaign, pins):
    source = run._source()
    model = run.acq.net.inventory(root, "mh")
    corpus = transfer._corpus(root)
    ref = run._reference(root, corpus)
    fit, runs = seals.read(root, campaign, pins, source, corpus, ref)
    labels = phases.verify(root, fit)
    meets = cuts.passes(fit["fitted"])
    old, previous = _previous(root, ref)
    guard = transfer.ssl_guard.prepare(root)
    targets = run.acq._targets(root, corpus[0])
    times, panels = {}, {}
    for d, obs in runs.items():
        times[d] = transfer.ssl_timing.report(obs["resources"], obs["trace"])
        panels[d] = _panel(root, previous[d], obs, fit, old["strict"], targets, guard)
    require(encode(panels["forward"]) == encode(panels["inverse"]), "ks849_repeat")
    paths = transfer._paths(root, campaign, pins)
    paths.update(transfer._paths(root, run._BASE, old["pins"]))
    paths[root / "rc832mh1.json"] = _REPORT
    require(
        source == run._source()
        and model == run.acq.net.inventory(root, "mh")
        and corpus == transfer._corpus(root)
        and guard == transfer.ssl_guard.prepare(root)
        and targets == run.acq._targets(root, corpus[0])
        and all(
            p.resolve() == p and p.stat().st_nlink == 1 and exp.digest(p) == pin
            for p, pin in paths.items()
        ),
        "ks849_drift",
    )
    veto = [] if meets else ["internal_coverage"]
    veto.extend(panels["forward"]["strict"]["veto"])
    for d, row in times.items():
        veto.extend(f"{d}_{k}" for k in row["veto"])
    return dict(
        schema="nexa-synthetic-ks849-v1",
        **transfer._FLAGS,
        arm="mh",
        campaign=campaign,
        pins=pins,
        fit=fit,
        baseline=_REPORT,
        training=labels,
        internal_pass=meets,
        order={d: obs["order"] for d, obs in runs.items()},
        trace_sha256=sha(encode(runs["forward"]["trace"])),
        timings=times,
        **panels["forward"],
        veto=veto,
    )


def compare(root: Path, campaign: str, pins: dict):
    """Verify clocks, labels and replay parity even on a negative result."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and campaign != run._BASE,
        "ks849_inputs",
    )
    try:
        return _compare(root, campaign, pins)
    except (OSError, ValueError, RecursionError):
        raise Invalid("ks849_file") from None
