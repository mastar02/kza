"""HX913. Attribute a synthetic geometry pulse only after four-way agreement.

Each point has two uninstrumented controls and two probes. Keep disagreements
and their keys, even when the delivered clips agree. No texts or waveforms are
part of this report. No claim about the cause of a control delivery is made.
"""

from collections import Counter
import json
from pathlib import Path

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import temporal_diagnostics_counts as counts
import temporal_diagnostics_read as diag
import temporal_endpoint_compare as ep

PLAN = "53a50be7e66bcb2d7e29a174397336381ca4d9dbe21c4a531e21c1ca937cddb1"
KINDS = ("baseline", "diagnostic")


def _source():
    names = (
        "TEMPORAL_DIAGNOSTICS.md",
        "temporal_diagnostics_compare.py",
        "temporal_diagnostics_counts.py",
        "temporal_diagnostics_read.py",
        "temporal_diagnostics_probe.py",
        "bridge_courtesy.py",
    )
    source = {**ep._origin(), **{k: exp.digest(exp.LAB / k) for k in names}}
    require(source[names[0]] == PLAN, "hx913_plan")
    return source


def _inputs(root, campaigns, pins):
    for table in (campaigns, pins):
        require(
            type(table) is dict
            and table.keys() == set(KINDS)
            and all(
                type(pair) is dict and pair.keys() == set(ep.DIRECTIONS)
                for pair in table.values()
            ),
            "hx913_schedule",
        )
        names = [v for pair in table.values() for v in pair.values()]
        require(
            all(type(n) is str for n in names) and len(set(names)) == 4,
            "hx913_schedule",
        )
    result = {}
    for kind, inventory in zip(
        KINDS, (ep.files.inventory, diag.inventory), strict=True
    ):
        for order in ep.DIRECTIONS:
            name = campaigns[kind][order]
            result[kind, order] = (
                root / name,
                inventory(root, name, pins[kind][order]),
            )
    return result


def _changes(a, b):
    require(type(a) is type(b) is dict and a.keys() == b.keys(), "hx913_fields")
    return [k for k in a if encode(a[k]) != encode(b[k])]


def _mismatches(plain, taken, rows):
    """Expose differences in both directions, including a common probe effect."""
    keys = list(plain["forward"])
    require(
        all(list(v) == keys for group in (plain, taken, rows) for v in group.values()),
        "hx913_rows",
    )
    mismatches = {}
    for k in keys:
        stages = rows["forward"][k]
        other = rows["inverse"][k]
        fields = _changes(stages["probe"], other["probe"])
        fields += [x for x in _changes(stages, other) if x != "probe"]
        cross = {d: _changes(plain[d][k], taken[d][k]) for d in ep.DIRECTIONS}
        cell = dict(
            baseline_repeat=_changes(plain["forward"][k], plain["inverse"][k]),
            diagnostic_repeat=_changes(taken["forward"][k], taken["inverse"][k]),
            stages=fields,
            **cross,
        )
        if any(cell.values()):
            mismatches[k] = {name: cols for name, cols in cell.items() if cols}
    return mismatches


def _observe(events, waves):
    for k, event in events.items():
        for c in event["clips"]:
            ep.closing_inputs.unique(waves[k], c["start"], c["end"])
    return {k: ep.observation(e) for k, e in events.items()}


def _four(data, plan, split, count, cases, base, waves):
    stem = f"geometry-{split}-g{count}"
    ticks = ep.receipts._schedule(plan, split, "geometry")[1]
    budget = ep.receipts._schedule(plan, split, "budget")[1]
    plain, taken, rows, proof, trials = {}, {}, {}, {}, {}
    for d in ep.DIRECTIONS:
        rev = d == "inverse"
        run, untraced, a = ep._capture(
            *data["baseline", d], stem, split, "geometry", count, rev, plan, cases, base
        )
        trial, traced, rows[d], b = diag.capture(
            *data["diagnostic", d], split, count, rev, plan, cases, base
        )
        require(
            list(cases) == list(ticks) == list(traced) == list(untraced)
            and encode(traced) == encode(untraced) == encode(ticks),
            "hx913_tick",
        )
        require(
            all(
                type(v) is dict and list(v) == list(cases)
                for v in (run, trial, rows[d], budget)
            ),
            "hx913_schedule_rows",
        )
        plain[d] = _observe(run, waves)
        taken[d] = _observe(trial, waves)
        trials[d] = trial
        proof[d] = dict(
            baseline=sha(encode(plain[d])),
            diagnostic=sha(encode(taken[d])),
            stages=sha(encode(rows[d])),
            resources=dict(baseline=a, diagnostic=b),
        )
    changes = _mismatches(plain, taken, rows)
    conflicts = {k: list(cell) for k, cell in changes.items()}
    panel = cases, base, trials["forward"], rows["forward"], ticks, budget, conflicts
    return panel, dict(runs=proof, disagreements=changes)


def _panels(root, data, plans, prepared, progress):
    panels = {mode: {} for mode in ep.MODES}
    combined = {mode: tuple({} for _ in range(7)) for mode in ep.MODES}
    evidence = {}
    require(
        dict(prepared.splits).keys() == ep.SPLITS.keys()
        and len(prepared.splits) == len(ep.SPLITS),
        "hx913_splits",
    )
    for split, snapshot in prepared.splits:
        record = ep._json_input(json.loads, snapshot)
        require(
            type(record) is list
            and len(record) == 3
            and all(type(v) is dict for v in record),
            "hx913_snapshot",
        )
        cases, baseline, digests = record
        require(
            len(cases) == ep.SPLITS[split]
            and list(cases) == list(digests)
            and baseline.keys() == {*ep.MODES, "original"}
            and all(
                type(v) is dict and list(v) == list(cases) for v in baseline.values()
            ),
            "hx913_snapshot",
        )
        waves = ep._waveforms(root, split, cases, digests)
        for mode, n in ep.MODES.items():
            stem = f"geometry-{split}-g{n}"
            panel, evidence[stem] = _four(
                data, plans[split], split, n, cases, baseline[mode], waves
            )
            panels[mode][split] = counts.report(*panel)
            for full, column in zip(combined[mode], panel, strict=True):
                require(full.keys().isdisjoint(column), "hx913_overlap")
                full.update(column)
            if progress:
                progress(stem, len(cases))
    for mode, reports in panels.items():
        reports["total"] = counts.report(*combined[mode])
    conflicts = Counter(
        name
        for cell in evidence.values()
        for item in cell["disagreements"].values()
        for name in item
    )
    return panels, evidence, dict(conflicts)


def compare(root: Path, campaigns: dict, pins: dict, *, progress=None):
    """Read two sealed HX869 campaigns and two HX894 campaigns, geometry only."""
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and root == exp.outside(root)
        and root.is_dir(),
        "hx913_root",
    )
    try:
        source = _source()
        data = _inputs(root, campaigns, pins)
        known, plans, veto = ep._prior(root)
        prepared = ep.ssl_guard.prepare(root)
        panels, evidence, conflicts = _panels(root, data, plans, prepared, progress)
        require(
            source == _source()
            and prepared == ep.ssl_guard.prepare(root)
            and data == _inputs(root, campaigns, pins)
            and all(
                p.resolve() == p and p.stat().st_nlink == 1 and exp.digest(p) == pin
                for p, pin in known.items()
            ),
            "hx913_drift",
        )
        return dict(
            schema="nexa-synthetic-hx913-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            campaigns=campaigns,
            pins=pins,
            source=source,
            ks840=ep.SOURCE,
            ks849=ep.PRIOR,
            masks=ep.receipts._SOURCE,
            baseline=ep.ssl_guard._DONE,
            captures=evidence,
            panels=panels,
            discordant=sum(len(v["disagreements"]) for v in evidence.values()),
            disagreements=conflicts,
            external_veto=veto,
            supersedes_prior_vetoes=False,
        )
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise Invalid("hx913_input") from None
