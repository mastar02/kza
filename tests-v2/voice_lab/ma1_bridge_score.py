"""BA11-S. Retrospective BA9-R projection for both frozen MA1 houses.

The caller authenticates the runs and fixes plans before loading house receipts.
Counts are sparse. The same wave occurs in several groups and states. No cell
supplies an extra trial or substitutes a different publication for a missing one.
"""

from itertools import product

import aux_states as sv
import bridge_reserves as bridge
import bridge_reserves_score as ba
import ma1_score as ma
from experiment import require


def _inputs(cases, events, columns, reads, plans):
    """Check the bindings and the original, receipt-independent screen."""
    for table in (events, columns, reads):
        sv.diff._keys(table, sv.tr.ARMS)
    sv.diff._keys(plans, cases)
    streams = {}
    for arm, native in events.items():
        require(list(native) == list(cases), "ba11_order")
        streams[arm] = list(native.values())
    _, bound = bridge.bind(cases, streams, columns)
    for arm in sv.tr.ARMS:
        require(
            ba.same(list(bound[arm].items()), list(reads[arm].items())),
            "ba11_reads",
        )
    for key, plan in plans.items():
        require(
            type(plan) is ba.Plan
            and type(plan.literals) is tuple
            and ba.same(plan, ba.screen(events["cur"][key], events["h90"][key])),
            "ba11_plan",
        )


def _matrix(cases, groups, requests, events, columns, reads, bodies, plans):
    sv.diff._keys(bodies, sv.tr.VERSIONS)
    for data in bodies.values():
        sv.diff._keys(data, sv.INVENTORY - {"commit", "input", "output.pins"})
    _, _, needed = sv.diff._targets(cases, {}, requests)
    seals = {}
    for version, initial, mode in product(
        sv.tr.VERSIONS, sv.score.INITIALS, sv.proof.MODES
    ):
        suggestion = sv.proof.MODES[mode]
        arms, receipts = {}, {}
        for arm in sv.tr.ARMS:
            raw = bodies[version][f"{initial}-{arm}-{mode}.jsonl"]
            rows = receipts[arm] = sv.ep._slots(raw, reads[arm])
            sv.proof.bind_receipts(columns[arm], rows.values(), suggestion)
            packed = ma.summarize(
                cases,
                events[arm],
                reads[arm],
                rows,
                initial=initial,
                profile=(4, suggestion),
            )
            # _expand authenticates the repeated evidence by arm and
            # applies _unpack and the same group checks as MA1-T.
            report = ma._expand(packed, cases, groups, seals, arm)
            sv.diff._index(report, cases, needed[initial], initial, mode, "ma1")
            arms[arm] = {
                k: ba.observe(c, events[arm][k], rows, report["cases"][k])
                for k, c in cases.items()
            }
        different = ba.continuity(plans, events, reads, receipts)
        yield version, initial, mode, arms, different


def _strata(groups, requests, count, *args):
    return {
        name: dict(
            requests=count(keys & requests, *args),
            controls=count(keys - requests, *args),
        )
        for name, keys in groups.items()
    }


def _shared_alerts(all_rows, drift):
    """BA9-R alerts on the full population, including unprojectable rows."""
    veto = set()
    if any(row["abstentions"] for row in all_rows.values()):
        veto.add("unresolved")
    if drift:
        veto.add("semantic_drift")
    for arm in ("cur", "h90", "ba7"):
        if all_rows["controls"][arm]["published"]:
            veto.add(arm + "_control")
        if any(row[arm]["multiple"] for row in all_rows.values()):
            veto.add(arm + "_multiple")
    if all_rows["requests"]["diagnostics"]["isolated_category_mismatch"]:
        veto.add("category_mismatch")
    if any(
        row["diagnostics"][f"isolated_kept_{shape}"]
        for row in all_rows.values()
        for shape in ("partial", "missed")
    ):
        veto.add("incomplete_kept")
    if {ba.KEPT, ba.REJECTED} & all_rows["controls"]["status"].keys():
        veto.add("internal_control")
    return veto


def _cell_alerts(all_rows):
    veto = set()
    for row in all_rows.values():
        for arm in ("cur", "h90", "ba7"):
            if row[arm]["waves"].keys() & set(sv.score.RISKS):
                veto.add(arm + "_risk")
        for comparison in ("h90_vs_cur", "ba7_vs_h90", "ba7_vs_cur"):
            if row[comparison]["lost"]["first_full_hit"]:
                veto.add(comparison + "_loss")
    return veto


def aggregate(cases, events, columns, reads, bodies, plans):
    """Keep each raw cell intact. Project only after all 24 comparisons."""
    _inputs(cases, events, columns, reads, plans)
    groups = ma._groups(cases)
    requests = {k for k, c in cases.items() if c["request"]}
    cells = {version: {} for version in sv.tr.VERSIONS}
    drift = {}
    for version, initial, mode, arms, different in _matrix(
        cases, groups, requests, events, columns, reads, bodies, plans
    ):
        for key, reason in different.items():
            if drift.get(key) != "route_drift":
                drift[key] = reason
        cells[version][initial, mode] = arms, different

    fixed = {
        k: plan._replace(abstention=drift[k]) if k in drift else plan
        for k, plan in plans.items()
    }
    coverage = _strata(groups, requests, ba.coverage, cases, fixed, events)
    shared = _shared_alerts(coverage["all"], drift)
    versions = {}
    joint = set()
    for version, matrix in cells.items():
        states = {}
        veto = shared.copy()
        for (initial, mode), (arms, different) in matrix.items():
            cell = _strata(groups, requests, ba.summary, fixed, arms, different)
            states.setdefault(initial, {})[mode] = cell
            veto.update(_cell_alerts(cell["all"]))
        versions[version] = dict(states=states, blocked_by=sorted(veto))
        joint.update(veto)
    return dict(coverage=coverage, versions=versions, blocked_by=sorted(joint))
