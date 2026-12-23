"""HX922. Count one authenticated synthetic opportunity per wave and group.

The caller compares both orders and the uninstrumented geometry runs. Conflicts
are denominator information only. The budget panel is a subset of geometry
with the same effective tick, not a replay or a claim about a second arm.
"""

from collections import Counter

from experiment import Invalid, require
import temporal_diagnostics_read as reader
import temporal_endpoint_score as scoring

_CONFLICTS = ("baseline_repeat", "diagnostic_repeat", "stages", "forward", "inverse")
_UNCERTAIN = ("unknown", "handoff_unknown", "published_unconfirmed")


def _terminal(row):
    # A later revocation cannot rewrite an already observed outcome.
    if row["receipt"] is not None:
        return "received"
    if row["handoff"] == "published":
        return "published_unconfirmed"
    if row["handoff"] is not None:
        return row["handoff"]
    if row["probe"]["enqueued"] is not None:
        return "handoff_unknown"
    return row["probe"]["terminal"]


def _panel(keys, positions, rows, ticks):
    def side(name):
        return {
            field: sum(positions[k][name][field] for k in keys)
            for field in (
                "primary_crossed",
                "secondary_crossed",
                "detected",
                "selected",
                "published",
                "publications",
                "multiple",
                "full",
            )
        }

    probes = [rows[k]["probe"] for k in keys]
    terminal = Counter(_terminal(rows[k]) for k in keys)
    revoked = Counter(p["revocation"] for p in probes if p["revocation"] is not None)
    votes = Counter(p["preroll_votes"] for p in probes if p["opened"] is not None)
    weak = [k for k in keys if rows[k]["probe"]["preroll_votes"] in (1, 2)]
    received = [k for k in keys if rows[k]["receipt"] is not None]
    ordinals = Counter(rows[k]["receipt"] for k in received)
    full = [k for k in received if positions[k]["receipt_full"]]
    return dict(
        n=len(keys),
        base=side("base"),
        trial=side("trial"),
        stages=dict(
            scheduled=sum(ticks[k] is not None for k in keys),
            spent_before_pulse=sum(
                ticks[k] is not None
                and p["terminal_at"] is not None
                and p["terminal_at"] < ticks[k]
                for k, p in zip(keys, probes, strict=True)
            ),
            **{
                stage: sum(p[stage] is not None for p in probes)
                for stage in (
                    "pulse",
                    "armed",
                    "expired",
                    "opened",
                    "submitted",
                    "enqueued",
                )
            },
            onset_valid=sum(p["onset"] is True for p in probes),
            onset_rejected=sum(p["onset"] is False for p in probes),
            votes_lt3=len(weak),
            votes_lt3_complete=sum(
                rows[k]["probe"]["endpoint"] == "complete" for k in weak
            ),
            votes_lt3_received=sum(rows[k]["receipt"] is not None for k in weak),
            complete=sum(p["endpoint"] == "complete" for p in probes),
            no_speech=sum(p["endpoint"] == "no_speech" for p in probes),
            tail_quiet=sum(p["tail"] == "quiet" for p in probes),
            tail_unproven=sum(p["tail"] == "unproven" for p in probes),
        ),
        votes={str(i): votes[i] for i in range(1, 16)},
        literal={
            name: sum(rows[k]["literal"][i] for k in keys)
            for i, name in enumerate(("checked", "matched", "published", "both"))
        },
        receipt=dict(
            n=len(received),
            first=ordinals[1],
            later=len(received) - ordinals[1],
            ordinals={str(i): ordinals[i] for i in sorted(ordinals)},
            full=len(full),
            literal=sum(rows[k]["literal"][1] for k in received),
            literal_full=sum(rows[k]["literal"][1] for k in full),
        ),
        terminal=dict(terminal),
        uncertain=sum(terminal[reason] for reason in _UNCERTAIN),
        revocation=dict(revoked),
    )


def _check(cases, base, trial, rows, ticks, budget, conflicts):
    require(
        type(cases) is dict
        and cases
        and all(
            type(d) is dict
            and list(d) == list(cases)
            and all(type(k) is str for k in d)
            for d in (cases, base, trial, rows, ticks, budget)
        )
        and type(conflicts) is dict
        and list(conflicts) == [k for k in cases if k in conflicts],
        "hx922_inventory",
    )
    for k, reasons in conflicts.items():
        require(
            type(k) is str
            and type(reasons) is list
            and reasons
            and all(type(t) is str and t in _CONFLICTS for t in reasons)
            and len(set(reasons)) == len(reasons),
            "hx922_conflict",
        )
    try:
        for events in (base, trial):
            scoring.inputs.validate_events(events, cases)
        groups = {k: scoring._groups(k, case) for k, case in cases.items()}
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError):
        raise Invalid("hx922_input") from None

    for k in cases:
        require(base[k]["id"] == trial[k]["id"] == k, "hx922_identity")
        require(
            budget[k] is None or type(budget[k]) is int and budget[k] == ticks[k],
            "hx922_budget",
        )
        reader._handoff(rows[k], trial[k], ticks[k])
    return groups


def report(cases, base, trial, rows, ticks, budget, conflicts):
    """Return integer counts, including empty groups, without text or IDs.

    Panels overlap. Except for publications (clips), all counts refer to waves.
    Base/trial use HX859 first-clip coverage and shared detection counters.
    Only a subscriber ordinal credits the probe. Its full interval must cover
    the entire annotation. Unknown capture end, unresolved queue and missing
    receipt after publication remain distinct. Conflict reasons may overlap.
    """
    labels = _check(cases, base, trial, rows, ticks, budget, conflicts)
    groups = {name: [] for name in scoring._GROUPS}
    positions = {}
    for k, case in cases.items():
        for name in labels[k]:
            groups[name].append(k)
        if k in conflicts:
            continue
        position = scoring._position(case, base[k], trial[k], ticks[k])
        ordinal = rows[k]["receipt"]
        if ordinal is not None:
            clip = trial[k]["clips"][ordinal - 1]
            position["receipt_full"] = (
                clip["start"] <= case["onset"] and case["end"] <= clip["end"]
            )
        positions[k] = position

    result = {}
    for name, keys in groups.items():
        missing = {k for k in keys if not base[k]["clips"]}
        disputed = [k for k in keys if k in conflicts]
        eligible = [k for k in keys if budget[k] is not None]
        eligible_missing = [k for k in eligible if k in missing]
        counts = Counter(reason for k in disputed for reason in conflicts[k])
        total = [k for k in keys if k in positions]
        absent = [k for k in total if k in missing]
        result[name] = dict(
            n=len(keys),
            absent_n=len(missing),
            budget_n=len(eligible),
            absent_budget_n=len(eligible_missing),
            budget_discordant=sum(k in conflicts for k in eligible),
            absent_budget_discordant=sum(k in conflicts for k in eligible_missing),
            discordant=len(disputed),
            absent_discordant=sum(k in missing for k in disputed),
            conflicts={reason: counts[reason] for reason in _CONFLICTS},
            total=_panel(total, positions, rows, ticks),
            absent=_panel(absent, positions, rows, ticks),
            budget=_panel(
                [k for k in total if budget[k] is not None], positions, rows, ticks
            ),
            absent_budget=_panel(
                [k for k in absent if budget[k] is not None], positions, rows, ticks
            ),
        )
    return result
