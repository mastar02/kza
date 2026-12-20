"""FT113-V. Fixed, exploratory comparison on one synthetic FT93 reader pass.

For each first solo primary in A and B, compare FT93's guarded unique surface
with a unique (operation, object) from exactly the same FT57-N parser. For
each quorum of two, three or four families, a family contributes at most one
vote. Every nonempty reader must give a complete, named imperative for this
same target. Any truncated, unresolved or contradictory witness vetoes the
typed proposal, including a second decoder of a supporting family. Legitimate
empty reads abstain. Multiple surface quorums can agree on one typed target.
A proposal requires an intact start and a recorded quiet tail in its own arm.

Typed counts slots with a target quorum before any veto. Vetoed counts those
with at least one reader objection. Only unanimous slots enter blocked_cut or
blocked_tail. A slot can fail both acoustic conditions.

Reference labels and interval coverage enter only in FT93's outcome rubric.
Matched complete needs a complete crop and a matching parse of the reference.
A shared mistake on a partial clip or control remains a risk. An unresolved
reference cannot earn full credit. Case weights are one per scheduled position,
including duplicate PCM, and groups overlap. Per-arm paired changes go from
literal to semantic. Rule-level paired changes go from A to B for each method.
A gain in a risk is adverse. Positions are zero-based global slot ordinals.
The caller authenticates the reader identities, PCM and pass. This measures
corroboration potential only, without inferring action, permission or safety.
"""

from collections import defaultdict

from experiment import Invalid, require
from hybrid_run import encode, sha
import prefix_consensus as base
from voice_design_capture import BAD

NAMES = base.NAMES + base.OPTIONAL
RULES = {
    key: minimum
    for key, members, minimum in base._rules(NAMES)
    if members == base._FAMILY
}
_MODES = ("literal", "semantic")
_FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    functional_success_measured=False,
    independent_validation=False,
)
_TOTALS = frozenset(
    """scheduled unavailable unpublished ineligible eligible cut quiet continued unknown open
    open_complete_a open_complete_b complete_a complete_b""".split()
)
_STATUSES = {"ok", "empty", "truncated", "imperative", "vd54_literal"}


def _metadata(group, size):
    """Only scheduled counters and per-reader status counts can cross from FT93."""

    def counters(data, labels):
        return (
            type(data) is dict
            and data.keys() == labels
            and all(type(n) is int and 0 <= n <= size for n in data.values())
        )

    readers = group["readers"]
    fixed = {k: v for k, v in group.items() if k not in {"readers", "rules"}}
    require(
        counters(fixed, _TOTALS)
        and fixed["scheduled"] == size
        and type(readers) is dict
        and readers.keys() == set(NAMES)
        and all(
            type(pair) is dict
            and pair.keys() == {"a", "b"}
            and all(counters(row, _STATUSES) for row in pair.values())
            for pair in readers.values()
        ),
        "ft113v_report",
    )
    return dict(fixed, readers=readers)


def _guarded(rule, size):
    labels = rule["guarded"]
    require(
        type(labels) is dict
        and labels.keys() == set(base._OUTCOMES)
        and all(
            type(ids) is list
            and all(type(i) is int and 0 <= i < size for i in ids)
            and sorted(set(ids)) == ids
            for ids in labels.values()
        ),
        "ft113v_report",
    )
    return {k: set(ids) for k, ids in labels.items()}


def _vote(reads):
    """One blind ballot on a single clip. Never choose between two targets."""
    families = defaultdict(set)
    objections = set()
    for name, read in reads.items():
        require(
            read.objections.issubset(base._VETO)
            and (
                bool(read.objections) == (read.status != "empty" and read.order is None)
            )
            and (read.order is None or read.status == "ok"),
            "ft113v_objection",
        )
        if read.status == "empty":
            continue
        objections.update(read.objections)
        if read.order is not None:
            families[read.order].add(base._FAMILY[name])
    if len(families) > 1:
        objections.add("contradiction")
    support = max(map(len, families.values()), default=0)
    proposal = next(iter(families)) if support and not objections else None
    return proposal, support, objections


def _observe(slots, runs, views, columns, arm, index):
    evidence = {key: defaultdict(set) for key in RULES}
    outcomes = {key: {f: set() for f in base._OUTCOMES} for key in RULES}
    for i, pair in views.items():
        reads = {n: col[pair[index]] for n, col in columns.items()}
        proposal, support, objections = _vote(reads)
        clip = runs[arm][i]["clips"][0]
        scored = None
        for key, minimum in RULES.items():
            if support < minimum:
                continue
            flags = evidence[key]
            flags["typed"].add(i)
            if objections:
                flags["vetoed"].add(i)
                for flag in objections:
                    flags["objection", flag].add(i)
                continue
            cut = clip["leading_speech_cut"]
            tail = clip["command_tail"] != "quiet"
            if cut:
                flags["blocked_cut"].add(i)
            if tail:
                flags["blocked_tail"].add(i)
            if cut or tail:
                continue
            if scored is None:
                case, _, marks = slots[i]
                complete = base.geometry._geometry(clip, marks)["complete"]
                scored = base._outcomes(case, proposal, complete)
            for flag in scored:
                outcomes[key][flag].add(i)
    return outcomes, evidence


def _changes(ids, left, right):
    def pair(field):
        a, b = ids & left[field], ids & right[field]
        return dict(gained=len(b - a), lost=len(a - b), both=len(a & b))

    return {f: pair(f) for f in base._OUTCOMES}


def _rule(ids, positions, evidence, original):
    def arm(side):
        panel = positions[side]
        flags = evidence[side]
        typed = len(ids & flags["typed"])
        source = original[side]
        require(
            all(
                type(source[k]) is int and 0 <= source[k] <= len(ids)
                for k in ("typed", "multiple")
            ),
            "ft113v_report",
        )
        require(typed == source["typed"], "ft113v_support")
        return dict(
            typed=typed,
            multiple_literal=source["multiple"],
            vetoed=len(ids & flags["vetoed"]),
            objections={k: len(ids & flags["objection", k]) for k in base._VETO},
            blocked_cut=len(ids & flags["blocked_cut"]),
            blocked_tail=len(ids & flags["blocked_tail"]),
            **{
                mode: {k: len(ids & v) for k, v in panel[mode].items()}
                for mode in _MODES
            },
            paired=_changes(ids, panel["literal"], panel["semantic"]),
        )

    return dict(
        a=arm("a"),
        b=arm("b"),
        paired={
            mode: _changes(ids, positions["a"][mode], positions["b"][mode])
            for mode in _MODES
        },
    )


def _report(slots, runs, readings, old):
    # Use the actual guarded positions of FT93. Recreate the view map by PCM
    # hash even when a decoder pass arrived in reverse.
    views, proof = base.prefix._views(slots, runs)
    keys = list(dict.fromkeys(k for pair in views.values() for k in pair))
    header = dict(
        schema="nexa-synthetic-ft93-consensus-v1",
        **_FLAGS,
        slots=len(slots),
        distinct_pcm=len(keys),
        order_sha256=sha(encode(keys)),
        families=dict(base._FAMILY),
    )
    require(
        type(old) is dict
        and old.keys() == header.keys() | {"groups", "positions"}
        and encode({k: old[k] for k in header}) == encode(header),
        "ft113v_report",
    )
    columns = {
        name: {k: base._read(v) for k, v in readings[name].items()} for name in NAMES
    }
    positions, evidence = {}, {}
    for index, (side, arm) in enumerate((("a", "af"), ("b", "bf"))):
        typed, evidence[side] = _observe(slots, runs, views, columns, arm, index)
        positions[side] = {
            key: dict(
                literal=_guarded(old["positions"][side][key], len(slots)),
                semantic=typed[key],
            )
            for key in RULES
        }

    def cohort(name, ids):
        group = old["groups"][name]
        rules = {
            key: _rule(
                ids,
                {side: positions[side][key] for side in positions},
                {side: evidence[side][key] for side in evidence},
                group["rules"][key],
            )
            for key in RULES
        }
        return dict(_metadata(group, len(ids)), rules=rules)

    groups = base._groups(slots, runs, set(views), proof)
    return dict(
        header,
        schema="nexa-synthetic-ft113-semantics-v1",
        groups={name: cohort(name, ids) for name, ids in groups.items()},
        positions={
            side: {
                key: {
                    mode: {f: sorted(indices) for f, indices in labels.items()}
                    for mode, labels in modes.items()
                }
                for key, modes in by_rule.items()
            }
            for side, by_rule in positions.items()
        },
    )


def report(slots, runs, readings_by_name):
    """Return deterministic per-position and paired aggregates for one pass."""
    require(
        type(readings_by_name) is dict and readings_by_name.keys() == set(NAMES),
        "ft113v_names",
    )
    # The original validator keeps its own closed input errors. A broken
    # internal contract after that point is not an invalid reading.
    old = base.report(slots, runs, readings_by_name)
    try:
        return _report(slots, runs, readings_by_name, old)
    except BAD:
        raise Invalid("ft113v_report") from None
