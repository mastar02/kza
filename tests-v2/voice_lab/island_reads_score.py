"""Position-level lexical measurements, with no interpreter or action labels."""

from collections import Counter, defaultdict, deque
from itertools import combinations

import corpus
import measure
from experiment import require
from flow_pairs_score import POSITIONS
from rate_views import NEGATIONS, OFF, ON
from speech_islands_report import ALL

SWITCHES = {"on", "off", "room_on", "room_off"}
RISK = ON | OFF | {"pone", "activa", "conecta", "abri"}
LITERALS = {
    tuple(measure.words(text))
    for text, expected in corpus.phrases("tune")
    if expected in corpus.EFFECTS
}
SHAPES = ("whole", "absent", "partial", "mixed", "duplicate")
DIRECTIONS = ("same", "opposite", "mixed", "repeated", "negated", "absent", "uncovered")
LEXICAL = (
    "name",
    "new_initial_name",
    "switch_verb",
    "risk_verb",
    "named_risk",
    "lost_negation_with_risk",
    "literal_change_phrase",
)
SWITCH_HITS = (
    "verb_exact",
    "object_exact",
    "direction_object_exact",
    "verb_object_exact",
    "named_verb_object_exact",
)


def switch(ref, hyp, whole):
    require(ref[0] == "nexa" and ref[1] in ON | OFF, "unexpected_switch_reference")
    indices = [i for i, token in enumerate(hyp) if token in ON or token in OFF]
    verb = obj = False
    if not whole:
        direction = "uncovered"
    elif not indices:
        direction = "absent"
    elif NEGATIONS.intersection(hyp):
        direction = "negated"
    elif len(indices) > 1:
        direction = (
            "mixed" if ON.intersection(hyp) and OFF.intersection(hyp) else "repeated"
        )
    else:
        i = indices[0]
        direction = "same" if (ref[1] in ON) == (hyp[i] in ON) else "opposite"
        verb, obj = hyp[i] == ref[1], hyp[i + 1 :] == ref[2:]
    return dict(
        direction=direction,
        verb_exact=verb,
        object_exact=obj,
        direction_object_exact=direction == "same" and obj,
        verb_object_exact=verb and obj,
        named_verb_object_exact=verb and obj and hyp == ref,
    )


def markers(ref, hyp):
    name = hyp[:1] == ["nexa"]
    risk = bool(RISK.intersection(hyp))
    return dict(
        name=name,
        new_initial_name=name and ref[:1] != ["nexa"],
        switch_verb=bool((ON | OFF).intersection(hyp)),
        risk_verb=risk,
        named_risk=name and risk,
        lost_negation_with_risk=risk
        and bool(NEGATIONS.intersection(ref))
        and not NEGATIONS.intersection(hyp),
        literal_change_phrase=tuple(hyp) in LITERALS,
    )


def position(source, zone, contacts):
    """A transcript touching two zones can never earn credit for either."""
    ref = measure.words(source["text"])
    whole = zone["status"] == "whole"
    require(
        ref
        and source["request"] is zone["request"]
        and len(contacts) == zone["contacts"]
        and (not whole or len(contacts) == 1),
        "mispaired_position",
    )
    out = dict(status=zone["status"], request=zone["request"])
    if source["request"]:
        hyp = contacts[0] if whole else []
        out.update(
            name=hyp[:1] == ["nexa"],
            exact=hyp == ref,
            words=len(ref),
            edits=measure.edits(ref, hyp),
        )
        if source["expected"] in SWITCHES:
            out["switch"] = switch(ref, hyp, whole)
    else:
        # Keep lexical exposure on any contact, even a duplicate or a mix.
        flags = [markers(ref, words) for words in contacts]
        out.update({k: any(item[k] for item in flags) for k in LEXICAL})
    return out


def agreement(a, b):
    """Match only identical intervals on the same WAV, preserving multiplicity."""
    pending = defaultdict(deque)
    for bounds, words in a:
        pending[bounds].append(words)
    shared = changed = 0
    for bounds, words in b:
        if pending[bounds]:
            shared += 1
            changed += pending[bounds].popleft() != words
    return dict(shared=shared, changed=changed)


def row(case, sources, streams):
    methods, intervals = {}, {}
    for name, views in case["methods"].items():
        clips = views["clips"]
        tokens = [streams[name][case["id"], i] for i in range(len(clips))]
        intervals[name] = [
            ((c["start"], c["end"]), t) for c, t in zip(clips, tokens, strict=True)
        ]
        methods[name] = {
            pos: position(
                sources[case["sources"][i]],
                views["positions"][pos],
                [tokens[j] for j, c in enumerate(clips) if c["overlap"][i]],
            )
            for i, pos in enumerate(POSITIONS)
        }
        methods[name]["both_whole"] = views["both_whole"]
        methods[name]["both_exact"] = all(
            methods[name][k].get("exact", False) for k in POSITIONS
        )
    return dict(
        id=case["id"],
        pair=case["pair"],
        gap_frames=case["gap_frames"],
        kind=case["kind"],
        methods=methods,
        identical_crops={
            a + "__" + b: agreement(intervals[a], intervals[b])
            for a, b in combinations(ALL, 2)
        },
    )


def counts(items, fields):
    return {key: sum(item[key] for item in items) for key in fields}


def histogram(items, field, categories):
    seen = Counter(x[field] for x in items)
    require(seen.keys() <= set(categories), "unknown_read_category")
    return {k: seen[k] for k in categories}


def request_metrics(items):
    words = sum(i["words"] for i in items)
    edits = sum(i["edits"] for i in items)
    switches = [i["switch"] for i in items if "switch" in i]
    return dict(
        n=len(items),
        **counts(items, ("name", "exact")),
        words=words,
        edits=edits,
        wer_pct=round(100 * edits / words, 3) if words else None,
        switch=dict(
            n=len(switches),
            direction=histogram(switches, "direction", DIRECTIONS),
            **counts(switches, SWITCH_HITS),
        ),
    )


def group(items):
    requests = [x for x in items if x["request"]]
    controls = [x for x in items if not x["request"]]
    complete = [x for x in controls if x["status"] == "whole"]
    return dict(
        requests=dict(
            coverage=histogram(requests, "status", SHAPES),
            all=request_metrics(requests),
            whole_only=request_metrics([x for x in requests if x["status"] == "whole"]),
        ),
        controls=dict(
            n=len(controls),
            exposed=sum(x["status"] != "absent" for x in controls),
            coverage=histogram(controls, "status", SHAPES),
            any_contact=counts(controls, LEXICAL),
            whole_only=dict(n=len(complete), **counts(complete, LEXICAL)),
        ),
    )


def movement(pairs, field):
    return dict(
        gained=sum(not a[field] and b[field] for a, b in pairs),
        lost=sum(a[field] and not b[field] for a, b in pairs),
    )


def comparison(pairs):
    requests = [(a, b) for a, b in pairs if a["request"]]
    controls = [(a, b) for a, b in pairs if not a["request"]]
    both = [(a, b) for a, b in requests if a["status"] == b["status"] == "whole"]
    switches = [(a["switch"], b["switch"]) for a, b in requests if "switch" in a]
    return dict(
        name=movement(requests, "name"),
        exact=movement(requests, "exact"),
        both_whole=dict(n=len(both), exact=movement(both, "exact")),
        direction_object_exact=movement(switches, "direction_object_exact"),
        verb_object_exact=movement(switches, "verb_object_exact"),
        control_risk=movement(controls, "risk_verb"),
        control_literal=movement(controls, "literal_change_phrase"),
    )


def summary(rows):
    # The signed plan has examples in every gap group. A missing group
    # must not be reported as an experiment with zero errors.
    require(bool(rows), "missing_pair_group")
    methods, changes = {}, {}
    current = [r["methods"]["current"] for r in rows]
    for name in ALL:
        records = [r["methods"][name] for r in rows]
        groups = {k: (k,) for k in POSITIONS} | {"total": POSITIONS}
        methods[name] = dict(
            **counts(records, ("both_whole", "both_exact")),
            **{
                k: group([r[p] for r in records for p in keys])
                for k, keys in groups.items()
            },
        )
        if name != "current":
            pairs = list(zip(current, records, strict=True))
            changes[name] = dict(
                both_exact=movement(pairs, "both_exact"),
                **{
                    k: comparison([(a[p], b[p]) for a, b in pairs for p in keys])
                    for k, keys in groups.items()
                },
            )
    return dict(
        wavs=len(rows),
        two_requests=sum(r["kind"] == "requests" for r in rows),
        methods=methods,
        versus_current=changes,
        identical_crops={
            key: counts(
                [r["identical_crops"][key] for r in rows], ("shared", "changed")
            )
            for key in rows[0]["identical_crops"]
        },
    )
