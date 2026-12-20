"""FT93-C. Fixed, exploratory corroboration rules for FT85 synthetic prefixes.

One authenticated decoder pass per call. Score A and B separately, reusing
FT89-L's primary-only, solo, first-clip matrix. Never pool readers across
clips, arms or passes. A literal vote needs the same FT57-E surface and a
complete FT57-N named imperative. In particular questions, quotation marks,
payments and unaddressed phrases do not vote. Typed agreement without equal
wording is reported separately. All engine pairs count as diagnostics.

For each quorum of 2..N distinct model families, each family can support a
surface at most once. Require a unique qualifying surface. Shared acoustic
errors remain possible between families. No tie-breaking by label or reader.
Only an uncut first publication with a recorded quiet tail can be exposed.
Raw ignores other witnesses. Guarded requires every reader to be empty or
to give the same imperative operation and object. A truncated read never
votes, and always vetoes guarded exposure even if its text looks complete.

Reference and coverage enter only after voting. Label match uses VD54-W's
light vs room distinction. Matched complete further requires a complete
crop and the same imperative and object as the reference, distinguishing
the local lamp, desk lamp and desk plan. An unparsed reference cannot earn
this credit. Risk includes control, other request, opposite direction,
wrong object or partial crop. Unresolved references are not presumed wrong.
Paired differences count scheduled positions, once per arm. Gains in risks
are regressions. No signal, timing or authorization is inferred from silence.

Groups use FT89-L slots. Eligible means first primary and solo, open adds
quiet and uncut. Ready counts at least the required nonempty, nontruncated
members or families. Typed, literal and objection counts precede the gates
and can overlap. Vetoed counts only open literal proposals. Positions are
zero-based across the whole bank. The caller authenticates the bank, engines
and the association between a pass, each PCM hash and the observed output.
"""

from collections import defaultdict
from itertools import combinations
from typing import NamedTuple

import causal_pair
import causal_safety
from experiment import Invalid, require
import measure
import prefix_geometry as geometry
import prefix_words as prefix
from voice_design_capture import BAD
import voice_design_matrix as design
import voice_design_words as words

NAMES = ("rnnte", "ctces", "nano", "cohere", "q17")
OPTIONAL = ("turbo-cpu", "review-cpu")
# sherpa_models.MODELS identifies two NeMo FastConformer ES-1424 decoders
# and two Cohere Transcribe variants. The CPU Whisper profiles share a vote.
_FAMILY = dict(
    zip(
        NAMES + OPTIONAL,
        ("nemo", "nemo", "cohere", "cohere", "qwen", "whisper", "whisper"),
        strict=True,
    )
)
_VETO = (
    "payment",
    "negative",
    "withdrawal",
    "contradiction",
    "unfinished",
    "unresolved_witness",
)
_EVIDENCE = (
    "ready",
    "empty",
    "truncated",
    "typed",
    "multiple",
    "literal",
    "blocked_cut",
    "blocked_tail",
    "vetoed",
    *_VETO,
)
_OUTCOMES = (
    "exposed",
    "label_match",
    "matched_complete",
    "partial",
    "control",
    "other_request",
    "opposite",
    "wrong_object",
    "unresolved_reference",
    "risk",
    "lost_no",
    "lost_cancel",
    "lost_payment",
)
_PAIRED = ("exposed", "matched_complete", "risk", "control", "opposite", "wrong_object")
_PAY = {"paga", "pagar", "pagame"}


class _Read(NamedTuple):
    status: str
    surface: str
    order: tuple[str, str] | None
    objections: frozenset[str]
    vd54_literal: bool


def _read(item):
    status = item["status"]
    surface = causal_pair._surface(item["text"])
    tokens = measure.words(item["text"])
    literal = status == "ok" and words._literal(item["text"], tokens) is not None
    order = causal_safety._broad(surface) if status == "ok" else None
    vetoes = set()
    if status == "truncated":
        vetoes.add("unfinished")
    if status != "empty" and order is None:
        tokens = set(tokens)
        if tokens & _PAY:
            vetoes.add("payment")
        if "no" in tokens:
            vetoes.add("negative")
        if any(t.startswith(("cancel", "anul")) for t in tokens) or tokens & {
            "dejalo",
            "dejala",
            "digo",
            "perdon",
        }:
            vetoes.add("withdrawal")
        if not vetoes:
            vetoes.add("unresolved_witness")
    return _Read(status, surface, order, frozenset(vetoes), literal)


def _rules(names):
    for left, right in combinations(names, 2):
        yield left + "+" + right, {left: left, right: right}, 2
    families = {name: _FAMILY[name] for name in names}
    for n in range(2, len(set(families.values())) + 1):
        yield f"families_{n}", families, n


def _vote(reads, members, minimum):
    """Blind rule. Access only the readings of one identical PCM key."""
    surface, target = defaultdict(set), defaultdict(set)
    flags, voiced = set(), set()
    for name, family in members.items():
        read = reads[name]
        if read.status != "ok":
            flags.add(read.status)
            continue
        voiced.add(family)
        if read.order is not None:
            surface[read.surface].add(family)
            target[read.order].add(family)
    if len(voiced) >= minimum:
        flags.add("ready")
    if any(len(s) >= minimum for s in target.values()):
        flags.add("typed")
    winners = [s for s, voters in surface.items() if len(voters) >= minimum]
    if len(winners) != 1:
        if winners:
            flags.add("multiple")
        return None, flags
    flags.add("literal")
    proposal = causal_safety._broad(winners[0])
    for read in reads.values():
        flags.update(read.objections)
        if read.order is not None and read.order != proposal:
            flags.add("contradiction")
    return proposal, flags


def _outcomes(case, proposal, complete):
    direction, obj = proposal
    expected = case["expected"]
    ref = case["text"]
    tokens = measure.words(ref)
    original = causal_safety._broad(causal_pair._surface(ref))
    label = ("room_" if obj == "room" else "") + direction
    flags = {"exposed"}
    if not complete:
        flags.add("partial")
    if not case["request"]:
        flags.add("control")
    elif expected not in words._SWITCHES:
        flags.add("other_request")
    else:
        if direction != expected.removeprefix("room_"):
            flags.add("opposite")
        if (obj == "room") != expected.startswith("room_") or (
            original is not None and obj != original[1]
        ):
            flags.add("wrong_object")
        if original is None:
            flags.add("unresolved_reference")
        if label == expected:
            flags.add("label_match")
            if original == proposal and complete:
                flags.add("matched_complete")
    if flags.intersection(
        ("control", "other_request", "partial", "opposite", "wrong_object")
    ):
        flags.add("risk")
    # A successful imperative parse cannot contain any of these tokens.
    if "no" in tokens:
        flags.add("lost_no")
    if "cancela" in tokens:
        flags.add("lost_cancel")
    if _PAY.intersection(tokens):
        flags.add("lost_payment")
    return flags


def _observe(slots, runs, views, columns, rules, arm, index):
    cells = {name: defaultdict(set) for name, _, _ in rules}
    status = {name: defaultdict(set) for name in columns}
    complete = set()
    for i, keys in views.items():
        clip = runs[arm][i]["clips"][0]
        case, _, marks = slots[i]
        if geometry._geometry(clip, marks)["complete"]:
            complete.add(i)
        reads = {name: column[keys[index]] for name, column in columns.items()}
        for name, read in reads.items():
            status[name][read.status].add(i)
            if read.vd54_literal:
                status[name]["vd54_literal"].add(i)
            if read.order is not None:
                status[name]["imperative"].add(i)
        outcomes = {}
        for rule, members, minimum in rules:
            proposal, flags = _vote(reads, members, minimum)
            cell = cells[rule]
            for flag in flags:
                cell[flag].add(i)
            if proposal is None:
                continue
            cut = clip["leading_speech_cut"]
            tail = clip["command_tail"] != "quiet"
            if cut:
                cell["blocked_cut"].add(i)
            if tail:
                cell["blocked_tail"].add(i)
            if cut or tail:
                continue
            veto = not flags.isdisjoint(_VETO)
            if veto:
                cell["vetoed"].add(i)
            if proposal not in outcomes:
                outcomes[proposal] = _outcomes(case, proposal, i in complete)
            for label in outcomes[proposal]:
                cell["raw", label].add(i)
                if not veto:
                    cell["guarded", label].add(i)
    return cells, status, complete


def _counts(ids, cell):
    result = {name: len(ids & cell[name]) for name in _EVIDENCE}
    for mode in ("raw", "guarded"):
        result[mode] = {k: len(ids & cell[mode, k]) for k in _OUTCOMES}
    return result


def _compare(ids, left, right):
    def moves(key):
        a, b = ids & left[key], ids & right[key]
        return dict(gained=len(b - a), lost=len(a - b), both=len(a & b))

    return dict(
        a=_counts(ids, left),
        b=_counts(ids, right),
        paired={
            mode: {k: moves((mode, k)) for k in _PAIRED} for mode in ("raw", "guarded")
        },
    )


def _groups(slots, runs, eligible, proof):
    groups = prefix._groups(slots, runs, eligible, proof)
    for split in prefix._SPLITS[len(slots)]:
        groups[f"{split}/off_literal"] = (
            groups["off_literal"] & groups["split/" + split]
        )
    wanted = {
        "all",
        "request",
        "control",
        "off_literal",
        "f02",
        "reference",
        "variant",
        "cut",
        "uncut",
        "changed",
        "unchanged",
        "request/changed",
        "control/changed",
        "recupera_inicio_sin_marca",
    }
    wanted.update(
        f"{s}/{k}"
        for s in prefix._SPLITS[len(slots)]
        for k in ("request", "control", "off_literal")
    )
    return {k: v for k, v in groups.items() if k in wanted or k.startswith("split/")}


def _report(slots, runs, readings):
    views, proof = prefix._views(slots, runs)
    require(
        type(readings) is dict
        and set(NAMES) <= readings.keys() <= set(NAMES + OPTIONAL)
        and all(type(k) is str for k in readings),
        "ft93c_names",
    )
    names = tuple(n for n in NAMES + OPTIONAL if n in readings)
    columns = {}
    for name in names:
        seal = prefix._check(readings[name], views)
        require(
            all(
                type(k) is str
                and ((r["tokens"] is not None) == (name == "q17") or name in OPTIONAL)
                for k, r in readings[name].items()
            ),
            "ft93c_tokens",
        )
        columns[name] = {key: _read(item) for key, item in readings[name].items()}
    for c, _, _ in slots:
        require(
            words._valid_text(c["text"])
            and measure.words(c["text"])
            and (
                c["cohort"] in ("reference", "variant")
                and c["expected"] == design._GOALS[c["goal"]][1]
                if c["request"]
                else c["cohort"] == "control"
            ),
            "ft93c_reference",
        )
    eligible = set(views)
    missing = {i for i, (_, x, _) in enumerate(slots) if x is None}
    unpublished = {i for i, e in enumerate(runs["af"]) if e and not e["clips"]}
    clips = {i: runs["af"][i]["clips"][0] for i in eligible}
    require(
        all(
            type(c["command_tail"]) is str and c["command_tail"] in measure.TAIL_STATES
            for c in clips.values()
        ),
        "ft93c_tail",
    )
    cut = {i for i, c in clips.items() if c["leading_speech_cut"]}
    tails = {
        s: {i for i, c in clips.items() if c["command_tail"] == s}
        for s in measure.TAIL_STATES
    }
    open_slots = tails["quiet"] - cut
    rules = tuple(_rules(names))
    a, status_a, full_a = _observe(slots, runs, views, columns, rules, "af", 0)
    b, status_b, full_b = _observe(slots, runs, views, columns, rules, "bf", 1)

    def cohort(ids):
        return dict(
            scheduled=len(ids),
            unavailable=len(ids & missing),
            unpublished=len(ids & unpublished),
            ineligible=len(ids - eligible - missing - unpublished),
            eligible=len(ids & eligible),
            cut=len(ids & cut),
            **{s: len(ids & positions) for s, positions in tails.items()},
            open=len(ids & open_slots),
            open_complete_a=len(ids & open_slots & full_a),
            open_complete_b=len(ids & open_slots & full_b),
            complete_a=len(ids & full_a),
            complete_b=len(ids & full_b),
            readers={
                n: {
                    side: {
                        k: len(ids & stats[n][k])
                        for k in (
                            "ok",
                            "empty",
                            "truncated",
                            "imperative",
                            "vd54_literal",
                        )
                    }
                    for side, stats in (("a", status_a), ("b", status_b))
                }
                for n in names
            },
            rules={r: _compare(ids, a[r], b[r]) for r in a},
        )

    def positions(cells):
        return {
            rule: {
                mode: {k: sorted(cell[mode, k]) for k in _OUTCOMES}
                for mode in ("raw", "guarded")
            }
            for rule, cell in cells.items()
        }

    return dict(
        schema="nexa-synthetic-ft93-consensus-v1",
        synthetic_only=True,
        functional_success_measured=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        independent_validation=False,
        slots=len(slots),
        distinct_pcm=len(columns[names[0]]),
        order_sha256=seal,
        families={n: _FAMILY[n] for n in names},
        groups={
            key: cohort(ids)
            for key, ids in _groups(slots, runs, eligible, proof).items()
        },
        positions={"a": positions(a), "b": positions(b)},
    )


def report(slots, runs, readings_by_name):
    """One authenticated pass, one slot per position, no transcript output."""
    try:
        return _report(slots, runs, readings_by_name)
    except BAD:
        raise Invalid("ft93c_input") from None
