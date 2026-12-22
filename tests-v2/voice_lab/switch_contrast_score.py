"""WK356-S. A paired synthetic BA15 contrast using the fixed WK352 rule.

The caller authenticates the bank, intervals, readings and diagnostics.
Only hypotheses enter _choices. A missing publication has no lexical
observation. Turbo is historical, never a second replicated run. Other
readers expose the two word-error numerators and their shared measured
reference_words denominator. An irregular witness invalidates all its
measurements, including abstentions and drift, for itself and its pairs.
The primary and other witness retain their own observations.

Method counts are positions, never a sum of orders. Proposed and risks
use either pass. Control exposure is the broad WK314 cue in every reader
of a method on at least one pass, distinct from a positive closed pattern.
Hits require the same literal decision twice (once for historical Turbo)
and full uncut geometry. A text drift veto remains even when the decision
is stable. Only current / wla1_cohere_words is the primary contrast.
A clear synthetic contrast conveys no authority to act.
"""

from addressed_effects import CATEGORIES
from experiment import Invalid, require
import lost_switch_words as rule
from lost_words import _Reading
import measure
from voice_design_words import _valid_text
import wake_literal_score as wn9

ARMS = ("current", "observe", "veto")
ORDERS = ("forward", "reverse")
PRIMARY = "wla1_cohere_words"
CT2 = ("base", "wla1", "wla2")
WITNESSES = ("cohere", "nano")
ENGINES = CT2 + WITNESSES
COUNT = 521
_NAMES = {v: k for k, v in wn9._EXPECTED.items()}
_FIELDS = "category item text target literal detected slot turbo complete cut".split()
_PAIRS = {
    f"{p}_{w}_{mode}": (p, w, flag)
    for p in CT2
    for w in WITNESSES
    for mode, flag in (("semantic", "semantic"), ("words", "exact"))
}
METHODS = ("turbo", *CT2, *_PAIRS)
_RISKS = (
    "control_positive nonliteral_request_positive wrong_direction wrong_object "
    "lost_negation incomplete_positive cut_positive raw_drift decision_drift lost"
).split()


def _mapping(obj, keys):
    return (
        type(obj) is dict
        and all(type(k) is str for k in obj)
        and obj.keys() == set(keys)
    )


def _catalog(rows):
    require(
        _mapping(rows, ARMS)
        and all(type(seq) is list and len(seq) == 1152 for seq in rows.values()),
        "wk356s_rows",
    )
    # GR5 allocates slots on first encounter in position-major, arm-minor
    # order. The same interval can be shared only within that position.
    seen = []
    for index, batch in enumerate(zip(*(rows[a] for a in ARMS), strict=True)):
        item = (index // 4) % 72
        for row in batch:
            require(
                _mapping(row, _FIELDS)
                and type(row["item"]) is int
                and row["item"] == item
                and type(row["category"]) is str
                and row["category"] == CATEGORIES[item // 12]
                and all(type(row[k]) is bool for k in ("detected", "complete", "cut"))
                and _valid_text(row["text"])
                and row["text"] == batch[0]["text"]
                and measure.words(row["text"]),
                "wk356s_row",
            )
            target, literal, _ = wn9._reference("ba15", row)
            for name, code in (("target", target), ("literal", literal)):
                value = row[name]
                require(
                    (value is None or type(value) is str) and value == _NAMES.get(code),
                    "wk356s_goal",
                )
            slot, text = row["slot"], row["turbo"]
            if slot is None:
                require(
                    text is None and not (row["complete"] or row["cut"]),
                    "wk356s_absent",
                )
                continue
            require(
                type(slot) is int
                and 0 <= slot <= len(seen)
                and slot < COUNT
                and row["detected"]
                and _valid_text(text),
                "wk356s_slot",
            )
            binding = index, text, row["complete"]
            if slot == len(seen):
                seen.append(binding)
            require(seen[slot] == binding, "wk356s_shared")
    require(len(seen) == COUNT, "wk356s_catalog")
    return [text for _, text, _ in seen]


def _validate(reads, diagnostics):
    require(
        _mapping(diagnostics, WITNESSES)
        and all(type(v) is int and v >= 0 for v in diagnostics.values()),
        "wk356s_diagnostics",
    )
    require(
        _mapping(reads, ENGINES)
        and all(
            _mapping(d, ORDERS)
            and all(
                type(ts) is list and len(ts) == COUNT and all(map(_valid_text, ts))
                for ts in d.values()
            )
            for d in reads.values()
        ),
        "wk356s_reads",
    )


def _choices(texts):
    """One blind pass. No reference, timing, outcome or identifier."""
    decisions = {p: rule.compare(texts[p], None)["primary"] for p in CT2}
    comparisons = {
        (p, w): rule.compare(texts[p], texts[w]) for p in CT2 for w in WITNESSES
    }
    for name, (p, w, flag) in _PAIRS.items():
        pair = comparisons[p, w]
        decisions[name] = pair["primary"] if pair[flag] else None
    return decisions


def _decode(turbo, reads, slot):
    passes = [{k: reads[k][o][slot] for k in ENGINES} for o in ORDERS]
    choices = [_choices(t) for t in passes]
    decisions = {"turbo": (rule.compare(turbo, None)["primary"],)}
    decisions.update({m: tuple(c[m] for c in choices) for m in METHODS[1:]})
    texts = {"turbo": (_Reading(turbo),)}
    texts.update({k: tuple(_Reading(t[k]) for t in passes) for k in ENGINES})
    return decisions, texts


def _reader(reference, observations, control, valid):
    result = dict(
        measured=valid,
        unverified=not valid,
        reference_words=len(reference.words) if valid else 0,
        raw_drift=valid and observations[0].raw != observations[-1].raw,
        word_drift=valid and observations[0].words != observations[-1].words,
    )
    prefixes = ("",) if len(observations) == 1 else ("forward_", "reverse_")
    for prefix, h in zip(prefixes, observations, strict=True):
        metrics = dict(
            word_errors=measure.edits(reference.words, h.words),
            empty=not h.words,
            exact=reference.words == h.words,
            initial_nexa=h.named,
            initial_nexa_correct=reference.named and h.named,
            initial_nexa_without_address=not reference.named and h.named,
            lost_negation=not reference.markers <= h.markers,
            control_exposure=control and h.exposure,
        )
        result.update({prefix + k: v if valid else 0 for k, v in metrics.items()})
    return result


def _hit(row, proposal):
    return (
        proposal is not None
        and proposal == row["literal"] == row["target"]
        and row["complete"]
        and not row["cut"]
    )


def _method(row, ref, name, decisions, texts, diagnostics):
    readers = _PAIRS[name][:2] if name in _PAIRS else (name,)
    valid = not any(diagnostics.get(k) for k in readers)
    picks = decisions[name]
    positive = [p for p in picks if p is not None] if valid else []
    any_yes = bool(positive)
    stable = any_yes and picks[0] == picks[-1]
    target = row["target"]
    control = row["category"] != "request"
    hit = stable and _hit(row, picks[0])
    old = _hit(row, decisions["turbo"][0])
    direction = [
        p.removeprefix("room_") == target.removeprefix("room_")
        for p in positive
        if target
    ]
    obj = [
        p.startswith("room_") == target.startswith("room_") for p in positive if target
    ]
    result = dict(
        measured=valid,
        unverified=not valid,
        proposed=any_yes,
        abstained=valid and not any_yes,
        stable_proposal=stable,
        raw_drift=valid and any(texts[k][0].raw != texts[k][-1].raw for k in readers),
        decision_drift=valid and picks[0] != picks[-1],
        control_exposure=valid
        and control
        and any(all(texts[k][i].exposure for k in readers) for i in range(len(picks))),
        control_positive=control and any_yes,
        nonliteral_request_positive=not control and row["literal"] is None and any_yes,
        correct_direction=len(direction) == len(picks) and all(direction),
        correct_object=len(obj) == len(picks) and all(obj),
        correct_both=stable and picks[0] == target,
        wrong_direction=False in direction,
        wrong_object=False in obj,
        lost_negation=any_yes
        and any(not ref.markers <= h.markers for k in readers for h in texts[k]),
        incomplete_positive=any_yes and not row["complete"],
        cut_positive=any_yes and row["cut"],
        hit=hit,
        gained=hit and not old,
        lost=valid and old and not hit,
        retained=old and hit,
        unverified_prior=not valid and old,
    )
    if name != "turbo":
        for order, pick in zip(ORDERS, picks, strict=True):
            result[order + "_proposed"] = valid and pick is not None
            result[order + "_hit"] = valid and _hit(row, pick)
    return result


def _groups(row):
    yield "all"
    if row["category"] != "request":
        yield "controls"
        yield row["category"]
        return
    yield "requests"
    yield "item_" + str(row["item"])
    yield "actions" if row["item"] < 10 else "queries"
    if row["target"] == "off":
        yield "local_off"
    if row["literal"]:
        yield "literal"
        yield row["literal"] + "_literal"
    else:
        yield "variants" if row["target"] else "other_requests"


def _published(row, decoded, diagnostics):
    ref = _Reading(row["text"])
    decisions, texts = decoded[row["slot"]]
    return dict(
        readers={
            k: _reader(ref, ts, row["category"] != "request", not diagnostics.get(k))
            for k, ts in texts.items()
        },
        methods={
            k: _method(row, ref, k, decisions, texts, diagnostics) for k in METHODS
        },
    )


def _panel(facts, schema):
    # Keep a fixed schema even if this group has no published interval.
    cell = dict.fromkeys(facts, 0)
    for section, metrics in schema.items():
        cell[section] = {k: dict.fromkeys(fields, 0) for k, fields in metrics.items()}
    return cell


def _add(totals, row):
    for k, value in row.items():
        totals[k] += value


def _view(rows, decoded, diagnostics, schema):
    cells = {}
    for row in rows:
        published = row["slot"] is not None
        facts = dict(
            n=1,
            detected=row["detected"],
            detected_unpublished=row["detected"] and not published,
            published=published,
            unpublished=not published,
            complete=row["complete"],
            incomplete=published and not row["complete"],
            cut=row["cut"],
            covered=row["complete"] and not row["cut"],
        )
        result = _published(row, decoded, diagnostics) if published else {}
        for label in _groups(row):
            if label not in cells:
                cells[label] = _panel(facts, schema)
            cell = cells[label]
            _add(cell, facts)
            for section, metrics in result.items():
                for name, values in metrics.items():
                    _add(cell[section][name], values)

    veto = {}
    for name in METHODS[1:]:
        total = cells["all"]["methods"][name]
        off = cells["off_literal"]["methods"][name]
        reasons = {k: total[k] for k in _RISKS}
        if name in _PAIRS:
            reasons["diagnostic"] = diagnostics[_PAIRS[name][1]]
        reasons["no_off_gain"] = int(off["gained"] <= off["lost"])
        veto[name] = {k: v for k, v in reasons.items() if v}
    return dict(groups=cells, veto=veto)


def report(rows, reads, diagnostics):
    """Summarize fixed BA15 arms and return the primary veto separately."""
    try:
        historical = _catalog(rows)
        _validate(reads, diagnostics)
        decoded = [_decode(t, reads, i) for i, t in enumerate(historical)]
        first = next(r for a in ARMS for r in rows[a] if r["slot"] is not None)
        schema = _published(first, decoded, diagnostics)
        arms = {a: _view(rows[a], decoded, diagnostics, schema) for a in ARMS}
        return dict(
            arms=arms,
            diagnostics=dict(diagnostics),
            veto=dict(arms["current"]["veto"][PRIMARY]),
        )
    except (LookupError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    raise Invalid("wk356s_input")
