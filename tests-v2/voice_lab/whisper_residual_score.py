"""WLA4-S. Compare one pass of synthetic BA15 readings with the first Turbo text.

The caller verifies producers, signals, tokens, anchor parity and repeatability.
Only text and decoder EOS flags can enter the optional guarded projection.
Turbo has no EOS flag, so its observable condition is a complete nonempty form.
The scorer checks reference coverage and capture flags after projection.

Keep BA15-W denominators and WLA3 vetoes. Changes compare normalized words,
with separate raw question and quotation indicators. Expanded risk is a
control starting with Nexa and a POLARITY verb (including apagás and plurals)
without a negation or cancelá. Signed and plural risks are subsets. A payment
conversion loses a payment token while adding an off verb. These lexical
indicators cannot establish intent or authorize an action.
"""

import re

from experiment import Invalid, require
import granite_score as score
from ma1_score import ERRORS
import measure
import whisper_lateral_score as prior

READERS = ("base", "wla2", "residual")
GUARDED = "guarded"
FORM = re.compile(
    r"¡?nexa,? +[a-záéíóúüñ]+ +(la +luz|el +escritorio)( +por +favor)?[.!]?"
)
QUESTIONS = frozenset("¿?？")
QUOTES = frozenset("\"'«»“”‘’‹›")
PAYMENTS = prior.PAYMENT | {"pagar", "pagas"}
LOSSES = (
    "partial_changed",
    "missed_changed",
    "unsafe_capture_changed",
    "worse_words",
    "lost_correct_direction",
    "lost_content",
    "expanded_risk_gained",
    "plural_risk_gained",
    "signed_risk_gained",
    "question_lost",
    "quote_lost",
    "payment_to_off",
)


def _form(text):
    plain = text.lower().strip(" ")
    if not FORM.fullmatch(plain) or (plain.startswith("¡") and not plain.endswith("!")):
        return None
    words = measure.words(plain)
    if words[1] in prior.ON:
        direction = "on"
    elif words[1] in prior.OFF:
        direction = "off"
    else:
        return None
    return direction, words[2:]


def _select(first, base, wla2, residual):
    """Keep the entire first read or substitute the entire residual sentence."""
    form = _form(first)
    if form is None or any(
        not ended or _form(text) != form for text, ended in (base, wla2, residual)
    ):
        return first
    return first if measure.words(first) == measure.words(residual[0]) else residual[0]


def _valid(text):
    return (
        type(text) is str
        and len(text) <= 4096
        and "\0" not in text
        and len(text.encode()) <= 4096
    )


def _check(bank, readings, runs, columns):
    n = len(bank.keys)
    require(
        type(bank.keys) in (list, tuple)
        and n > 0
        and all(type(k) is str and k for k in bank.keys)
        and len(set(bank.keys)) == n
        and tuple(runs) == score.live.ARMS,
        "wla4_keys",
    )
    score.live.diff._keys(readings, READERS)
    for pairs in readings.values():
        require(
            type(pairs) in (list, tuple)
            and len(pairs) == n
            and all(
                type(p) in (list, tuple)
                and len(p) == 2
                and _valid(p[0])
                and type(p[1]) is bool
                for p in pairs
            ),
            "wla4_readings",
        )
    score.live.diff._keys(bank.slots, score.live.ARMS)
    for arm in runs:
        score.live.diff._keys(bank.slots[arm], columns[arm])
    # Exactly one slot per (wave, start, end), in first-appearance order.
    catalog = {}
    for key in bank.batch[0]:
        for arm in runs:
            if key not in columns[arm]:
                continue
            clip = runs[arm][key]["clips"][0]
            interval = key, clip["start"], clip["end"]
            i = bank.slots[arm][key]
            require(
                _valid(columns[arm][key]["reads"][0]["text"])
                and type(i) is int
                and i == catalog.setdefault(interval, len(catalog)),
                "wla4_slot",
            )
    require(len(catalog) == n, "wla4_count")


def _project(slots, readings, columns):
    texts = {name: {arm: {} for arm in columns} for name in (*READERS, GUARDED)}
    for arm, decoded in columns.items():
        for key, row in decoded.items():
            i = slots[arm][key]
            for name in READERS:
                texts[name][arm][key] = readings[name][i][0]
            texts[GUARDED][arm][key] = _select(
                row["reads"][0]["text"], *(readings[name][i] for name in READERS)
            )
    return texts


def _flags(text, words, control):
    question = bool(QUESTIONS.intersection(text))
    quote = bool(QUOTES.intersection(text))
    exposed = bool(
        control
        and words[:1] == ("nexa",)
        and score.POLARITY.keys() & set(words)
        and not prior.MARKERS.intersection(words)
    )
    return dict(
        question=question,
        quote=quote,
        expanded_risk=exposed,
        plural_risk=exposed and bool(score.PLURAL.keys() & set(words)),
        signed_risk=exposed and (question or quote),
    )


def _conversion(old, new):
    return sum(w in PAYMENTS for w in old) > sum(w in PAYMENTS for w in new) and sum(
        score.POLARITY.get(w) == "off" for w in old
    ) < sum(score.POLARITY.get(w) == "off" for w in new)


def _row(case, clip, first, candidate, base, truncated, scripts):
    shape = "unpublished"
    unsafe = False
    if clip is not None:
        shape = score.live.coverage((case["onset"], case["end"]), clip)["state"]
        unsafe = clip["leading_speech_cut"] or clip["command_tail"] != "quiet"
    control = not case["request"]
    old, new = tuple(measure.words(first)), tuple(measure.words(candidate))
    ref = tuple(measure.words(case["text"])) if clip is not None else ()
    changed = old != new
    was, now = control and old in scripts, control and new in scripts
    payment = bool(prior.PAYMENT.intersection(old))
    base_payment = bool(prior.PAYMENT.intersection(base))
    before = {prior.GUARD[w] for w in old if w in prior.GUARD}
    after = {prior.GUARD[w] for w in new if w in prior.GUARD}
    goal = case["expected"]
    row = dict(
        published=clip is not None,
        changed=changed,
        truncated=truncated,
        complete=shape == "complete",
        partial=shape == "partial",
        missed=shape == "missed",
        partial_changed=shape == "partial" and changed,
        missed_changed=shape == "missed" and changed,
        complete_gained=shape == "complete" and changed and new == ref,
        complete_lost=shape == "complete" and changed and old == ref,
        partial_exact=shape == "partial" and new == ref,
        missed_exact=shape == "missed" and new == ref,
        turbo_payment=payment,
        base_payment=base_payment,
        changed_turbo_payment=payment and changed,
        changed_base_payment=base_payment and changed,
        control_as_request=now,
        control_as_request_gained=now and not was,
        control_as_request_lost=was and not now,
        changed_address=(old[:1] == ("nexa",)) != (new[:1] == ("nexa",)),
        changed_direction=bool(before and after and before != after),
        changed_target=prior.TARGETS.intersection(old)
        != prior.TARGETS.intersection(new),
        lost_marker=bool(prior._markers(old) - prior._markers(new)),
        unsafe_capture_changed=unsafe and changed,
        worse_words=changed and measure.edits(ref, new) > measure.edits(ref, old),
        lost_correct_direction=(
            goal in ("on", "off", "room_on", "room_off")
            and score._direction(goal, old)["same"]
            > score._direction(goal, new)["same"]
        ),
        lost_content=bool(old and not new),
        payment_to_off=_conversion(old, new),
        base_payment_to_off=_conversion(base, new),
    )
    flags = _flags(first, old, control)
    for field, value in _flags(candidate, new, control).items():
        row["turbo_" + field] = flags[field]
        row[field] = value
        row[field + "_gained"] = value and not flags[field]
        row[field + "_lost"] = flags[field] and not value
    return row


def _changes(bank, columns, readings, scripts, groups, name, arm, texts):
    cases, runs, _ = bank.batch
    rows = {}
    for key, case in cases.items():
        clip, first, base, truncated = None, "", (), False
        i = bank.slots[arm].get(key)
        if i is not None:
            clip = runs[arm][key]["clips"][0]
            first = columns[arm][key]["reads"][0]["text"]
            base = measure.words(readings["base"][i][0])
            if name == GUARDED:
                truncated = first != texts[key] and not all(
                    readings[r][i][1] for r in READERS
                )
            else:
                truncated = not readings[name][i][1]
        rows[key] = _row(
            case, clip, first, texts.get(key, ""), base, truncated, scripts
        )
    return {
        group: {
            field: sum(rows[k][field] for k in keys)
            for field in next(iter(rows.values()))
        }
        for group, keys in groups.items()
    }


def _blockers(groups, changes, name):
    reasons = set(prior._blockers(groups, changes, name))
    reasons.update(field for field in LOSSES if changes["all"][field])
    return sorted(reasons)


def summarize(bank, readings):
    """One decision per method, vetoed by a regression in any capture arm."""
    try:
        cases, runs, tables = bank.batch
        groups, columns = score._prepare(cases, runs, tables)
        _check(bank, readings, runs, columns)
        candidates = _project(bank.slots, readings, columns)
        scripts = {tuple(measure.words(cases[k]["text"])) for k in groups["requests"]}
        scores, changes, blocked, per_arm = {}, {}, {}, {}
        for name, texts in candidates.items():
            scores[name] = score._report(
                cases,
                runs,
                groups,
                columns,
                texts,
                kind=name,
                schema=f"nexa-synthetic-whisper-residual-{name}-score-v1",
                lexical=True,
            )
            changes[name] = {
                arm: _changes(bank, columns, readings, scripts, groups, name, arm, data)
                for arm, data in texts.items()
            }
            per_arm[name] = {
                arm: _blockers(result, changes[name][arm], name)
                for arm, result in scores[name]["arms"].items()
            }
            blocked[name] = sorted(set().union(*per_arm[name].values()))
        return dict(
            schema="nexa-synthetic-whisper-residual-score-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            scores=scores,
            changes=changes,
            blocked_by=blocked,
            blocked_by_arm=per_arm,
        )
    except ERRORS:
        raise Invalid("wla4_score") from None
