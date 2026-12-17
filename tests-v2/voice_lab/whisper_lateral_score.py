"""WLA3. Score one order of paired, synthetic BA15 texts in memory.

The caller authenticates the inventory, runs the two orders and checks repeatability.
Only the four texts and the three end flags reach the substitution filter. It
returns either Turbo's original string or the entire WLA2 text.
No vote, score or agreement here constitutes permission to perform an action.

Scores keep BA15-W denominators, including blanks for unpublished waves. Changes
count normalized differences per published wave. A control becomes a request
only on an exact match to a normalized request script. Payment counts are
waves with a literal match, not a claim about the meaning of "paga".
Each arm must gain exact readings both over all publications and when
restricted to complete intervals. Neither a partial nor a missed interval
can rescue a tie on complete ones.
changed_address tracks initial Nexa. changed_target tracks the two eligible
nouns literally, and changed_direction compares nonempty sets of compatible
directions, including the homophones below. Only lexical_direction uses the
VX reference score. No confusion word earns an exact verb in that score.
Groups and capture arms overlap. Never add them as independent observations.
"""

from collections import Counter

import granite_score as score
import measure
from experiment import Invalid, require
from ma1_score import ERRORS

READERS = ("base", "wla1", "wla2")
FILTERS = ("position", "evidence")
ON = {"prende", "prendeme", "encende", "encendeme", "enciende"}
OFF = {"apaga", "apagame"}
PAYMENT = {"paga", "pagame", "pagada"}
# Compatibility constrains the direction of a proposed replacement. It does
# not award a recognized verb to a homophone in the inherited lexical scores.
CONFUSIONS = {
    "on": {"aprende", "aprenda", "prendele"},
    "off": PAYMENT | {"apagada", "apagale"},
}
MARKERS = score.rate.NEGATIONS | {"cancela"}
TARGETS = {"luz", "escritorio"}
# For the veto only. A payment word is ambiguous and never credited as an
# imperative. This mapping also catches incompatible neutral homophones.
GUARD = score.POLARITY | {
    w: direction for direction, words in CONFUSIONS.items() for w in words
}


def _select(first, base, wla1, wla2):
    """Return position and evidence, preserving Turbo even on spelling-only ties."""
    keep = first, first
    if not (base[1] and wla1[1] and wla2[1]):
        return keep
    texts = first, base[0], wla1[0], wla2[0]
    # Check raw text before words() can erase quotes, questions, hidden marks,
    # or unrecognized content. Only ordinary pauses and emphasis are allowed.
    if any(
        not (ch.isspace() or ch in ",.¡!…" or "a" <= ch <= "z" or ch in "áéíóúüñ")
        for text in texts
        for ch in text.lower()
    ):
        return keep
    words = [measure.words(t) for t in texts]
    old, neutral, left, right = words
    if (
        left != right
        or old == right
        or right[2:] not in (["la", "luz"], ["el", "escritorio"])
        or any(len(w) != 4 or w[0] != "nexa" or w[2:] != right[2:] for w in words)
    ):
        return keep
    verb = right[1]
    if verb not in ON | OFF:
        return keep
    compatible = CONFUSIONS["on" if verb in ON else "off"]
    if any(w[1] != verb and w[1] not in compatible for w in (old, neutral)):
        return keep
    return wla2[0], wla2[0] if neutral[1] == verb else first


def _check(bank, readings, runs, columns):
    n = len(bank.keys)
    require(
        n > 0
        and all(type(k) is str and k for k in bank.keys)
        and len(set(bank.keys)) == n,
        "wla3_keys",
    )
    score.live.diff._keys(readings, READERS)
    for series in readings.values():
        require(
            type(series) in (list, tuple)
            and len(series) == n
            and all(
                type(pair) in (list, tuple)
                and len(pair) == 2
                and type(pair[0]) is str
                and len(pair[0]) <= 4096
                and type(pair[1]) is bool
                for pair in series
            ),
            "wla3_readings",
        )
    score.live.diff._keys(bank.slots, score.live.ARMS)
    for arm in runs:
        score.live.diff._keys(bank.slots[arm], columns[arm])
    # Reconstruct the order of first appearance in granite_inputs.inventory.
    # A shifted crop of the same length is a different publication.
    catalog = {}
    for key in bank.batch[0]:
        for arm in runs:
            if key in columns[arm]:
                clip = runs[arm][key]["clips"][0]
                index = bank.slots[arm][key]
                interval = key, clip["start"], clip["end"]
                require(
                    type(index) is int
                    and index == catalog.setdefault(interval, len(catalog)),
                    "wla3_slot",
                )
    require(len(catalog) == n, "wla3_count")


def _project(bank, readings, columns):
    texts = {name: {arm: {} for arm in columns} for name in READERS + FILTERS}
    for arm, decoded in columns.items():
        for key, row in decoded.items():
            i = bank.slots[arm][key]
            first = row["reads"][0]["text"]
            for name in READERS:
                texts[name][arm][key] = readings[name][i][0]
            selected = _select(first, *(readings[name][i] for name in READERS))
            for name, text in zip(FILTERS, selected, strict=True):
                texts[name][arm][key] = text
    return texts


def _markers(words):
    return Counter(w for w in words if w in MARKERS)


def _changes(bank, columns, readings, scripts, groups, name, arm, texts):
    cases, runs, _ = bank.batch
    rows = {}
    for key, case in cases.items():
        i = bank.slots[arm].get(key)
        old = new = ref = ()
        shape = "unpublished"
        base_payment = truncated = False
        if i is not None:
            clip = runs[arm][key]["clips"][0]
            shape = score.live.coverage((case["onset"], case["end"]), clip)["state"]
            old = tuple(measure.words(columns[arm][key]["reads"][0]["text"]))
            new = tuple(measure.words(texts[key]))
            ref = tuple(measure.words(case["text"]))
            base_payment = bool(
                PAYMENT.intersection(measure.words(readings["base"][i][0]))
            )
            truncated = (
                not readings[name][i][1]
                if name in READERS
                else old != new and not all(readings[r][i][1] for r in READERS)
            )
        changed = old != new
        was = not case["request"] and old in scripts
        now = not case["request"] and new in scripts
        payment = bool(PAYMENT.intersection(old))
        before = {GUARD[w] for w in old if w in GUARD}
        after = {GUARD[w] for w in new if w in GUARD}
        rows[key] = dict(
            published=i is not None,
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
            changed_target=TARGETS.intersection(old) != TARGETS.intersection(new),
            lost_marker=bool(_markers(old) - _markers(new)),
        )
    return {
        group: {
            field: sum(rows[k][field] for k in keys)
            for field in next(iter(rows.values()))
        }
        for group, keys in groups.items()
    }


def _blockers(groups, changes, name):
    reasons = set()
    for group in ("requests", "off_literal"):
        counts = changes[group]
        delivered = groups[group]["paired"]["delivered"]["exact"]
        if delivered["gained"] <= delivered["lost"]:
            reasons.add("no_gain_delivered_" + group)
        if counts["complete_gained"] <= counts["complete_lost"]:
            reasons.add("no_gain_complete_" + group)
    requests = groups["requests"]
    if (
        requests["turbo"]["delivered"]["word_errors"]
        < requests[name]["delivered"]["word_errors"]
    ):
        reasons.add("worse_request_wer")
    if groups["all"]["paired"]["delivered"]["exact"]["lost"]:
        reasons.add("lost_exact")
    if changes["controls"]["changed"]:
        reasons.add("changed_control")
    if changes["controls"]["control_as_request_gained"] or any(
        groups["controls"]["paired"]["delivered"][field]["gained"]
        for field in ("lexical_risk", "initial_nexa_without_address")
    ):
        reasons.add("new_control_exposure")
    direction = requests["lexical_direction"]["paired"]
    if any(direction[k]["gained"] for k in ("opposite", "conflict")):
        reasons.add("new_wrong_direction")
    for flag in (
        "truncated",
        "changed_address",
        "changed_direction",
        "changed_target",
        "lost_marker",
    ):
        if changes["all"][flag]:
            reasons.add(flag)
    return sorted(reasons)


def summarize(bank, readings):
    """Evaluate one pass. Block each alternative on the union of all arm vetoes."""
    try:
        cases, runs, tables = bank.batch
        groups, columns = score._prepare(cases, runs, tables)
        _check(bank, readings, runs, columns)
        candidates = _project(bank, readings, columns)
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
                schema=f"nexa-synthetic-whisper-lateral-{name}-score-v1",
                lexical=True,
            )
            changes[name] = {
                arm: _changes(bank, columns, readings, scripts, groups, name, arm, data)
                for arm, data in texts.items()
            }
            if name in FILTERS:
                per_arm[name] = {
                    arm: _blockers(result, changes[name][arm], name)
                    for arm, result in scores[name]["arms"].items()
                }
                blocked[name] = sorted(set().union(*per_arm[name].values()))
        return dict(
            schema="nexa-synthetic-whisper-lateral-score-v1",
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
        raise Invalid("wla3_score") from None
