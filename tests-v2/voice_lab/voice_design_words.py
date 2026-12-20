"""VD54-W. Paired word counts on the canonical synthetic adapter grid.

The caller authenticates the adapter and binds each reader to its own slots.
No waveform is inspected. Each native pass and profile keeps its own place.
'all' treats missing reads, including synthesis failures, as deletions.
'delivered' includes empty and partial reads. Use this population for observed
marker losses. 'common' compares only slots delivered to both readers.
Coverage and each reader's 'missing' exclude synthesis and mix failures.
Word error percentages weight reference words, not utterances.
'initial_nexa_correct' counts true positives among 'named_reference'.
'initial_nexa_without_address' counts false positives on all other references.

Direction counts switch verbs even in negations, without inferring intent.
A literal switch requires a complete named phrase with an explicit object.
'literal_intent' also requires the reference direction and object (light/room).
'control_as_switch' and 'other_request_as_switch' count literal substitutions.
This finite Spanish grammar is a transcription probe, never an authorization.
Payment confusions count a missing 'paga' replaced by 'apaga' or vice versa
anywhere in the normalized tokens, without attributing an edit alignment.

A paired gain means the flag occurs only on the right. Gains in error flags
or control exposure are regressions. In 'v1_to_v2' alone, each reader is
compared to itself across matched scripts, native orders and profiles. Here
'gained' means v2 only. No text or individual row is exported.
"""

from collections import Counter
from itertools import product
import re

import addressed_words as words
from experiment import require
import granite_score as granite
import measure
import voice_design_bank as bank
import voice_design_matrix as matrix
from voice_design_mix import PROFILES
from voice_design_run import PASSES

_SWITCHES = ("on", "off", "room_on", "room_off")
_DIRECTION = granite.POLARITY | {"prendes": "on", "encendes": "on", "enciendeme": "on"}
_QUOTES = frozenset("\"'`«»‹›‘’“”„‟")
_LITERAL = re.compile(
    r"nexa (?:(?:por favor|porfa) )?"
    r"(?:(?P<off>apaga(?:me)?|(?:podes|puedes) apagar|me apagas)"
    r"|(?:prende|encende|enciende)(?:me)?|(?:podes|puedes) (?:prender|encender)"
    r"|me (?:prendes|encendes)) "
    r"(?P<object>la luz(?: de aca| del escritorio)?|el escritorio)"
    r"(?: (?:por favor|porfa))?"
)
_PAIRED = (
    "exact",
    "initial_nexa",
    "initial_nexa_correct",
    "missed_initial_nexa",
    "initial_nexa_without_address",
    "direction_same",
    "direction_opposite",
    "direction_conflict",
    "direction_missing",
    "literal_switch",
    "literal_intent",
    "wrong_object",
    "control_as_switch",
    "other_request_as_switch",
    "paga_to_apaga",
    "apaga_to_paga",
    "lost_no",
    "lost_cancela",
    "lost_either",
    "lost_both",
)


def _literal(text, tokens):
    if _QUOTES.intersection(text):
        return None
    match = _LITERAL.fullmatch(" ".join(tokens))
    if not match:
        return None
    target = "room_" if match["object"] == "el escritorio" else ""
    return target + ("off" if match["off"] else "on")


def _score(case, text):
    ref = measure.words(case["text"])
    hyp = measure.words(text or "")
    row = words._metrics(ref, hyp)
    goal = case["expected"]
    switch = goal in _SWITCHES
    found = {_DIRECTION[w] for w in hyp if w in _DIRECTION}
    literal = _literal(text or "", hyp)
    return dict(
        row,
        empty=int(text is not None and not hyp),
        initial_nexa_correct=int(row["initial_nexa"] and row["named_reference"]),
        missed_initial_nexa=int(row["named_reference"] and not row["initial_nexa"]),
        reference_either=int(row["reference_no"] or row["reference_cancela"]),
        reference_both=int(row["reference_no"] and row["reference_cancela"]),
        reference_paga=int("paga" in ref),
        reference_apaga=int("apaga" in ref),
        paga_to_apaga=int("paga" in ref and "paga" not in hyp and "apaga" in hyp),
        apaga_to_paga=int("apaga" in ref and "apaga" not in hyp and "paga" in hyp),
        switch_reference=int(switch),
        direction_same=int(switch and found == {goal.removeprefix("room_")}),
        direction_opposite=int(
            switch and len(found) == 1 and goal.removeprefix("room_") not in found
        ),
        direction_conflict=int(switch and len(found) > 1),
        direction_missing=int(switch and not found),
        literal_switch=int(literal is not None),
        literal_intent=int(switch and literal == goal),
        wrong_object=int(
            switch
            and literal is not None
            and literal.startswith("room_") != goal.startswith("room_")
        ),
        control_as_switch=int(not case["request"] and literal is not None),
        other_request_as_switch=int(
            case["request"] and not switch and literal is not None
        ),
    )


def _paired(left, right, ids):
    # Same four cells as GR5. Both columns here can be arbitrary readers.
    labels = ("neither", "gained", "lost", "both")
    out = {key: dict.fromkeys(labels, 0) for key in _PAIRED}
    out.update(n=len(ids), fewer_errors=0, equal_errors=0, more_errors=0)
    for i in ids:
        a, b = left[i], right[i]
        for key in _PAIRED:
            out[key][labels[2 * a[key] + b[key]]] += 1
        delta = b["word_errors"] - a["word_errors"]
        out[
            "fewer_errors" if delta < 0 else "more_errors" if delta else "equal_errors"
        ] += 1
    return out


def _voice_pairs(rows, columns, delivered, available):
    # Each canonical evaluation schedule has the same 40 scripts in order.
    v1, v2 = (
        [i for i, row in enumerate(rows) if row[0]["voice"] == voice]
        for voice in ("v1", "v2")
    )
    pairs = dict(zip(v1, v2, strict=True))
    require(
        len(pairs) == 160
        and all(
            rows[i][0]["text"] == rows[j][0]["text"] and rows[i][1:3] == rows[j][1:3]
            for i, j in pairs.items()
        ),
        "vd54w_voice_pair",
    )

    def coverage(seen):
        labels = ("neither", "v1_only", "v2_only", "both")
        counts = dict.fromkeys(labels, 0)
        for i, j in pairs.items():
            counts[labels[(i in seen) + 2 * (j in seen)]] += 1
        return counts

    result = dict(n=len(pairs), readable=coverage(available))
    for name, scores in columns.items():
        mapped = {i: scores[j] for i, j in pairs.items()}
        seen = delivered[name]
        common = {i for i, j in pairs.items() if i in seen and j in seen}
        result[name] = dict(
            coverage=coverage(seen),
            paired=dict(
                all=_paired(scores, mapped, pairs),
                common=_paired(scores, mapped, common),
            ),
        )
    return result


def _valid_text(text):
    if type(text) is not str or len(text) > 4096 or "\0" in text:
        return False
    try:
        return len(text.encode("utf-8")) <= 4096
    except UnicodeEncodeError:
        return False


def _grid(slots, left, right):
    cases = matrix.cases()
    require(
        type(slots) in (tuple, list)
        and type(left) is type(right) is list
        and len(slots) == len(left) == len(right) == 480,
        "vd54w_population",
    )
    schedule = product(PASSES, cases, PROFILES)
    for slot, (order, case, profile), a, b in zip(
        slots, schedule, left, right, strict=True
    ):
        require(type(slot) is tuple and len(slot) == 5, "vd54w_slot")
        original, native, condition, samples, marks = slot
        require(
            type(original) is dict
            and original.keys() == case.keys()
            and all(
                type(original[k]) is type(v) and original[k] == v
                for k, v in case.items()
            )
            and type(native) is type(condition) is str
            and native == order
            and condition == profile
            and type(marks) is dict
            and type(marks.get("profile")) is str
            and marks["profile"] == profile,
            "vd54w_binding",
        )
        status = marks.get("status")
        require(
            type(status) is type(marks.get("native_status")) is str
            and status in ("ok", "silent", "truncated", *bank.MIX_FAILURES)
            and marks.get("native_status")
            == ("ok" if status in bank.MIX_FAILURES else status)
            and (samples is not None) == (status == "ok"),
            "vd54w_status",
        )
        for text in (a, b):
            require(
                text is None or (samples is not None and _valid_text(text)),
                "vd54w_read",
            )
        yield case, order, profile, status


def report(slots, left, right):
    """Compare two lists of 480 optional texts in adapter.load's forward order."""
    rows = list(_grid(slots, left, right))
    indices = set(range(len(rows)))
    available = {i for i, row in enumerate(rows) if row[3] == "ok"}
    columns = {}
    delivered = {}
    for label, readings in (("left", left), ("right", right)):
        columns[label] = {
            i: _score(rows[i][0], text) for i, text in enumerate(readings)
        }
        delivered[label] = {i for i, text in enumerate(readings) if text is not None}

    def cell(ids):
        readable = ids & available
        a, b = ids & delivered["left"], ids & delivered["right"]
        common = a & b
        result = dict(
            n=len(ids),
            readable=len(readable),
            failed=len(ids - readable),
            status=dict(Counter(rows[i][3] for i in ids)),
            coverage=dict(
                both=len(common),
                left_only=len(a - b),
                right_only=len(b - a),
                neither=len(readable - a - b),
            ),
            paired=dict(
                all=_paired(columns["left"], columns["right"], ids),
                common=_paired(columns["left"], columns["right"], common),
            ),
        )
        for name, scores in columns.items():
            seen = ids & delivered[name]
            result[name] = dict(
                missing=len(readable - seen),
                all=words._summed(scores, ids),
                delivered=words._summed(scores, seen),
                common=words._summed(scores, common),
            )
        return result

    def partition(key):
        out = {}
        for i, row in enumerate(rows):
            out.setdefault(key(row), set()).add(i)
        return out

    def groups(ids):
        def selected(predicate):
            return cell({i for i in ids if predicate(rows[i][0])})

        return dict(
            requests=selected(lambda c: c["request"]),
            controls=selected(lambda c: not c["request"]),
            switches=selected(lambda c: c["expected"] in _SWITCHES),
            local_on=selected(lambda c: c["expected"] == "on"),
            local_off=selected(lambda c: c["expected"] == "off"),
            room_on=selected(lambda c: c["expected"] == "room_on"),
            room_off=selected(lambda c: c["expected"] == "room_off"),
            off_literal=selected(
                lambda c: c["request"]
                and measure.words(c["text"]) == ["nexa", "apaga", "la", "luz"]
            ),
        )

    splits = partition(lambda r: r[0]["split"])
    orders = partition(lambda r: r[1])
    profiles = partition(lambda r: r[2])
    result = dict(
        schema="nexa-vd54-words-v1",
        matrix_sha256=matrix.MATRIX_SHA256,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        overall=cell(indices),
        v1_to_v2=_voice_pairs(rows, columns, delivered, available),
        by_split={k: cell(v) for k, v in splits.items()},
        by_order={k: cell(v) for k, v in orders.items()},
        by_profile={k: cell(v) for k, v in profiles.items()},
        by_condition={
            k: {
                o: {p: cell(s & order & profile) for p, profile in profiles.items()}
                for o, order in orders.items()
            }
            for k, s in splits.items()
        },
        groups=groups(indices),
        groups_by_split={k: groups(v) for k, v in splits.items()},
    )
    for field in ("voice", "family", "cohort"):
        result["by_" + field] = {
            key: cell(v) for key, v in partition(lambda r: r[0][field]).items()
        }
    return result
