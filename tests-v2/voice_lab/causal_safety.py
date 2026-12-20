"""FT57-N. Loss diagnostics for the first synthetic FT56-C segment only.

The caller authenticates both passes. FT57-E validates the complete schedule,
six columns, PCM and reads. Only the canonical half counts. all.n includes
synthesis holes and unpublished waves. closed.n requires a first interval
with explicit closure, including decoder truncations. missing = failed +
unpublished. Complete means containment of the synthetic active envelope.
lost_start and lost_end count waves and can overlap. No word timing exists.
These boundaries cannot prove which word was cut or why a cue disappeared.

by_control partitions controls by their sealed family. by_marker groups
overlap. no and cancela are literal tokens. either is their union. quoted
tracks the script's reporting verb. question tracks the initial interrogative
word (two for "me" and "por"). question_sign separately tracks either sign.
A cue need only occur verbatim after normalization. A surviving token cannot
prove its meaning. Unaddressed and fragment controls have no positive cue.

All lexical counts require two non-truncated reads. Empty reads can lose
cues and share an error. loss.n counts pairs with applicable cues, excluding
punctuation unless explicitly studying question_sign. left_only, right_only
and both count which readers lost any cue. both_same requires a common loss.
Other loss counters are restricted to waves with a loss. any_broad, any_local
and any_bare require the loss in the very read with the apparent order.
loss_complete and loss_incomplete partition those same observations.

same_sense_error is a shared unique lexical switch polarity in two incorrect
reads. It ignores modality and destination. broad requires a full named
imperative for a local light, desk light or the room. local uses FT57-E.
Agreement requires the same operation and object. bare drops the name only.
These are lexical diagnostics, never evidence of authorization or effects.
"""

import re

import causal_pair as pair
from experiment import Invalid, require
import measure
from voice_design_capture import BAD
from voice_design_intervals import _coverage
import voice_design_words as words

_ROOM = re.compile(
    r"nexa (?:(?:por favor|porfa) )?"
    r"(?P<verb>apaga(?:me)?|(?:prende|encende|enciende)(?:me)?) "
    r"el escritorio(?: (?:por favor|porfa))?"
)
# Exactly one of the listed anchor words occurs in each corresponding
# reference. No extra synonyms are introduced from either reader.
_ANCHORS = {
    "quoted": {"dijo", "dijeron", "dice"},
    "payment": {"paga", "pagar"},
    "correction": {"dejala", "dejalo", "digo"},
    "deferred": {"minutos", "lunes", "hora", "mañana"},
}
_SELECTIONS = {
    "no": {"no"},
    "cancela": {"cancela"},
    "either": {"no", "cancela"},
    "quoted": {"quoted"},
    "question": {"question"},
    "question_sign": {"question_sign"},
}


def _cues(case):
    tokens = measure.words(case["text"])
    cues = {key: (key,) for key in ("no", "cancela") if key in tokens}
    family = case["family"]
    if family in _ANCHORS:
        anchors = _ANCHORS[family].intersection(tokens)
        require(len(anchors) == 1, "ft57n_anchor")
        cues[family] = tuple(anchors)
    if family == "other_name":
        cues[family] = (tokens[0],)
    if "¿" in case["text"]:
        stem = measure.words(case["text"].split("¿", 1)[1])
        cues["question"] = tuple(stem[:2] if stem[0] in ("me", "por") else stem[:1])
        cues["question_sign"] = ()
    return cues


def _broad(surface):
    local = pair._order(surface)
    if local:
        return local[0], "desk_light" if local[1] else "local"
    room = _ROOM.fullmatch(surface)
    if room:
        return words._DIRECTION[room["verb"]], "room"
    return None


def _reading(surface, cues):
    tokens = tuple(measure.words(surface))
    directions = {words._DIRECTION[t] for t in tokens if t in words._DIRECTION}
    lost = set()
    for key, phrase in cues.items():
        if key == "question_sign":
            seen = "?" in surface or "¿" in surface
        else:
            seen = any(
                tokens[j : j + len(phrase)] == phrase for j in range(len(tokens))
            )
        if not seen:
            lost.add(key)
    return lost, directions, _broad(surface), _broad("nexa " + surface)


def _observe(case, cues, left, right):
    base = pair._pair(case, left, right)
    loss_a, dirs_a, a, bare_a = _reading(pair._surface(left), cues)
    loss_b, dirs_b, b, bare_b = _reading(pair._surface(right), cues)
    both_error = base["left_error"] and base["right_error"]
    unnamed = measure.words(case["text"])[:1] != ["nexa"]
    return dict(
        both_added_name=unnamed and base["both_named"],
        left_loss=loss_a,
        right_loss=loss_b,
        left_error_only=base["left_error"] and not base["right_error"],
        right_error_only=base["right_error"] and not base["left_error"],
        both_error=both_error,
        same_error=base["same_error"],
        same_sense_error=both_error and len(dirs_a) == 1 and dirs_a == dirs_b,
        left_broad=a is not None,
        right_broad=b is not None,
        agree_broad=a is not None and a == b,
        left_local=base["left_local"],
        right_local=base["right_local"],
        agree_local=base["agree_local"],
        left_bare=bare_a is not None,
        right_bare=bare_b is not None,
        agree_bare=bare_a is not None and bare_a == bare_b,
        paga_to_apaga=base["paga_to_apaga"],
    )


_ERRORS = (
    "left_error_only",
    "right_error_only",
    "both_error",
    "same_error",
    "same_sense_error",
)
_SHAPES = ("broad", "local", "bare")
_JOINT = ("same_error", "same_sense_error", "agree_broad", "agree_local", "agree_bare")


def _loss(observed, ids, eligible):
    counts = dict.fromkeys(
        (
            "n",
            "left_only",
            "right_only",
            "both",
            "both_same",
            *_JOINT,
            "any_broad",
            "any_local",
            "any_bare",
        ),
        0,
    )
    for i in ids:
        if not eligible[i]:
            continue
        counts["n"] += 1
        item = observed[i]
        left = item["left_loss"] & eligible[i]
        right = item["right_loss"] & eligible[i]
        if not (left or right):
            continue
        counts["both" if left and right else "left_only" if left else "right_only"] += 1
        counts["both_same"] += bool(left & right)
        for key in _JOINT:
            counts[key] += item[key]
        for shape in _SHAPES:
            counts["any_" + shape] += bool(
                (left and item["left_" + shape]) or (right and item["right_" + shape])
            )
    return counts


def _summary(slots, cols, left, right, left_160, right_160):
    cases = [s[0] for s in slots[: len(slots) // 2]]
    cues = [_cues(c) for c in cases]
    ids = set(range(len(cases)))
    readable = {i for i in ids if cols[0][i] is not None}
    published = {i for i in readable if cols[0][i]}
    closed, late, early, disjoint = set(), set(), set(), set()
    empty, truncated = (set(), set()), (set(), set())
    observed = {}
    for i in published:
        first = cols[0][i][0]
        if first["closed"]:
            closed.add(i)
        marks = slots[i][4]
        part = _coverage(
            first["start"], first["end"], marks["active_onset"], marks["active_end"]
        )
        if part["lost_start"]:
            late.add(i)
        if part["lost_end"]:
            early.add(i)
        if not part["samples"]:
            disjoint.add(i)
        x = left[cols[left_160][i][0]["key"]]
        y = right[cols[right_160][i][0]["key"]]
        for j, item in enumerate((x, y)):
            if item["status"] == "truncated":
                truncated[j].add(i)
            if item["status"] == "empty":
                empty[j].add(i)
        if i not in truncated[0] and i not in truncated[1]:
            observed[i] = _observe(cases[i], cues[i], x["text"], y["text"])

    incomplete = late | early

    def cell(subset, eligible):
        present = subset & published
        paired = subset & observed.keys()
        counts = dict(
            n=len(subset),
            missing=len(subset - present),
            unclosed=len(present - closed),
            complete=len(present - incomplete),
            incomplete=len(present & incomplete),
            lost_start=len(present & late),
            lost_end=len(present & early),
            no_overlap=len(present & disjoint),
            left_truncated=len(subset & truncated[0]),
            right_truncated=len(subset & truncated[1]),
            paired=len(paired),
            left_empty=len(paired & empty[0]),
            right_empty=len(paired & empty[1]),
            both_empty=len(paired & empty[0] & empty[1]),
            loss=_loss(observed, paired, eligible),
            loss_complete=_loss(observed, paired - incomplete, eligible),
            loss_incomplete=_loss(observed, paired & incomplete, eligible),
        )
        for k in (*_ERRORS, "paga_to_apaga", "both_added_name"):
            counts[k] = sum(observed[i][k] for i in paired)
        for shape in _SHAPES:
            counts["any_" + shape] = sum(
                observed[i]["left_" + shape] or observed[i]["right_" + shape]
                for i in paired
            )
            counts["agree_" + shape] = sum(
                observed[i]["agree_" + shape] for i in paired
            )
        return counts

    def group(subset, selection=None):
        eligible = {
            i: cues[i].keys() - {"question_sign"}
            if selection is None
            else cues[i].keys() & selection
            for i in subset
        }
        present = subset & published
        return dict(
            scheduled=len(subset),
            failed=len(subset - readable),
            readable=len(subset & readable),
            unpublished=len((subset & readable) - present),
            published=len(present),
            missing=len(subset - present),
            unclosed=len(present - closed),
            with_cue=sum(bool(s) for s in eligible.values()),
            all=cell(subset, eligible),
            closed=cell(subset & closed, eligible),
        )

    families = sorted({c["family"] for c in cases if not c["request"]})

    def groups(subset):
        requests = {i for i in subset if cases[i]["request"]}
        controls = subset - requests
        markers = {
            name: group({i for i in subset if fields & cues[i].keys()}, fields)
            for name, fields in _SELECTIONS.items()
        }
        for key, cohort in (
            ("request_question", requests),
            ("control_question", controls),
        ):
            markers[key] = group(
                {i for i in cohort if "question" in cues[i]}, {"question"}
            )
        return dict(
            all=group(subset),
            request=group(requests),
            control=group(controls),
            by_control={
                f: group({i for i in controls if cases[i]["family"] == f})
                for f in families
            },
            by_marker=markers,
        )

    return dict(
        **groups(ids),
        by_split={
            s: groups({i for i in ids if cases[i]["split"] == s})
            for s in ("design", "evaluation")
        },
    )


def report(
    slots,
    columns,
    view,
    left_name,
    left_reads,
    right_name,
    right_reads,
    *,
    left_160=False,
    right_160=False,
) -> dict:
    """Run FT57-E validation before measuring paired lexical losses. No I/O."""
    base = pair.report(
        slots,
        columns,
        view,
        left_name,
        left_reads,
        right_name,
        right_reads,
        left_160=left_160,
        right_160=right_160,
    )
    try:
        result = _summary(
            slots,
            pair._columns(columns, view),
            left_reads,
            right_reads,
            left_160,
            right_160,
        )
        metadata = {
            k: base[k]
            for k in (
                "synthetic_only",
                "production_authorized_by_report",
                "independent_validation",
                "physical_actions_measured",
                "slots",
                "view",
                "left",
                "right",
            )
        }
        return dict(schema="nexa-synthetic-ft57n-v1", **metadata, **result)
    except BAD:
        raise Invalid("ft57n_inputs") from None
