"""FT57-E. First-segment agreement on the synthetic FT56-C grid.

The caller verifies the reader identities, passes, inventory and receipts.
Two different model IDs need not have statistically independent errors.
No engine, I/O, later utterance or active edge contributes to the decision
of which segment to score. The other segments are checked for integrity.

Each group has one row per scheduled forward slot. The mirror adds none.
all.n includes holes and unpublished waves. closed.n counts published first
segments marked closed, including truncated reads. In either cell, paired
requires two non-truncated reads. Empty reads can lose markers but never
supply an order. Two empty reads count as the same error. All lexical
counters use paired as their population. same_text ignores case, acute
accents, whitespace, neutral vocative/courtesy commas and one final stop.
sign_risk counts either read retaining other marks after this normalization.
Marker denominators count references containing those words. Loss means
at least one reader dropped a marker; both_lost_either need not be the same
marker. Absence, censoring and an omitted native closure never imply success.

Only whole imperatives with an explicit initial name are local candidates.
The two readers must give the same operation and object. "La luz de acá" is
local, "la luz del escritorio" is explicit, "el escritorio" is neither.
agree_literal additionally requires equal normalized wording. label_match_local
compares only the grid label. correct_local also requires a matching imperative
in the reference, including the object. Agreement is not authorization.
"""

import re
import unicodedata

import causal_inputs as inputs
import causal_voice
import causal_words
from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_capture import BAD
import voice_design_pass as vd
import voice_design_words as words

_HALF = vd.SLOTS // 2
_COLUMNS = {v + s for v in inputs.VIEWS for s in ("", "_160")}
_ACCENTS = str.maketrans("áéíóú", "aeiou")
# VD54-W's broader literal grammar also accepts questions and room orders.
# Here only the listed imperatives, object and optional courtesy may remain.
_ORDER = re.compile(
    r"nexa (?:(?:por favor|porfa) )?"
    r"(?P<verb>apaga(?:me)?|(?:prende|encende|enciende)(?:me)?) "
    r"la luz(?: de aca|(?P<desk> del escritorio))?"
    r"(?: (?:por favor|porfa))?"
)


def _surface(text):
    """Retain questions, quotations, extra stops and every unrecognized sign."""
    text = unicodedata.normalize("NFC", text).lower().translate(_ACCENTS)
    text = " ".join(text.split()).removesuffix(".").rstrip()
    text = re.sub(r" *, *", ", ", text)
    text = re.sub(r"^([a-zñ]+), ", r"\1 ", text)
    text = re.sub(r"\b(nexa|por favor|porfa), ", r"\1 ", text)
    return re.sub(r", (?=por favor$|porfa$)", " ", text)


def _order(text):
    match = _ORDER.fullmatch(text)
    if match:
        return (
            "off" if match["verb"].startswith("apaga") else "on",
            bool(match["desk"]),
        )
    return None


def _pair(case, left, right):
    a, b, ref = map(_surface, (left, right, case["text"]))
    x, y = words._score(case, a), words._score(case, b)
    u, v, target = map(_order, (a, b, ref))
    both = u is not None and v is not None
    agree = both and u == v
    label = agree and u[0] == case["expected"]
    correct = label and u == target
    lost = x["lost_either"] or y["lost_either"]
    return dict(
        same_text=a == b,
        same_error=a == b != ref,
        disagree_text=a != b,
        left_error=a != ref,
        right_error=b != ref,
        any_error=a != ref or b != ref,
        both_named=x["initial_nexa"] and y["initial_nexa"],
        left_local=u is not None,
        right_local=v is not None,
        one_local=(u is None) != (v is None),
        opposite=both and u[0] != v[0],
        object_disagree=both and u[1] != v[1],
        agree_local=agree,
        agree_desk_light=agree and u[1],
        agree_plain_local=agree and not u[1],
        agree_literal=agree and a == b,
        label_match_local=label,
        correct_local=correct,
        wrong_local=agree and not correct,
        wrong_object=agree and target is not None and u[1] != target[1],
        control_as_local=agree and not case["request"],
        other_request_as_local=agree
        and case["request"]
        and case["goal"] not in ("f01", "f02"),
        question_as_local=agree and ("?" in ref or "¿" in ref),
        sign_risk=any(re.search("[^a-zñ0-9 ]", t) for t in (a, b)),
        reference_no=x["reference_no"],
        reference_cancela=x["reference_cancela"],
        reference_either=x["reference_either"],
        reference_paga=x["reference_paga"],
        lost_no=x["lost_no"] or y["lost_no"],
        lost_cancela=x["lost_cancela"] or y["lost_cancela"],
        lost_either=lost,
        both_lost_either=x["lost_either"] and y["lost_either"],
        local_lost_either=agree and lost,
        paga_to_apaga=x["paga_to_apaga"] or y["paga_to_apaga"],
    )


def _columns(columns, name):
    pair = columns[name], columns[name + "_160"]
    for col in pair:
        require(type(col) is list and len(col) == vd.SLOTS, "ft57e_column")
        for row in col:
            require(
                row is None or type(row) is list and all(type(s) is dict for s in row),
                "ft57e_row",
            )
    if name != "native":
        return pair
    # A native source without a closure bit stays observable as unconfirmed.
    # Mixed schemas, including differences between padding modes, are invalid.
    fields = {"closed" in s for col in pair for row in col if row for s in row}
    require(len(fields) <= 1, "ft57e_closure")
    if fields != {False}:
        return pair
    return tuple(
        [None if row is None else [dict(s, closed=False) for s in row] for row in col]
        for col in pair
    )


def _bind(slots, columns, view, left, right):
    require(type(columns) is dict and columns.keys() == _COLUMNS, "ft57e_views")
    keys = set()
    for name in inputs.VIEWS:
        plain, padded = _columns(columns, name)
        cases = causal_words._validate(slots, plain, left)
        # Reconstruct both keys from the very same original interval. Comparing
        # canonical bytes also distinguishes bool from int in the padded mirror.
        projected = []
        for slot, row in zip(slots[:_HALF], plain[:_HALF], strict=True):
            parts = None if row is None else []
            for seg in row or ():
                span = seg["start"], seg["end"], seg["closed"]
                wave = slot[3]
                require(sha(wave[span[0] : span[1]]) == seg["key"], "ft57e_origin")
                pad = inputs._input({}, wave, span, True)
                keys.update((seg["key"], pad["key"]))
                parts.append(pad)
            projected.append(parts)
        require(encode(projected * 2) == encode(padded), "ft57e_padding")
        if name == view:
            selected = plain, padded
    require(keys and keys == left.keys() == right.keys(), "ft57e_population")
    for _, _, _, wave, marks in slots[:_HALF]:
        if wave is not None:
            causal_voice._validate(wave)
            require(
                sha((wave * 32768).astype("<i2")) == marks["pcm_sha256"], "ft57e_wave"
            )
    return cases, selected


def _report(
    slots, columns, view, left_name, left, right_name, right, left_160, right_160
):
    require(
        type(view) is str
        and view in ("native", "pause")
        and type(left_160) is type(right_160) is bool
        and left_name != right_name
        and left is not right,
        "ft57e_pair",
    )
    for name, reads in ((left_name, left), (right_name, right)):
        require(
            type(name) is str and name in vd.MODELS and type(reads) is dict,
            "ft57e_reader",
        )
        for key, item in reads.items():
            require(
                type(key) is str
                and type(item) is dict
                and type(item.get("status")) is str,
                "ft57e_read",
            )
            vd._check(name, item)
    cases, cols = _bind(slots, columns, view, left, right)
    first = {i: row[0] for i, row in enumerate(cols[0][:_HALF]) if row}
    closed = {i for i, part in first.items() if part["closed"]}
    delivered = {}
    truncated = [set(), set()]
    empty = [set(), set()]
    for i in first:
        a = left[cols[left_160][i][0]["key"]]
        b = right[cols[right_160][i][0]["key"]]
        for j, read in enumerate((a, b)):
            if read["status"] == "truncated":
                truncated[j].add(i)
            if read["status"] == "empty":
                empty[j].add(i)
        if i not in truncated[0] and i not in truncated[1]:
            delivered[i] = _pair(cases[i], a["text"], b["text"])

    fields = _pair(cases[0], "", "").keys()

    def cell(ids):
        paired = ids & delivered.keys()
        return dict(
            n=len(ids),
            paired=len(paired),
            left_empty=len(paired & empty[0]),
            right_empty=len(paired & empty[1]),
            both_empty=len(paired & empty[0] & empty[1]),
            **{k: sum(delivered[i][k] for i in paired) for k in fields},
        )

    def group(ids):
        readable = {i for i in ids if cols[0][i] is not None}
        present = ids & first.keys()
        return dict(
            scheduled=len(ids),
            failed=len(ids - readable),
            readable=len(readable),
            unpublished=len(readable - present),
            published=len(present),
            unclosed=len(present - closed),
            left_truncated=len(ids & truncated[0]),
            right_truncated=len(ids & truncated[1]),
            all=cell(ids),
            closed=cell(ids & closed),
        )

    def groups(ids):
        requests = {i for i in ids if cases[i]["request"]}
        off = {i for i in requests if cases[i]["goal"] == "f02"}
        return dict(
            all=group(ids),
            request=group(requests),
            control=group(ids - requests),
            off_local=group(off),
            off_literal=group({i for i in off if cases[i]["cohort"] == "reference"}),
        )

    ids = set(range(_HALF))
    return dict(
        schema="nexa-synthetic-ft57e-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        slots=vd.SLOTS,
        view=view,
        left=dict(name=left_name, lead_ms=160 if left_160 else 0),
        right=dict(name=right_name, lead_ms=160 if right_160 else 0),
        **groups(ids),
        by_split={
            split: groups({i for i in ids if cases[i]["split"] == split})
            for split in ("design", "evaluation")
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
    """Compare one authenticated pass per reader. No recognized text is returned."""
    try:
        return _report(
            slots,
            columns,
            view,
            left_name,
            left_reads,
            right_name,
            right_reads,
            left_160,
            right_160,
        )
    except BAD:
        raise Invalid("ft57e_inputs") from None
