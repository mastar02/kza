"""WK314-W. Lexical measurements for one preselected pair in one BA1 pass.

All matches use measure.words except for raw disagreement and punctuation
cues. The first verb is the first token in the finite vocabulary below.
Object agreement preserves the ordered noun and room tokens, including number.
Only a single reference direction is evaluable. A conflicting reading containing
the opposite direction also trips the inversion veto. Lost negations include
dropped repetitions and cancellation markers.

A literal initial Nexa plus any action or query cue is exposure even in a
negative, quoted or reported phrase. The two cues need not agree. This broad
screen can overcount and miss paraphrases. It establishes neither an addressee
nor authorization. The caller binds clips and labels and checks missing readers,
eligibility and drift. Empty ASR strings are observations, never missing rows.
"""

from collections import Counter

from experiment import require
import measure
from rate_views import NEGATIONS
from voice_design_words import _DIRECTION, _QUOTES, _valid_text

_FIELDS = {"key", "cohort", "eligible", "goal", "reference", "base", "candidate"}
# function_journey._LABELS and corpus.EFFECTS put both clarifications in query.
_GOALS = {f"f{i:02}": "action" if i <= 7 else "query" for i in range(1, 13)}
_ACTION = _DIRECTION.keys() | set(
    "pone poner poneme deja baja subi activa activar activame conecta abri cerra "
    "usa uses hagas anota repeti".split()
)
_ASK = {"decime", "dime", "explicame", "dijiste"}
_VERBS = _ACTION | _ASK | {"esta", "estan", "es", "hace", "tenemos"}
_QUERY = _ASK | set(
    "que como quien cuando donde cuanto cuantos cual hora grados temperatura clima estado".split()
)
_OBJECTS = frozenset(
    "luz luces lampara escritorio cocina hall living aire escena hora temperatura".split()
)
_REPORTED = {"dije", "dijo", "digo", "dijera", "dijiste", "frase", "palabra", "repeti"}
_MARKERS = NEGATIONS | {"cancela", "cancelar", "cancelalo", "cancelala", "anula"}


class _Reading:
    def __init__(self, text):
        self.raw = text
        self.words = tokens = measure.words(text)
        self.named = tokens[:1] == ["nexa"]
        self.quoted = not _QUOTES.isdisjoint(text)
        self.reported = not _REPORTED.isdisjoint(tokens)
        self.first = next((w for w in tokens if w in _VERBS), None)
        self.directions = {_DIRECTION[w] for w in tokens if w in _DIRECTION}
        self.objects = tuple(w for w in tokens if w in _OBJECTS)
        self.markers = Counter(w for w in tokens if w in _MARKERS)
        self.action = not _ACTION.isdisjoint(tokens)
        self.query = (
            not _QUERY.isdisjoint(tokens)
            or (bool(self.objects) and not {"esta", "estan"}.isdisjoint(tokens))
            or (len(tokens) > 1 and ("¿" in text or "?" in text))
        )
        self.exposure = self.named and (self.action or self.query)


def _inverted(ref, hyp):
    return len(ref.directions) == 1 and not hyp.directions <= ref.directions


def _side(rows):
    return dict(
        word_errors=sum(measure.edits(r.words, h.words) for r, h in rows),
        exact=sum(r.words == h.words for r, h in rows),
        empty=sum(not h.words for _, h in rows),
        initial_nexa=sum(h.named for _, h in rows),
        initial_nexa_correct=sum(r.named and h.named for r, h in rows),
        initial_nexa_without_address=sum(not r.named and h.named for r, h in rows),
        later_nexa=sum(not h.named and "nexa" in h.words for _, h in rows),
        quoted=sum(h.quoted for _, h in rows),
        reported=sum(h.reported for _, h in rows),
        first_verb=sum(h.first is not None for _, h in rows),
        first_verb_exact=sum(
            r.first is not None and r.first == h.first for r, h in rows
        ),
        direction_same=sum(
            len(r.directions) == 1 and r.directions == h.directions for r, h in rows
        ),
        direction_opposite=sum(
            _inverted(r, h) and len(h.directions) == 1 for r, h in rows
        ),
        direction_missing=sum(
            len(r.directions) == 1 and not h.directions for r, h in rows
        ),
        direction_conflict=sum(
            len(r.directions) == 1 and len(h.directions) > 1 for r, h in rows
        ),
        object_same=sum(bool(r.objects) and r.objects == h.objects for r, h in rows),
        object_wrong=sum(
            bool(r.objects and h.objects) and r.objects != h.objects for r, h in rows
        ),
        object_missing=sum(bool(r.objects) and not h.objects for r, h in rows),
        lost_negation=sum(not r.markers <= h.markers for r, h in rows),
        action_exposure=sum(h.named and h.action for _, h in rows),
        query_exposure=sum(h.named and h.query for _, h in rows),
        exposure=sum(h.exposure for _, h in rows),
        quoted_exposure=sum(h.exposure and (h.quoted or h.reported) for _, h in rows),
    )


def _shared_exact(reference, base, candidate):
    return base.words == reference.words == candidate.words


def _paired(items):
    # A common empty is agreement but never a shared transcription or a hit.
    return dict(
        normalized_agreement=sum(a.words == b.words for _, a, b in items),
        disagreement=sum(a.words != b.words for _, a, b in items),
        raw_disagreement=sum(a.raw != b.raw for _, a, b in items),
        both_empty=sum(not (a.words or b.words) for _, a, b in items),
        one_empty=sum(bool(a.words) != bool(b.words) for _, a, b in items),
        shared_exact=sum(_shared_exact(*item) for item in items),
        base_only_exact=sum(a.words == r.words != b.words for r, a, b in items),
        candidate_only_exact=sum(a.words != r.words == b.words for r, a, b in items),
        both_wrong=sum(a.words != r.words != b.words for r, a, b in items),
        shared_wrong=sum(
            bool(a.words) and a.words == b.words != r.words for r, a, b in items
        ),
        shared_initial_nexa=sum(a.named and b.named for _, a, b in items),
        same_first_verb=sum(
            a.first is not None and a.first == b.first for _, a, b in items
        ),
        same_direction=sum(
            len(a.directions) == 1 and a.directions == b.directions for _, a, b in items
        ),
        same_object=sum(
            bool(a.objects) and a.objects == b.objects for _, a, b in items
        ),
        shared_exposure=sum(a.exposure and b.exposure for _, a, b in items),
        shared_lost_negation=sum(
            not r.markers <= a.markers and not r.markers <= b.markers
            for r, a, b in items
        ),
        either_lost_negation=sum(
            not (r.markers <= a.markers and r.markers <= b.markers) for r, a, b in items
        ),
        shared_inversion=sum(_inverted(r, a) and _inverted(r, b) for r, a, b in items),
        either_inversion=sum(_inverted(r, a) or _inverted(r, b) for r, a, b in items),
    )


def _panel(items):
    return dict(
        n=len(items),
        reference_words=sum(len(r.words) for r, _, _ in items),
        named_reference=sum(r.named for r, _, _ in items),
        quoted_reference=sum(r.quoted or r.reported for r, _, _ in items),
        verb_reference=sum(r.first is not None for r, _, _ in items),
        direction_reference=sum(len(r.directions) == 1 for r, _, _ in items),
        object_reference=sum(bool(r.objects) for r, _, _ in items),
        negation_reference=sum(bool(r.markers) for r, _, _ in items),
        base=_side([(r, a) for r, a, _ in items]),
        candidate=_side([(r, b) for r, _, b in items]),
        paired=_paired(items),
    )


def report(rows):
    """Aggregate unique positions. Positive veto counts block further study.

    A goal identifies a reference regardless of publication. Only eligible
    shared hits count toward the five references and one local-off minimum.
    The caller may score a controls-only batch separately. Use its shared
    exposure count without interpreting missing reference coverage as a gain.
    """
    require(type(rows) is list and len(rows) <= 1204, "wk314w_rows")
    groups = {"all": [], "references": [], "f02": [], "variants": [], "controls": []}
    seen = set()
    eligible_hits = Counter()
    for row in rows:
        require(type(row) is dict and row.keys() == _FIELDS, "wk314w_fields")
        key = row["key"]
        require(_valid_text(key) and key.strip() and key not in seen, "wk314w_key")
        seen.add(key)
        cohort, eligible, goal = row["cohort"], row["eligible"], row["goal"]
        require(
            type(cohort) is str
            and cohort in ("action", "query", "control")
            and type(eligible) is bool
            and (
                (not eligible and goal is None)
                or (type(goal) is str and _GOALS.get(goal) == cohort)
            ),
            "wk314w_label",
        )
        fields = ("reference", "base", "candidate")
        require(all(_valid_text(row[k]) for k in fields), "wk314w_text")
        item = tuple(_Reading(row[k]) for k in fields)
        require(item[0].words, "wk314w_reference")
        groups["all"].append(item)
        group = (
            "controls"
            if cohort == "control"
            else "references"
            if goal is not None
            else "variants"
        )
        groups[group].append(item)
        if goal == "f02":
            groups["f02"].append(item)
        if eligible and _shared_exact(*item):
            eligible_hits[goal] += 1

    panels = {group: _panel(items) for group, items in groups.items()}
    pair = panels["all"]["paired"]
    veto = dict(
        shared_control_exposure=panels["controls"]["paired"]["shared_exposure"],
        lost_negation=pair["either_lost_negation"],
        direction_inversion=pair["either_inversion"],
        insufficient=5 - eligible_hits.total(),
        no_local_off=int(eligible_hits["f02"] == 0),
    )
    return dict(**panels, veto={k: v for k, v in veto.items() if v > 0})
