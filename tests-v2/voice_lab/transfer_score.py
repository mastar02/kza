"""FT57-BS. First-interval transcription diagnostics for the sealed FJ1 bank.

The caller verifies the VAD policy, closure bits, PCM keys and ASR pass.
This function has no audio. It binds the original ordered matrix, checks
every supplied interval and read, and never promotes a later interval.

Within each population 'all' charges missing and truncated first reads as
full-reference deletions. 'delivered' includes empty reads and open clips,
'closed' additionally requires a confirmed end. Use delivered or closed for
observed marker losses. WER weights reference words. Mixed request/control
totals have coverage only. Coverage uses the unpadded source span, including
pauses and synthesis margins. It cannot localize a word within that span.

literal_intent follows FT56-C's finite switch grammar (direction and light
versus room). formula_goal requires an entire normalized request formula
from the frozen 32-script FJ1 inventory with the same one of twelve goals.
Room-on formulas f03 and f05 stay distinct. Only complete script labels are
used. Quoted readings and question-marked imperatives receive no formula
credit. FT56-C markers still count literal "no" and "cancela". The separate
lost_negation flag covers any dropped distinct rate_views negation token,
including "nadie". Neither a lexical match nor a lost marker proves intent
or an effect.
"""

import addressed_words
import causal_voice as voice
import causal_words
from experiment import Invalid, require
import function_journey as fj
import journey_inputs as journey
import measure
import rate_views
from voice_design_capture import BAD
from voice_design_intervals import _coverage
import voice_design_pass as vd
import voice_design_words as words


def _cases(cases):
    require(
        type(cases) is dict
        and len(cases) == 1204
        and all(
            type(k) is str
            and type(c) is dict
            and c.keys() == fj.Case.__required_keys__
            and c["id"] == k
            for k, c in cases.items()
        ),
        "ft57bs_cases",
    )
    # _matrix derives annotations afresh. Check the supplied values as well
    # as its order-sensitive seal, so a stale label cannot be overwritten.
    canonical, info = fj._matrix(cases.values())
    require(
        cases == canonical and info["matrix_sha256"] == journey.MATRIX, "ft57bs_matrix"
    )
    return list(canonical.values())


def _validate(cases, column, readings):
    require(
        type(column) is list and len(column) == len(cases) and type(readings) is dict,
        "ft57bs_grid",
    )
    modes = set()
    for key, item in readings.items():
        require(
            type(key) is str
            and vd.PINS.fullmatch(key)
            and type(item) is dict
            and type(item.get("status")) is str,
            "ft57bs_read",
        )
        counted = item.get("tokens") is not None
        vd._check("q17" if counted else None, item)
        modes.add(counted)
    require(len(modes) <= 1, "ft57bs_mixed")

    lengths = {}
    for case, row in zip(cases, column, strict=True):
        require(type(row) is list, "ft57bs_row")
        previous = 0
        for part in row:
            require(
                type(part) is dict
                and part.keys() == {"start", "end", "key", "closed"}
                and type(part["start"]) is type(part["end"]) is int
                and previous <= part["start"] < part["end"] <= case["samples"]
                and part["start"] % voice.FRAME == part["end"] % voice.FRAME == 0
                and type(part["closed"]) is bool
                and type(part["key"]) is str
                and part["key"] in readings,
                "ft57bs_interval",
            )
            previous = part["end"]
            n = part["end"] - part["start"]
            require(
                n <= voice._LIMIT * voice.FRAME
                and lengths.setdefault(part["key"], n) == n,
                "ft57bs_length",
            )


def _formulas(rows):
    result = {}
    for c in rows:
        if c["request"]:
            key = tuple(measure.words(c["text"]))
            value = (c["goal"], "?" in c["text"])
            require(result.setdefault(key, value) == value, "ft57bs_conflict")
    require(len(result) == 32, "ft57bs_formulas")
    return result


def _score(case, text, formulas):
    score = causal_words._score(case, text)
    raw = text or ""
    hyp = tuple(measure.words(raw))
    negatives = set(rate_views.markers(measure.words(case["text"])))
    lost = bool(negatives.difference(hyp))
    goal, question = formulas.get(hyp, (None, False))
    # Word normalization strips punctuation. Keep quotation and question
    # boundaries from turning a reported imperative into a formula hit.
    if words._QUOTES.intersection(raw) or (not question and ("?" in raw or "¿" in raw)):
        goal = None
    control = goal is not None and not case["request"]
    score.update(
        reference_negation=int(bool(negatives)),
        lost_negation=int(lost),
        control_switch_lost_negation=int(lost and score["control_as_switch"]),
        formula_goal=int(goal is not None and goal == case["goal"]),
        wrong_formula_goal=int(
            goal is not None and case["request"] and goal != case["goal"]
        ),
        control_as_formula=int(control),
        control_formula_lost_marker=int(control and score["lost_either"]),
    )
    return score


def _report(cases, column, readings):
    rows = _cases(cases)
    _validate(rows, column, readings)
    formulas = _formulas(rows)
    scores, spans = {}, {}
    closed, delivered, multiple = set(), set(), set()
    sizes = [c["end"] - c["onset"] for c in rows]
    for i, (case, parts) in enumerate(zip(rows, column, strict=True)):
        text = None
        if parts:
            first = parts[0]
            spans[i] = _coverage(
                first["start"], first["end"], case["onset"], case["end"]
            )
            if len(parts) > 1:
                multiple.add(i)
            if first["closed"]:
                closed.add(i)
            item = readings[first["key"]]
            if item["status"] != "truncated":
                delivered.add(i)
                text = item["text"]
        scores[i] = _score(case, text, formulas)

    def group(ids, *, lexical=True):
        published = ids & spans.keys()
        missing = ids - published
        observed = ids & delivered
        marked = sum(sizes[i] for i in published)
        kept = sum(spans[i]["samples"] for i in published)
        coverage = dict(
            n=len(published),
            complete=sum(spans[i]["samples"] == sizes[i] for i in published),
            complete_closed=sum(
                spans[i]["samples"] == sizes[i] for i in published & closed
            ),
            no_overlap=sum(spans[i]["samples"] == 0 for i in published),
            lost_start=sum(spans[i]["lost_start"] > 0 for i in published),
            lost_end=sum(spans[i]["lost_end"] > 0 for i in published),
            marked_samples=marked,
            covered_samples=kept,
            lost_samples=marked - kept,
            lost_start_samples=sum(spans[i]["lost_start"] for i in published),
            lost_end_samples=sum(spans[i]["lost_end"] for i in published),
            unpublished_samples=sum(sizes[i] for i in missing),
        )
        group_stats = dict(
            scheduled=len(ids),
            unpublished=len(missing),
            published=len(published),
            multiple=len(ids & multiple),
            unclosed=len(published - closed),
            truncated=len(published - observed),
            coverage=coverage,
        )
        if lexical:
            group_stats.update(
                all=addressed_words._summed(scores, ids),
                delivered=addressed_words._summed(scores, observed),
                closed=addressed_words._summed(scores, observed & closed),
            )
        return group_stats

    def cohorts(ids):
        requested = {i for i in ids if rows[i]["request"]}
        reference = {i for i in requested if rows[i]["cohort"] == "reference"}
        off = {i for i in requested if rows[i]["goal"] == "f02"}
        return dict(
            all=group(ids, lexical=False),
            request=group(requested),
            reference=group(reference),
            variant=group(requested - reference),
            control=group(ids - requested),
            off_local=group(off),
            off_literal=group(off & reference),
        )

    def strata(field, aggregate):
        labels = sorted({r[field] for r in rows if r[field] is not None})
        return {
            k: aggregate({i for i, c in enumerate(rows) if c[field] == k})
            for k in labels
        }

    return dict(
        schema="nexa-synthetic-ft57bs-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        waves=len(rows),
        **cohorts(set(range(len(rows)))),
        by_split=strata("split", cohorts),
        by_profile=strata("profile", cohorts),
        by_goal=strata("goal", group),
        by_control=strata("control", group),
    )


def report(cases, column, readings) -> dict:
    """Score one authenticated short or pause column and one ASR pass."""
    try:
        return _report(cases, column, readings)
    except BAD:
        raise Invalid("ft57bs_inputs") from None
