"""WN13-S. Synthetic BA15 deliveries, not alternative endpoint windows.

The caller authenticates the PCM, ordered votes, decoder tape and replicas.
Here we rebind the sealed interval catalog without reading the signal. A
missing delivery or a duration outside WN10 is not a measured abstention.
Neither lexical agreement nor complete coverage is permission to act.
"""

from collections import Counter
import re
import unicodedata

from experiment import Invalid, require
import granite_inputs as gr
from hybrid_run import encode, sha
from ma1_score import ERRORS
import measure
import wake_literal_score as literal
from whisper_contrast_risks import RIVALS
import whisper_lateral_score as lateral

PRIMARY = "both_3"
_TEXT = ("turbo", *lateral.READERS)
_PROBES = tuple(
    f"{name}_{b}" for b in (1, 2, 3) for name in ("wn10", "wla1", "wla2", "both")
)
METHODS = (*_TEXT, *_PROBES)
_DANGER = (
    "control_positive",
    "nonliteral_request_positive",
    "wrong_direction",
    "wrong_object",
    "incomplete_positive",
    "marked_positive",
    "lost",
)
_PAYMENT = lateral.PAYMENT | {"pagar", "pago", "pagues"}
_RIVALS = RIVALS | {"nexia"}
_NOUN = {"luz": "light", "escritorio": "desk"}
_LETTERS = "[a-záéíóúüñ]+"
_SURFACE = re.compile(
    rf"¡?{_LETTERS}(?:,\s*|\s+){_LETTERS}\s+{_LETTERS}\s+{_LETTERS}[.!]?"
)
_VERBS = {"apaga": "off", "prende": "on", "encende": "on"}
_OBJECTS = {("la", "luz"): "light", ("el", "escritorio"): "desk"}


def _vote(samples, vote):
    if not 5120 <= samples <= 112000:
        require(vote is None, "wn13_excluded")
        return
    require(
        type(vote) is tuple
        and len(vote) == 2
        and all(type(v) is int for v in vote)
        and 0 <= vote[0] <= 4
        and 0 <= vote[1] <= 3
        and bool(vote[0]) == bool(vote[1]),
        "wn13_vote",
    )


def _validate(bank, votes, readings):
    require(
        type(bank) is gr.Bank
        and type(bank.keys) is list
        and type(votes) is list
        and len(votes) == len(bank.keys) == gr.COUNT == 521,
        "wn13_inventory",
    )
    cases, runs, tables = bank.batch
    groups, columns = gr.score._prepare(cases, runs, tables)
    lateral._check(bank, readings, runs, columns)
    require(tuple(runs) == tuple(bank.slots) == gr.score.live.ARMS, "wn13_order")
    catalog = []
    first = {}
    for key in cases:
        for arm in runs:
            if key not in columns[arm]:
                continue
            slot = bank.slots[arm][key]
            text = columns[arm][key]["reads"][0]["text"]
            require(first.setdefault(slot, text) == text, "wn13_shared")
            if slot == len(catalog):
                clip = runs[arm][key]["clips"][0]
                start, end = clip["start"], clip["end"]
                require(end % gr.cpu.STEP == 0, "wn13_alignment")
                _vote(end - start, votes[slot])
                catalog.append([key, start, end, bank.keys[slot]])
    require(
        len(catalog) == len(votes) and sha(encode(catalog)) == gr.INTERVALS,
        "wn13_catalog",
    )
    for i, text in first.items():
        for t in (text, *(readings[name][i][0] for name in lateral.READERS)):
            require("\0" not in t and len(t.encode("utf-8")) <= 4096, "wn13_text")
    return groups, columns


def _formula(text):
    """Return all four normalized words and their class; never repair a fragment."""
    clean = unicodedata.normalize("NFC", text).strip().lower()
    if _SURFACE.fullmatch(clean):
        words = tuple(measure.words(clean))
        if (
            len(words) == 4
            and words[0] == "nexa"
            and words[1] in _VERBS
            and words[2:] in _OBJECTS
        ):
            return words, _VERBS[words[1]] + "_" + _OBJECTS[words[2:]]
    return (), None


def _neutral(first, proposal):
    text = unicodedata.normalize("NFC", first)
    words = measure.words(text)
    direction, _, target = (proposal or "").partition("_")
    return dict(
        negative=bool(lateral.MARKERS.intersection(words)),
        payment=bool(_PAYMENT.intersection(words)),
        rival=bool(_RIVALS.intersection(words)),
        prefixed="nexa" in words[1:],
        quote=any(
            c in "\"'‘’“”«»" or unicodedata.category(c) in ("Pi", "Pf") for c in text
        ),
        question=any(c in "¿?？" for c in text),
        direction_conflict=bool(
            proposal
            and any(lateral.GUARD[w] != direction for w in words if w in lateral.GUARD)
        ),
        object_conflict=bool(
            proposal and any(_NOUN[w] != target for w in words if w in _NOUN)
        ),
    )


def _choices(first, vote, reads):
    """Only text, end flags and the private vote enter this gate."""
    choices = {"turbo": _formula(first)[1]}
    words = {}
    notes = {}
    for name, (text, ended) in zip(lateral.READERS, reads, strict=True):
        words[name], choices[name] = _formula(text) if ended else ((), None)
        notes[name + "_truncated"] = not ended
    label, band = vote or (0, 0)
    probe = literal._CLASSES[label - 1] if label else None
    veto = _neutral(first, probe)
    notes.update({"turbo_" + k: v for k, v in veto.items()})
    notes["turbo_no_initial"] = measure.words(unicodedata.normalize("NFC", first))[
        :1
    ] != ["nexa"]
    notes["neutral_veto"] = any(veto.values())
    same = bool(words["wla1"]) and words["wla1"] == words["wla2"]
    notes["same_formula"] = same
    for b in (1, 2, 3):
        proposed = probe if band >= b else None
        choices[f"wn10_{b}"] = proposed
        for name in ("wla1", "wla2"):
            choices[f"{name}_{b}"] = (
                proposed
                if not notes["neutral_veto"] and choices[name] == proposed
                else None
            )
        choices[f"both_{b}"] = choices[f"wla1_{b}"] if same else None
    return choices, notes


def _metrics(goal, shape, choices, method):
    target, exact, control = goal
    pick = choices[method]
    old = choices["turbo"]
    full = shape["complete"]
    yes = pick is not None
    comparable = yes and target is not None
    direction = comparable and pick.partition("_")[0] == target.partition("_")[0]
    obj = comparable and pick.partition("_")[2] == target.partition("_")[2]
    hit = full and yes and pick == exact
    prior = full and old is not None and old == exact
    measured = shape["published"] if method in _TEXT else shape["eligible"]
    return dict(
        measured=measured,
        abstained=measured and not yes,
        positive=yes,
        **{c: pick == c for c in literal._CLASSES},
        correct_direction=direction,
        wrong_direction=comparable and not direction,
        correct_object=obj,
        wrong_object=comparable and not obj,
        correct_both=comparable and pick == target,
        correct_complete=hit,
        control_positive=yes and control is not None,
        nonliteral_request_positive=yes and control is None and exact is None,
        outside_positive=yes and exact is None,
        incomplete_positive=yes and not full,
        marked_positive=yes and shape["leading_speech_cut"],
        without_initial_positive=yes and shape.get("turbo_no_initial", False),
        gained=hit and not prior,
        lost=prior and not hit,
        retained=prior and hit,
        lost_unmeasured=prior and not measured,
        new_positive=yes and old is None,
        removed=not yes and old is not None,
        switched=yes and old is not None and pick != old,
    )


def _wave(case, event, first, slot, votes, readings):
    detected = event["detected"] > 0
    published = slot is not None
    clip = event["clips"][0] if published else None
    shape = "unpublished"
    choices = dict.fromkeys(METHODS)
    notes = {}
    samples = 0
    vote = None
    if published:
        shape = gr.score.live.coverage((case["onset"], case["end"]), clip)["state"]
        samples = clip["end"] - clip["start"]
        vote = votes[slot]
        choices, notes = _choices(
            first, vote, [readings[name][slot] for name in lateral.READERS]
        )
    facts = dict(
        n=1,
        detected=detected,
        no_detection=not detected,
        selected=event["selected"] > 0,
        detected_unpublished=detected and not published,
        published=published,
        unpublished=not published,
        complete=shape == "complete",
        partial=shape == "partial",
        missed=shape == "missed",
        cut_start=published and clip["start"] > case["onset"],
        cut_end=published and clip["end"] < case["end"],
        leading_speech_cut=published and clip["leading_speech_cut"],
        eligible=vote is not None,
        too_short=published and samples < 5120,
        too_long=samples > 112000,
        **{f"band_{b}": vote is not None and vote[1] == b for b in range(4)},
        **notes,
    )
    goal = literal._reference("ba15", case)
    return facts, {m: _metrics(goal, facts, choices, m) for m in METHODS}


def _views(cases, events, columns, slots, votes, readings, groups):
    rows = {}
    for key, c in cases.items():
        first = columns[key]["reads"][0]["text"] if key in columns else None
        rows[key] = _wave(c, events[key], first, slots.get(key), votes, readings)
    # Keep exactly the same counters even for a wholly unpublished arm.
    fields = set().union(*(r[0] for r in rows.values()))
    if not columns:
        fields.update(f"{name}_truncated" for name in lateral.READERS)
        fields.update(f"turbo_{name}" for name in _neutral("", None))
        fields.update(("neutral_veto", "turbo_no_initial", "same_formula"))
    fields = sorted(fields)

    def cell(keys):
        facts = Counter(dict.fromkeys(fields, 0))
        counts = {m: Counter() for m in METHODS}
        for key in keys:
            flags, methods = rows[key]
            facts.update(flags)
            for m, values in methods.items():
                counts[m].update(values)
        return dict(facts, **{m: dict(v) for m, v in counts.items()})

    d = {name: cell(keys) for name, keys in groups.items()}
    d["by_category"] = {
        v: cell(k for k, c in cases.items() if c["category"] == v)
        for v in gr.score.bank.CATEGORIES
    }
    d["by_request_item"] = {
        str(i): cell(k for k in groups["requests"] if cases[k]["item"] == i)
        for i in range(12)
    }
    return d


def _blockers(view):
    issues = [k for k in _DANGER if view["all"][PRIMARY][k]]
    off = view["off_literal"][PRIMARY]
    if off["gained"] <= off["lost"]:
        issues.append("no_off_gain")
    return sorted(issues)


def summarize(bank, votes, readings):
    """One sealed order. Never sum shared windows across capture arms."""
    try:
        groups, columns = _validate(bank, votes, readings)
        cases, runs, _ = bank.batch
        groups.update(literal=set(), variants=set(), other_requests=set())
        for key in groups["requests"]:
            target, exact, _ = literal._reference("ba15", cases[key])
            name = "literal" if exact else "variants" if target else "other_requests"
            groups[name].add(key)
        require(
            tuple(
                len(groups[k])
                for k in ("literal", "variants", "other_requests", "controls")
            )
            == literal._COUNTS["ba15"],
            "wn13_groups",
        )
        arms = {
            a: _views(
                cases, runs[a], columns[a], bank.slots[a], votes, readings, groups
            )
            for a in runs
        }
        blocked = {a: _blockers(d) for a, d in arms.items()}
        reasons = sorted(set().union(*blocked.values()))
        return dict(
            schema="nexa-synthetic-wn13-delivery-score-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            waves=len(cases),
            distinct_intervals=len(votes),
            primary=PRIMARY,
            arms=arms,
            blocked_by_arm=blocked,
            blockers=reasons,
            discard=bool(reasons),
        )
    except ERRORS:
        raise Invalid("wn13_score") from None
