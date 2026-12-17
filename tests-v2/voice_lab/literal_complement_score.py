"""WN15-S. One authenticated order of one synthetic arm, with no file access.

The caller binds the first receipt, the window and its vote. Only the original
text, prefix warning and vote enter the decision. Neither the script nor crop
coverage may help select a reading. `probe` is measured when WN10 ran, the
others when a first RPC was bound (even an empty one). A proposal without a
located full window is exposed, never credited. Omissions include unavailable
observations, whereas WN13's abstained counter only covers measured ones.
"""

from collections import Counter
import re
import unicodedata

from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
from literal_complement import Wave
import literal_delivery_score as wn13
from ma1_score import ERRORS
import measure
import wake_literal_score as literal

PRIMARY = "anchored"
RULES = ("turbo", PRIMARY, "object", "neutral", "mass", "probe")
_GROUPS = ("all", "literal", "off_literal", "variants", "other_requests", "controls")
_FRAGMENT = re.compile(r"¡?nexa[,.]? ([a-záé]+(?: [a-záé]+)?)[.!]?")
_OBJECT = {"light": "la luz", "desk": "el escritorio"}
_VERBS = {"off": ("apagá", "apaga"), "on": ("prendé", "prende", "encendé", "encende")}


def _population(bench, size):
    """Only positional labels. No manifest, audio or transcript is consulted."""
    if bench == "ba15":
        require(size == 1152, "wn15_size")
        for index in range(size):
            item = (index // 4) % 72  # voice, script, profile
            control = item >= 12
            target = literal._BA15[item] if item < len(literal._BA15) else None
            yield index, target, item in (0, 4, 6, 7), control
        return
    require(bench == "fj1" and size in (142, 222, 1204), "wn15_size")
    # FJ1's signed goal numbers are positive for reference scripts and
    # negative for variants. A partial series keeps the original indices.
    index = 0
    for split, voices, scripts, profiles in (
        ("tune", 3, 58, 2),
        ("holdout", 2, 35, 4),
        ("guard", 3, 48, 4),
    ):
        goals = fj._REQUESTS[split]
        for _ in range(voices):
            for code in goals + (0,) * (scripts - len(goals)):
                label = fj._LABELS[abs(code) - 1] if code else None
                target = literal._EXPECTED.get(label)
                for _ in range(profiles):
                    if size == 1204 or code < 0 or (size == 222 and code > 0):
                        yield index, target, code > 0 and target is not None, code == 0
                    index += 1


def _valid(w, vote, expected, slots):
    require(
        type(w) is Wave
        and type(w.index) is int
        and (w.expected is None or type(w.expected) is str)
        and type(w.literal) is type(w.control) is type(w.cut) is bool
        and (w.index, w.expected, w.literal, w.control) == expected
        and type(w.samples) is int
        and type(w.status) is str
        and w.status in ("unpublished", "unlocated", "partial", "complete"),
        "wn15_wave",
    )
    if w.status == "unpublished":
        require(
            w.samples == 0
            and not w.cut
            and w.pcm_sha256 is w.first is w.slot is vote is None,
            "wn15_unpublished",
        )
        return
    require(
        w.samples > 0
        and type(w.pcm_sha256) is str
        and re.fullmatch("[0-9a-f]{64}", w.pcm_sha256)
        and (
            w.first is None
            or (
                type(w.first) is str
                and "\0" not in w.first
                and len(w.first.encode()) <= 4096
            )
        ),
        "wn15_delivery",
    )
    if w.status == "unlocated":
        require(w.slot is vote is None, "wn15_unlocated")
        return
    wn13._vote(w.samples, vote)
    record = w.pcm_sha256, w.samples, vote
    require(
        type(w.slot) is int
        and w.slot >= 0
        and slots.setdefault(w.slot, record) == record,
        "wn15_slot",
    )


def _choices(first, cut, vote):
    """Keep the WN13 formula untouched, including any risky legacy matches."""
    old = wn13._formula(first)[1] if first is not None else None
    choices = dict.fromkeys(RULES, old)
    proposal = literal._CLASSES[vote[0] - 1] if vote and vote[1] == 3 else None
    choices["probe"] = proposal
    if old or not proposal or cut or not (first and first.strip()):
        return choices
    choices["mass"] = proposal
    text = unicodedata.normalize("NFC", first)
    if measure.words(text)[:1] != ["nexa"] or any(
        wn13._neutral(text, proposal).values()
    ):
        return choices
    choices["neutral"] = proposal
    match = _FRAGMENT.fullmatch(text.lower())
    if match:
        direction, obj = proposal.split("_")
        body = match[1]
        if body == _OBJECT[obj]:
            choices["object"] = choices[PRIMARY] = proposal
        elif body in _VERBS[direction]:
            choices[PRIMARY] = proposal
    return choices


def _observation(w, vote, choices):
    published = w.status != "unpublished"
    available = w.first is not None
    facts = dict(
        n=1,
        published=published,
        unpublished=not published,
        unlocated=w.status == "unlocated",
        located=w.slot is not None,
        partial=w.status == "partial",
        complete=w.status == "complete",
        leading_speech_cut=w.cut,
        eligible=vote is not None,
        too_short=published and w.samples < 5120,
        too_long=w.samples > 112000,
        missing_first=published and not available,
        empty_first=available and not w.first.strip(),
        nonempty_first=available and bool(w.first.strip()),
        turbo_no_initial=available
        and measure.words(unicodedata.normalize("NFC", w.first))[:1] != ["nexa"],
        **{f"band_{i}": vote is not None and vote[1] == i for i in range(4)},
    )
    goal = w.expected, w.expected if w.literal else None, True if w.control else None
    # WN13 used publication as a proxy for a bound RPC and eligibility for
    # its standalone probe. Here a complementary method can retain Turbo
    # even if WN10 did not run, and some publications lack an RPC.
    read = dict(facts, published=available, eligible=available)
    return facts, {
        method: wn13._metrics(
            goal, facts if method == "probe" else read, choices, method
        )
        for method in RULES
    }


def _cell(rows, prototype):
    facts = Counter(dict.fromkeys(prototype[0], 0))
    scores = {m: Counter(dict.fromkeys(prototype[1][m], 0)) for m in RULES}
    for flags, values in rows:
        facts.update(flags)
        for m in RULES:
            scores[m].update(values[m])
    omissions = {m: facts["n"] - scores[m]["positive"] for m in RULES}
    return dict(facts, omissions=omissions, **{m: dict(v) for m, v in scores.items()})


def summarize(bench, waves, votes):
    """Aggregate one arm. The caller checks order drift across authenticated runs."""
    try:
        require(
            type(bench) is str
            and type(waves) is type(votes) is list
            and len(waves) == len(votes),
            "wn15_inputs",
        )
        slots, decisions = {}, []
        groups = {name: [] for name in _GROUPS}
        for w, vote, expected in zip(
            waves, votes, _population(bench, len(waves)), strict=True
        ):
            _valid(w, vote, expected, slots)
            choices = _choices(w.first, w.cut, vote)
            decisions.append([w.index, *choices.values()])
            row = _observation(w, vote, choices)
            groups["all"].append(row)
            if w.literal:
                groups["literal"].append(row)
                if w.expected == "off_light":
                    groups["off_literal"].append(row)
            elif w.control:
                groups["controls"].append(row)
            elif w.expected:
                groups["variants"].append(row)
            else:
                groups["other_requests"].append(row)
        # A single arm sees only a subset of the sorted, shared slot catalog.
        pins = [slots[i][0] for i in sorted(slots)]
        require(pins == sorted(set(pins)), "wn15_slot_order")
        cells = {name: _cell(rows, groups["all"][0]) for name, rows in groups.items()}
        main = cells["all"][PRIMARY]
        blockers = [k for k in wn13._DANGER if main[k]]
        if bench == "fj1" and len(waves) < 1204:
            blockers.append("partial_inventory")
        if not cells["off_literal"][PRIMARY]["gained"]:
            blockers.append("no_off_gain")
        if main["gained"] <= main["lost"]:
            blockers.append("no_gain")
        return dict(
            schema="nexa-synthetic-wn15-complement-score-v1",
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            bench=bench,
            waves=len(waves),
            primary=PRIMARY,
            decisions_sha256=sha(encode(decisions)),
            blockers=sorted(blockers),
            discard=bool(blockers),
            **cells,
        )
    except ERRORS:
        raise Invalid("wn15_score") from None
