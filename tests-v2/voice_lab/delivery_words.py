"""FT59-M. Lexical differences on the same synthetic BA1 wave and reader.

The caller authenticates WAVs, PCM, chronology and acquisition seals. Inspect
the native order delivery and only the first short and pause segments. Keep
forward and reverse separate. Original native Turbo is copied, not repeated.
Groups overlap. Only F01-F07 have scored reference words. No template,
routing, wake, authorization, speaker attribution or physical outcome.

Words follow measure.words. Presence means a token anywhere except for the
initial name and the literal prefix through the reference verb. A reported
single omission or substitution requires the entire remaining sequence to
agree. The first difference identifies a position, not its cause. Multiple
recognized verb candidates (even repetitions) are ambiguous. Without one,
"absent" requires only an ordered subsequence of the other reference words.
A payment or neighbor is never credited as a direction. Independent flags
retain questions, quotes and negations even if the verb itself is unchanged.
The direction flag applies only to the F01-F05 switch vocabulary. Light,
desk, yellow and forty flags report token presence anywhere, including the
room modifier in a lighting request. They do not imply target resolution.

The alias group is limited to the synthetic name-controls and WN13 rivals.
Paired presence, name, verb and object transitions use two usable reads on
one wave. Status transitions include the entire group. A recovered word
describes paired presence, not a newly understood request. No delivery,
blank, decoder truncation and nonblank punctuation alone remain distinct.
"""

from collections import Counter
from typing import NamedTuple

from causal_voice import FRAME
from experiment import Invalid, require
from hybrid_run import encode
from literal_delivery_score import _PAYMENT, _RIVALS
import measure
import name_controls
import rate_views
from transfer_reads import NAMES
import transfer_score
from voice_design_capture import BAD
import voice_design_pass as vd
from voice_design_words import _DIRECTION, _QUOTES
from whisper_lateral_score import CONFUSIONS

_GOALS = tuple(f"f{i:02}" for i in range(1, 8))
_VIEWS = ("native", "short", "pause")
_PAIRS = (("native", "short"), ("native", "pause"), ("short", "pause"))
_STATUS = ("absent", "empty", "truncated", "no_words", "ok")
_ALIASES = _RIVALS | {name.casefold() for name in name_controls.NAMES[1:]}
_NEIGHBOR = set.union(*CONFUSIONS.values()) - _PAYMENT
_VERBS = set(_DIRECTION) | {"pone", "deja"}
_HINTS = _VERBS | _PAYMENT | _NEIGHBOR
_FLAGS = (
    "initial_name",
    "through_verb",
    "verb_word",
    "same_direction",
    "article_word",
    "noun_word",
    "article_noun",
    "light_word",
    "desk_word",
    "yellow_word",
    "forty_word",
    "negative",
    "cancel",
    "question",
    "quote",
)
_ENTRY = {"key", "begin", "end", "kind", "complete", "leading_cut", "ambiguous"}


def _columns(readers, keys):
    require(type(readers) is dict and set(readers) == set(NAMES), "ft59m_engines")
    for engine, pair in readers.items():
        require(type(pair) is tuple and len(pair) == 2, "ft59m_pair")
        for col in pair:
            require(type(col) is dict and col.keys() == keys, "ft59m_keys")
            for item in col.values():
                require(
                    type(item) is dict and type(item.get("status")) is str, "ft59m_read"
                )
                vd._check(engine, item)


def _bind(cases, ledger, views, native, readings):
    rows = transfer_score._cases(cases)
    require(
        encode(rows) == encode(list(cases.values()))
        and type(ledger) is dict
        and list(ledger) == list(cases)
        and type(views) is dict
        and views.keys() == {"short", "pause"},
        "ft59m_grid",
    )
    lengths, spans, unique = {}, {}, {}

    def bind(i, start, end, key):
        # Both STT inputs use unpadded, same-rate f32. A shared interval
        # must have one digest, also across the two acquisitions.
        require(
            type(key) is str
            and vd.PINS.fullmatch(key)
            and lengths.setdefault(key, end - start) == end - start
            and spans.setdefault((i, start, end), key) == key
            and unique.get((i, key), start) == start,
            "ft59m_alias",
        )

    order = []
    counts = Counter()
    for i, (case, entry) in enumerate(zip(rows, ledger.values(), strict=True)):
        if entry is None:
            order.append(None)
            continue
        require(type(entry) is dict and entry.keys() == _ENTRY, "ft59m_entry")
        start, end = entry["begin"], entry["end"]
        require(
            type(start) is type(end) is type(entry["kind"]) is int
            and entry["kind"] in (1, 5)
            and 0 <= start < end <= case["samples"]
            and start % FRAME == end % FRAME == 0
            and end - start <= vd.CAPTURE_LIMIT
            and entry["complete"] is (start <= case["onset"] and case["end"] <= end)
            and type(entry["leading_cut"]) is type(entry["ambiguous"]) is bool,
            "ft59m_delivery",
        )
        # FT59-A has already proved that this native delivery occurs
        # at exactly one aligned position in this particular waveform.
        unique[i, entry["key"]] = start
        bind(i, start, end, entry["key"])
        counts[case["cohort"]] += 1
        order.append(entry["key"])
    require(counts == dict(reference=44, variant=88, control=180), "ft59m_counts")
    _columns(native, set(order) - {None})
    require(native["turbo"][0] == native["turbo"][1], "ft59m_turbo")
    columns = {"native": order}
    keys = set()
    for name, parts in views.items():
        transfer_score._validate(rows, parts, readings["turbo"][0])
        columns[name] = [p[0]["key"] if p else None for p in parts]
        for i, segments in enumerate(parts):
            for seg in segments:
                bind(i, seg["start"], seg["end"], seg["key"])
                keys.add(seg["key"])
    _columns(readings, keys)
    return rows, columns


def _role(word, desk):
    if word == "nexa":
        return "name"
    if word in _VERBS:
        return "verb"
    if word in {"la", "el", "las"}:
        return "article"
    if word == "escritorio":
        return "noun" if desk else "room"
    if word in {"luz", "luces"}:
        return "noun"
    if word in {"amarilla", "amarillo", "cuarenta"}:
        return "value"
    return "modifier"


def _verb(ref, hyp, pos):
    found = [w for w in hyp if w in _HINTS]
    if not found:
        rest = iter(ref[:pos] + ref[pos + 1 :])
        return "absent" if all(w in rest for w in hyp) else "other"
    if len(found) > 1:
        return "ambiguous"
    w = found[0]
    if w == ref[pos]:
        return "exact"
    if w in _PAYMENT:
        return "payment"
    if w in _NEIGHBOR:
        return "neighbor"
    if w in _DIRECTION and ref[pos] in _DIRECTION:
        return "same_direction" if _DIRECTION[w] == _DIRECTION[ref[pos]] else "opposite"
    return "other"


class _Read(NamedTuple):
    status: str
    parts: dict | None = None
    flags: frozenset = frozenset()


def _observe(case, item):
    if item is None:
        return _Read("absent")
    if item["status"] != "ok":
        return _Read(item["status"])
    raw = item["text"]
    hyp = measure.words(raw)
    if not hyp:
        return _Read("no_words")
    if case["goal"] not in _GOALS:
        return _Read("ok")

    ref = measure.words(case["text"])
    roles = [_role(w, case["expected"].startswith("room_")) for w in ref]
    pos, noun = roles.index("verb"), roles.index("noun")
    name = (
        "initial"
        if hyp[0] == "nexa"
        else "alias"
        if hyp[0] in _ALIASES
        else "later"
        if "nexa" in hyp
        else "missing"
    )
    light, desk = bool({"luz", "luces"}.intersection(hyp)), "escritorio" in hyp
    parts = dict(
        name=name,
        verb=_verb(ref, hyp, pos),
        object=("neither", "light", "desk", "both")[int(light) + 2 * int(desk)],
    )
    first = next(
        (i for i, w in enumerate(ref) if i >= len(hyp) or hyp[i] != w), len(ref)
    )
    if first < len(ref):
        role = roles[first]
        parts["first_difference"] = role
        if ref[first + 1 :] == hyp[first:]:
            parts["one_omission"] = role
        elif len(ref) == len(hyp) and ref[first + 1 :] == hyp[first + 1 :]:
            parts["one_substitution"] = role
    elif len(hyp) > len(ref):
        parts["first_difference"] = "extra"
    article = ref[noun - 1]
    flags = dict(
        initial_name=name == "initial",
        through_verb=ref[: pos + 1] == hyp[: pos + 1],
        verb_word=ref[pos] in hyp,
        same_direction=ref[pos] in _DIRECTION
        and parts["verb"] in ("exact", "same_direction"),
        article_word=article in hyp,
        noun_word=ref[noun] in hyp,
        article_noun=any(
            hyp[i - 1 : i + 1] == ref[noun - 1 : noun + 1] for i in range(1, len(hyp))
        ),
        light_word=light,
        desk_word=desk,
        yellow_word="amarillo" in hyp or "amarilla" in hyp,
        forty_word="cuarenta" in hyp,
        negative=bool(rate_views.markers(hyp)),
        cancel="cancela" in hyp,
        question="¿" in raw or "?" in raw,
        quote=bool(_QUOTES.intersection(raw)),
    )
    return _Read("ok", parts, frozenset(k for k, v in flags.items() if v))


def _cell(values, lexical):
    status = Counter(r.status for r in values)
    out = dict(status={k: status[k] for k in _STATUS})
    if lexical:
        seen = [r for r in values if r.status == "ok"]
        for k in (
            "name",
            "verb",
            "object",
            "first_difference",
            "one_omission",
            "one_substitution",
        ):
            out[k] = dict(Counter(r.parts[k] for r in seen if k in r.parts))
        out["presence"] = {k: sum(k in r.flags for r in seen) for k in _FLAGS}
    return out


def _paired(left, right, lexical):
    pairs = list(zip(left, right, strict=True))
    common = [(a, b) for a, b in pairs if a.status == b.status == "ok"]
    out = dict(
        common=len(common),
        status=dict(Counter(a.status + "_to_" + b.status for a, b in pairs)),
    )
    if lexical:
        for field in ("name", "verb", "object"):
            out[field] = dict(
                Counter(a.parts[field] + "_to_" + b.parts[field] for a, b in common)
            )
        out["presence"] = {}
        for k in _FLAGS:
            bins = dict.fromkeys(("neither", "gained", "lost", "both"), 0)
            for a, b in common:
                bins[
                    ("neither", "gained", "lost", "both")[
                        2 * (k in a.flags) + (k in b.flags)
                    ]
                ] += 1
            out["presence"][k] = bins
    return out


def _groups(rows, ledger):
    groups = {
        k: []
        for k in (
            "all",
            "request",
            "control",
            "other_request",
            "light",
            "off_literal",
            "desk_off_literal",
            *_GOALS,
            "light/absent",
            "light/complete",
            "light/partial",
            "light/leading_cut",
            "light/no_leading_cut",
            "light/ambiguous",
            "light/unambiguous",
            "light/switch",
            "light/room_modifier",
            "light/reference",
            "light/variant",
        )
    }
    for i, c in enumerate(rows):
        groups["all"].append(i)
        groups["request" if c["request"] else "control"].append(i)
        goal = c["goal"]
        if goal not in _GOALS:
            if c["request"]:
                groups["other_request"].append(i)
            continue
        groups["light"].append(i)
        groups[goal].append(i)
        if goal in _GOALS[:5]:
            groups["light/switch"].append(i)
        if not c["expected"].startswith("room_") and "escritorio" in measure.words(
            c["text"]
        ):
            groups["light/room_modifier"].append(i)
        groups["light/" + c["cohort"]].append(i)
        if c["cohort"] == "reference" and goal in ("f02", "f04"):
            groups["off_literal" if goal == "f02" else "desk_off_literal"].append(i)
        e = ledger[c["id"]]
        if e is None:
            groups["light/absent"].append(i)
        else:
            groups["light/complete" if e["complete"] else "light/partial"].append(i)
            groups[
                "light/leading_cut" if e["leading_cut"] else "light/no_leading_cut"
            ].append(i)
            groups["light/ambiguous" if e["ambiguous"] else "light/unambiguous"].append(
                i
            )
    return groups


def _arm(rows, columns, left, right, groups):
    views = {}
    for name in _VIEWS:
        col = left if name == "native" else right
        views[name] = [
            _observe(c, col[k] if k is not None else None)
            for c, k in zip(rows, columns[name], strict=True)
        ]
    result = {}
    for name, ids in groups.items():
        lexical = name not in ("all", "request", "other_request", "control")
        samples = {k: [values[i] for i in ids] for k, values in views.items()}
        result[name] = dict(
            n=len(ids),
            **{k: _cell(v, lexical) for k, v in samples.items()},
            paired={
                a + "_to_" + b: _paired(samples[a], samples[b], lexical)
                for a, b in _PAIRS
            },
        )
    return result


def report(cases, ledger, views, native, readings):
    """Return aggregated paired counts only. No model or file access."""
    try:
        rows, columns = _bind(cases, ledger, views, native, readings)
        groups = _groups(rows, ledger)
        engines = {
            engine: {
                name: _arm(
                    rows, columns, native[engine][i], readings[engine][i], groups
                )
                for i, name in enumerate(("forward", "reverse"))
            }
            for engine in NAMES
        }
        result = dict(
            schema="nexa-synthetic-ft59m-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            waves=len(rows),
            published=sum(x is not None for x in ledger.values()),
            engines=engines,
        )
        require(len(encode(result)) < 16 * 1024 * 1024, "ft59m_size")
        return result
    except BAD:
        raise Invalid("ft59m_input") from None
