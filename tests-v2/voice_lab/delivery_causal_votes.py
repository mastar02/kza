"""FT75-T. Blind first-pause interpretations on the synthetic FT57-BR grid.

The caller authenticates the calendar, both passes and the router projections.
Here each pass stands alone. A vote returns one original row, never a splice.
Specific interpretations include queries and clarifications. Even unanimous
agreement cannot establish whom speech addressed, consent or a device effect.

Singles, pairs and unanimity measure the named, accepted typed interpretation.
Majority additionally tests all three observations for contradictions, even
if the router accepted them. Truncation is uncertainty about a possible
withdrawal. Empty reads and closed-list fillers without typed content abstain.
An unnamed agreement cannot vote or supply veto metadata. Extra words beyond
one voting reading and the fillers make that agreement uncertain. If a target
or slot is opaque, distinct raw texts could describe different devices.

The lexical veto is a finite Spanish screen for the cues below, including
reported speech and other assistants. Folding is for inspection only. It can
over-veto (e.g. 'para') and cannot detect all names, paraphrases or shared
omissions. No labels, closure gate, later crops or physical actions enter it.
"""

import re
from typing import NamedTuple
import unicodedata

import causal_voice as voice
from experiment import require
from rate_views import NEGATIONS
from transfer_projection import _SPECIFIC
from transfer_proposals import same
from transfer_reads import NAMES
import transfer_router as router
import voice_design_pass as vd
from voice_design_words import _QUOTES

ARMS = (
    "turbo",
    "nano",
    "q17",
    "nano+turbo",
    "nano+q17",
    "q17+turbo",
    "majority",
    "unanimous",
)
_ORDER = ("nano", "q17", "turbo")
_FILLERS = frozenset(
    "nexa eh ah em mmm mm hmm um este bueno che hola por favor porfa ruido silencio".split()
)
# Include the alternate assistants in dispatch.rs, never as positive names.
_ALERTS = NEGATIONS.union(
    "nexia neza nexta nesa neska nexca nexo kaza alexa next necks siri google nexus "
    "cortana bixby asistente "
    "cita frase ejemplo texto dijo dije dice decia decir repeti repite repitio "
    "escuche cuento historia comillas "
    "anula anulalo basta para espera esperate cancela cancelalo cancelo cancelar "
    "olvida olvidalo olvidate deja dejalo dejala mejor retiro arrepenti "
    "mentira broma paga pagar".split()
)


class _Read(NamedTuple):
    row: dict | None
    words: frozenset[str]
    veto: bool

    @property
    def vote(self):
        r = self.row
        if r and r["named"] and r["accepted"] and r["intent"] in _SPECIFIC:
            return r
        return None


def _read(item, outcomes):
    if item["status"] != "ok":
        return _Read(None, frozenset(), item["status"] == "truncated")
    text = item["text"]
    key = router.key(text)
    row = outcomes.get(key)
    require(
        type(row) is dict
        and row.get("key") == key
        and same(row, row)
        and all(type(row[k]) is bool for k in router._FLAGS),
        "ft75t_projection",
    )
    # Match the initial word used by the router. No stripping of aliases or
    # courtesies and no edited string is ever submitted for another lookup.
    plain = unicodedata.normalize("NFD", text.lower())
    tokens = re.findall(
        r"\w+", "".join(c for c in plain if not unicodedata.category(c).startswith("M"))
    )
    words = frozenset(tokens)
    require(row["named"] == (tokens[:1] == ["nexa"]), "ft75t_name")
    veto = not _QUOTES.isdisjoint(text) or not _ALERTS.isdisjoint(words)
    return _Read(row, words, veto)


def _agree(rows):
    if len(rows) < 2 or None in rows or not all(same(rows[0], r) for r in rows[1:]):
        return None
    # In stable reader order, take the first intact row retaining the veto.
    return next((r for r in rows if r["requires_veto"]), rows[0])


def _majority(reads):
    if any(r.veto for r in reads):
        return None
    voters = [r for r in reads if r.vote is not None]
    chosen = _agree([r.row for r in voters])
    if chosen is None:
        return None
    # FT58-I2 collapses named fixtures and some settings to categories.
    # An identical key here refers to byte-identical, unedited input text.
    opaque = (
        chosen["room"] == "other"
        or chosen["color"] == "other"
        or chosen["other_slots"]
        or (chosen["targeted"] and not (chosen["room_only"] or chosen["explicit_room"]))
    )
    for r in reads:
        row = r.row
        if row is None:
            continue
        if row["intent"] not in _SPECIFIC:
            if (
                row["intent"] not in {"unknown", "blocked"}
                or row["proposal"]
                or row["room"]
                or row["object"]
                or not r.words <= _FILLERS
            ):
                return None
        elif opaque and row["key"] != chosen["key"]:
            return None
        elif r.vote is None:
            # Only a nonvoter remains to check: typed agreement among all
            # voting members (including a possible third) was required above.
            extra = r.words - _FILLERS
            if not same(row, chosen) or not any(extra <= v.words for v in voters):
                return None
    return chosen


def _pass(items, outcomes):
    reads = {name: _read(items[name], outcomes) for name in _ORDER}
    result = {name: reads[name].vote for name in ARMS[:3]}
    for arm in ARMS[3:6]:
        result[arm] = _agree([result[name] for name in arm.split("+")])
    result["majority"] = _majority(reads.values())
    result["unanimous"] = _agree([result[name] for name in _ORDER])
    return result


def votes(readings, outcomes, parts):
    """Return arm -> (forward, reverse) for views['pause'][i][0] or None."""
    require(
        type(readings) is dict and tuple(readings) == NAMES and type(outcomes) is dict,
        "ft75t_engines",
    )
    if parts is None:
        return dict.fromkeys(ARMS, (None, None))
    require(
        type(parts) is dict
        and parts.keys() == {"start", "end", "closed", "key"}
        and type(parts["start"]) is type(parts["end"]) is int
        and 0 <= parts["start"] < parts["end"]
        and parts["end"] - parts["start"] <= voice._LIMIT * voice.FRAME
        and parts["start"] % voice.FRAME == parts["end"] % voice.FRAME == 0
        and type(parts["closed"]) is bool
        and type(parts["key"]) is str
        and vd.PINS.fullmatch(parts["key"]),
        "ft75t_interval",
    )
    columns = ({}, {})
    for name, pair in readings.items():
        require(type(pair) is tuple and len(pair) == 2, "ft75t_pair")
        for column, source in zip(columns, pair, strict=True):
            require(type(source) is dict, "ft75t_column")
            item = source.get(parts["key"])
            require(
                type(item) is dict and type(item.get("status")) is str, "ft75t_read"
            )
            vd._check(name, item)
            column[name] = item
    first, second = (_pass(c, outcomes) for c in columns)
    return {arm: (first[arm], second[arm]) for arm in ARMS}
