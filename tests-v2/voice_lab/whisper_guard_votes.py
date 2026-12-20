"""WLA7-V. Blind diagnostic votes for one first pause, one pass at a time.

The first six arms use FT75 raw named, accepted specific votes. Each pair
requires exact typed agreement with WLA1, without vetoes from other readers.
The guards inspect all six readings. guard_one and guard_both require six
specific compatible interpretations. guard_one requires Nano or Q17 support,
guard_both requires both. guard_abstain uses guard_one's quorum but permits
finished silence and FT75 fillers without a specific interpretation. Unnamed
compatible nonvoters can abstain under FT75, never supply support or a veto
flag. The different model families can still share errors.

Return an intact voting receipt (WLA1 first, preferring a required veto).
These diagnostics have no label, later interval, acoustic tail state or
permission. The extra lexical screen catches some explicit conflicts and
unfinished clauses. It can over-veto and cannot detect shared omissions.
"""

import re
import unicodedata

import delivery_causal_votes as ft75
from experiment import Invalid, require
from hybrid_run import encode
from third_vote_report import words
from transfer_proposals import same
import transfer_router as router
from voice_design_capture import BAD
from whisper_contrast_risks import RIVALS
from whisper_lateral_score import GUARD, PAYMENT

NAMES = ("base", "wla1", "wla2", "turbo", "nano", "q17")
_PAIRS = ("base", "wla2", "turbo", "nano", "q17")
ARMS = (
    "wla1",
    *(f"wla1+{name}" for name in _PAIRS),
    "guard_one",
    "guard_both",
    "guard_abstain",
)

# Folding is only for vetoes. Never resubmit a changed text to the router.
_BOUNDARIES = RIVALS.union(
    PAYMENT,
    "y o pero sino tambien despues luego ademas aunque si salvo excepto "
    "cuando mientras correccion perdon quise queria arrepiento".split(),
)
_OPEN = frozenset("de del en al el la los las un una a con que por".split())


def _read(observation, outcomes) -> ft75._Read:
    require(
        type(observation) is tuple
        and len(observation) == 2
        and type(observation[1]) is bool,
        "wla7v_observation",
    )
    text, ended = observation
    digest = router.key(text)
    if not ended:
        return ft75._read({"status": "truncated"}, outcomes)
    # Even a finished empty string needs its own receipt. The dictionary can
    # include other positions, which must not influence this one.
    row = outcomes.get(digest)
    require(
        type(row) is dict and router._receipt(encode(row), digest) == row,
        "wla7v_receipt",
    )
    return ft75._read({"text": text, "status": "ok"}, outcomes)


def _uncertain(text, read):
    tokens = words(text)
    if (
        not read.words.isdisjoint(_BOUNDARIES)
        or "nexa" in tokens[1:]
        or any(w.startswith(("cancel", "anul")) for w in tokens)
        or any(unicodedata.category(c) == "Cf" for c in text)
        or text.rstrip().endswith(("...", "…", ",", ":", ";", "-", "—"))
        or (tokens and tokens[-1] in _OPEN)
    ):
        return True
    # A single projected change can hide an additional clause. Ignore
    # vocatives and courtesy-only fragments when counting those clauses.
    if (
        read.row["proposal"]
        and sum(
            bool(set(words(piece)) - ft75._FILLERS)
            for piece in re.split(r"[.!?,;:…\n]+", text)
        )
        > 1
    ):
        return True
    # A set of words would erase repeated commands in a single projection.
    directions = [GUARD[w] for w in tokens if w in GUARD]
    intent = read.row["intent"]
    return (
        len(directions) > 1
        or (directions == ["on"] and intent in {"light_off", "room_off"})
        or (directions == ["off"] and intent in {"light_on", "room_on"})
        or (intent in ft75._SPECIFIC and read.words <= ft75._FILLERS)
    )


def _guards(reads, observations):
    anchor = reads["wla1"].vote
    if anchor is None:
        return None, None, None
    support = sum(
        reads[name].vote is not None and same(anchor, reads[name].vote)
        for name in ("nano", "q17")
    )
    if not support:
        return None, None, None
    # _majority also checks nonvoters, opaque targets and every truncation.
    chosen = ft75._majority([reads["wla1"], *(reads[n] for n in _PAIRS)])
    if chosen is None or any(
        _uncertain(observations[n][0], r) for n, r in reads.items()
    ):
        return None, None, None
    strict = all(r.row["intent"] in ft75._SPECIFIC for r in reads.values())
    return (
        chosen if strict else None,
        chosen if strict and support == 2 else None,
        chosen,
    )


def votes(observations, outcomes):
    """Map ARMS to original receipts or None, without modifying either input."""
    require(
        type(observations) is dict
        and tuple(observations) == NAMES
        and all(type(name) is str for name in observations)
        and type(outcomes) is dict,
        "wla7v_inputs",
    )
    try:
        reads = {n: _read(obs, outcomes) for n, obs in observations.items()}
        anchor = reads["wla1"].vote
        pairs = [ft75._agree([anchor, reads[n].vote]) for n in _PAIRS]
        return dict(
            zip(ARMS, (anchor, *pairs, *_guards(reads, observations)), strict=True)
        )
    except BAD:
        raise Invalid("wla7v_invalid") from None
