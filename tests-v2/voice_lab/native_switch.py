"""WT277-P. Inert local-light proposals on the same synthetic crop.

The caller authenticates the readers, their common PCM and the FT58-I2
receipts, including empty and whitespace-only complete peer reads. Only
the caller sees the peer token count and verifies truncation at its limit.
These synthetic observations never supply a missing name, infer independence
or authorize anything. Every contributing proposal still requires a veto.
"""

import re
from unicodedata import normalize

from experiment import Invalid, require
from hybrid_run import encode
import measure
import transfer_proposals as typed
import transfer_router as router
from voice_design_words import _valid_text

# Only a vocative or a courtesy can carry a comma. No generic punctuation
# stripping: even a plausible command in quotes or a question must abstain.
_SWITCH = re.compile(
    r"(?P<open>¡ ?)?"
    r"(?:(?P<name>nexa)(?: ?, ?| )(?P<inner>¡ ?)?)?"
    r"(?:(?P<before>por favor|porfa)(?: ?, ?| ))?"
    r"(?P<verb>apagá|apaga|prendé|prende|encendé|enciende) (?:la )?luz"
    r"(?:(?: ?, ?| )(?P<after>por favor|porfa))?"
    r"(?: ?(?P<stop>[.!]))?"
)


def _peer_text(peer):
    if peer is None:
        return ""
    require(
        type(peer) is dict
        and peer.keys() == {"text", "status"}
        and _valid_text(peer["text"])
        and type(peer["status"]) is str
        and peer["status"] in ("truncated", "ok" if peer["text"].strip() else "empty"),
        "wt277_peer",
    )
    # The token limit can hide more words, even when the excerpt looks
    # complete. FT58 skips it, so a shared digest cannot provide its vote.
    # An explicitly empty peer also abstains, including whitespace only.
    return peer["text"] if peer["status"] == "ok" else ""


def _read(text, receipts):
    # CT2 supplies a string without peer status. Bind even whitespace-only
    # nonempty bytes before checking the surface. They cannot vote.
    digest = router.key(text)
    if not text:
        return None
    raw = receipts.get(digest)
    require(type(raw) is dict, "wt277_receipt")
    try:
        row = router._receipt(encode(raw), digest)
    except (TypeError, ValueError, OverflowError, RecursionError):
        row = None
    if row is None:
        # Leave the handler before raising so the serializer is not chained.
        raise Invalid("wt277_receipt") from None

    surface = re.sub(r"[ \t]+", " ", normalize("NFC", text).lower()).strip(" ")
    m = _SWITCH.fullmatch(surface)
    if (
        not m
        or (m["before"] and m["after"])
        or (m["open"] and m["inner"])
        or ((m["open"] or m["inner"]) and m["stop"] != "!")
    ):
        return None
    intent = "light_off" if m["verb"].startswith("apag") else "light_on"
    # FT58-I2 supplies the fixed source room for an unqualified light.
    # An explicit room (even that same room) or a fixture never qualifies.
    if (
        row["named"] is bool(m["name"])
        and row["accepted"]
        and row["proposal"]
        and row["requires_veto"]
        and row["route"] == "domotics"
        and row["intent"] == intent
        and row["object"] == "light"
        and row["room"] == "escritorio"
        and not row["targeted"]
        and not row["explicit_room"]
        and not row["room_only"]
        and not row["other_slots"]
        and row["color"] is None
        and row["percent"] is None
    ):
        return row
    return None


def decisions(base, wla2, peer, receipts):
    """Return five separate observations of a synthetic crop.

    The missing-name case is exactly bridge is not None and joint is None.
    Otherwise a bridge can only repeat a joint proposal confirmed by the peer.
    """
    require(type(receipts) is dict, "wt277_receipts")
    a = _read(base, receipts)
    b = _read(wla2, receipts)
    p = _read(_peer_text(peer), receipts)
    first = a["intent"] if a and a["named"] else None
    adapted = b["intent"] if b and b["named"] else None
    joint = adapted if first and adapted and typed.same(a, b) else None
    paired = adapted if adapted and p and p["named"] and typed.same(b, p) else None
    # Normalize tokens only after screening both complete surfaces. A synonym
    # or an extra courtesy is a change beyond the missing vocative.
    omitted = (
        paired
        and a
        and not a["named"]
        and typed.same(a, b)
        and measure.words(normalize("NFC", base))
        == measure.words(normalize("NFC", wla2))[1:]
    )
    return dict(
        base=first,
        adapted=adapted,
        joint=joint,
        peer=paired,
        bridge=paired if joint or omitted else None,
    )
