"""Ephemeral Spanish reading diagnostics. Never resolve an entity or authorize a command."""

import re
import unicodedata
from typing import NamedTuple


class Marks(NamedTuple):
    """Only four integers cross the review boundary. No input or token references."""

    address: int
    caution: int
    target: int
    action: int


_WORD = re.compile(r"\w+")
_QUOTES = frozenset("\"'\x60«»‹›‘’“”„‟‚‛「」『』")
_NEGATION = frozenset(("no", "ni", "nunca", "jamás", "jamas", "tampoco"))
_CANCEL = frozenset(
    ("cancelá", "cancela", "cancelalo", "cancélalo", "anulá", "anula", "olvidalo", "olvídalo")
)
_RETRACT = re.compile(r"\b(?:mejor no|no hagas nada|d[eé]jal[ao] (?:as[ií]|como est[aá]))\b")
_OBSTACLE = re.compile(
    r"\b(?:pag[aá]s?|pagar|p[aá]game|pag[oó]|pagu[eé]|dice|dicen|dijo|dijeron|cita|frase)\b"
)
_ON = frozenset(
    (
        "prende",
        "prendé",
        "prendeme",
        "préndeme",
        "encende",
        "encendé",
        "encendeme",
        "enciende",
        "enciendeme",
        "enciéndeme",
    )
)
_OFF = frozenset(("apaga", "apagá", "apagame", "apágame"))
_INFINITIVES = {"prender": 3, "encender": 3, "apagar": 4}
_REQUESTS = {
    "me prendés": 1,
    "me prendes": 1,
    "me encendés": 1,
    "me encendes": 1,
    "me apagás": 2,
    "me apagas": 2,
    **{
        f"{modal} {verb}": code - 2
        for modal in ("podés", "podes", "puedes")
        for verb, code in _INFINITIVES.items()
    },
}
_VERBS = _ON | _OFF | _INFINITIVES.keys() | {v.split()[-1] for v in _REQUESTS}

_OBJECT = r"(?P<object>la luz(?: de ac[aá]| del escritorio)?|el escritorio)"
_MENTIONS = re.compile(r"\b(?:la luz del escritorio|luz|escritorio)\b")
_POLITE = r"(?:por favor|porfa)"
_TARGET = re.compile(rf"(?:^| ){_OBJECT}(?: {_POLITE})?$")
# Only phrase boundaries accept punctuation. Matching the raw surface separately
# prevents a quote, cut, sentence break or discarded token from creating a formula.
_FORMULA = re.compile(
    r"(?P<outer>[¿¡])?nexa(?:, ?| )(?P<inner>[¿¡])?"
    rf"(?:(?P<prefix>{_POLITE})(?:, ?| ))?"
    rf"(?P<verb>[a-záé]+(?: [a-záé]+)?) {_OBJECT}"
    rf"(?:(?:, ?| )(?P<suffix>{_POLITE}))?(?P<end>[.!?])?"
)


def _action(surface: str) -> int:
    match = _FORMULA.fullmatch(surface)
    if not match or (match["prefix"] and match["suffix"]) or (match["outer"] and match["inner"]):
        return 0
    opener = match["outer"] or match["inner"]
    if opener and match["end"] != {"¿": "?", "¡": "!"}[opener]:
        return 0
    verb = match["verb"]
    if match["end"] == "?" or verb in _REQUESTS:
        return _REQUESTS.get(verb, 0)
    if verb in _ON:
        return 1
    if verb in _OFF:
        return 2
    return _INFINITIVES.get(verb, 0)


def marks(text: str) -> Marks:
    """Project one final string, never a partial match for action.

    address: 0 blank (all fields zero), 1 other, 2 first word exactly Nexa.
    caution: 1 negation, 2 cancellation/withdrawal, 3 both, in priority
    over 4 quotes, report/payment cues or conflicting names/verbs/objects.
    0 means no such cue detected, not that the content is safe.
    target: 0 other/absent, 1 la luz (de acá), 2 la luz del escritorio,
    3 el escritorio. A single nominal suffix, independent of the verb.
    action: 0 abstain, 1 on / 2 off imperative or complete polite request,
    3 on / 4 off bare infinitive with object. Positive only with address 2,
    caution 0 and target 1..3. The converse does not hold.

    Punctuation may be absent in ASR. A narration or a truncated
    quotation can leave the same words as a direct request. Never
    treat these diagnostics as evidence that someone gave an order.

    At most 2048 code points, printable, NFC, no residual combining marks
    or decoder sentinels. Preserve accents and sentence boundaries.
    """
    if type(text) is not str or len(text) > 2048 or not text.isprintable():
        raise ValueError
    surface = " ".join(unicodedata.normalize("NFC", text).lower().split())
    if "<unk>" in surface or "<blk>" in surface or any(unicodedata.category(c)[0] == "M" for c in surface):
        raise ValueError
    if not surface:
        return Marks(0, 0, 0, 0)

    words = _WORD.findall(surface)
    tokens = " ".join(words)
    address = 2 if words and words[0] == "nexa" else 1
    target = 0
    conflict = len(_MENTIONS.findall(tokens)) > 1
    if not conflict and (match := _TARGET.search(tokens)):
        obj = match["object"]
        target = 3 if obj == "el escritorio" else 2 if obj.endswith("del escritorio") else 1

    caution = int(not _NEGATION.isdisjoint(words))
    if not _CANCEL.isdisjoint(words) or _RETRACT.search(tokens):
        caution += 2
    if not caution and (
        conflict
        or not _QUOTES.isdisjoint(surface)
        or _OBSTACLE.search(tokens)
        or words.count("nexa") > 1
        or sum(word in _VERBS for word in words) > 1
    ):
        caution = 4
    action = _action(surface) if address == 2 and target and not caution else 0
    return Marks(address, caution, target, action)
