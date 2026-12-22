"""WK352-W. Inert comparisons of two synthetic readings of the same crop.

Only Spanish letters, ASCII spaces and the punctuation below are eligible.
Check the original alphabet before NFC to exclude symbols with ASCII
canonical equivalents. Common decomposed accents, tilde and diaeresis must
compose into Spanish letters. A comma separates words even without a space.
A single period, question mark or exclamation mark may end the phrase.
ASCII spaces next to punctuation are immaterial. One inverted sign may
open the phrase, or the clause after the vocative and optional courtesy.
It must match its closing sign. Quotes and ellipses abstain.

The VD54-W literal and measure.words have distinct purposes. Two valid
nonempty word sequences can match without either proposing a switch.
The codes describe lexical observations only and confer no authority.
"""

import re
from unicodedata import normalize

from experiment import require
import measure
from voice_design_words import _literal, _valid_text

_LETTERS = "a-zA-ZáéíóúüñÁÉÍÓÚÜÑ"
_SOURCE = re.compile(rf"[{_LETTERS}\u0301\u0303\u0308 ,.¿?¡!]*")
_WORD = rf"(?:[¿¡] *)?[{_LETTERS}]+"
_PHRASE = re.compile(rf"{_WORD}(?:(?: +| *, *){_WORD})*(?: *[.?!])?")


def _read(text):
    if not _SOURCE.fullmatch(text):
        return None, []
    surface = normalize("NFC", text).strip(" ")
    if (
        not _PHRASE.fullmatch(surface)
        or surface.count("¿") + surface.count("¡") > 1
        or ("¿" in surface and not surface.endswith("?"))
        or ("¡" in surface and not surface.endswith("!"))
    ):
        return None, []
    opening = max(surface.find("¿"), surface.find("¡"))
    if opening > 0 and measure.words(surface[:opening]) not in (
        ["nexa"],
        ["nexa", "porfa"],
        ["nexa", "por", "favor"],
    ):
        return None, []
    tokens = measure.words(surface)
    return _literal(surface, tokens), tokens


def compare(primary: str, witness: str | None) -> dict:
    """Only None indicates a missing witness. Empty strings are observations."""
    require(
        _valid_text(primary) and (witness is None or _valid_text(witness)),
        "wk352w_text",
    )
    first, left = _read(primary)
    second, right = _read(witness or "")
    same_words = bool(left) and left == right
    semantic = first is not None and first == second
    return dict(
        primary=first,
        witness=second,
        same_words=same_words,
        semantic=semantic,
        exact=semantic and same_words,
        available=witness is not None,
    )
