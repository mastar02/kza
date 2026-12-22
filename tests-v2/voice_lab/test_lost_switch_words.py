"""WK352-W. Invented readings only. No bank, references or model receipts."""

from unicodedata import normalize

import pytest

from experiment import Invalid
from lost_switch_words import compare
import measure

OFF = "Nexa, apagá la luz"
ON = "Nexa, prendé la luz"
_FIELDS = ("primary", "witness", "same_words", "semantic", "exact", "available")
_OFF = ("apagá", "apágame", "podés apagar", "puedes apagar", "me apagás")
_ON = (
    "prendé",
    "prendeme",
    "encendé",
    "encendeme",
    "enciende",
    "enciéndeme",
    "podés prender",
    "puedes prender",
    "podés encender",
    "puedes encender",
    "me prendés",
    "me encendés",
)


def _check(a, b, first, second, same):
    actual = compare(a, b)
    assert type(actual) is dict and tuple(actual) == _FIELDS
    assert actual["primary"] == first and actual["witness"] == second
    assert actual["same_words"] is same
    semantic = first is not None and first == second
    assert actual["semantic"] is semantic
    assert actual["exact"] is (semantic and same)
    assert actual["available"] is (b is not None)
    assert compare(a, b) == actual


@pytest.mark.parametrize(
    "verb,direction", [(v, "off") for v in _OFF] + [(v, "on") for v in _ON]
)
@pytest.mark.parametrize(
    "target,prefix",
    [
        ("la luz", ""),
        ("la luz de acá", ""),
        ("la luz del escritorio", ""),
        ("el escritorio", "room_"),
    ],
)
@pytest.mark.parametrize(
    "template",
    [
        "Nexa,{body}",
        "  NEXA , ¿por favor, {body}?  ",
        "¡Nexa   {body},porfa!",
        "Nexa, porfa, {body}, por favor.",
    ],
)
def test_complete_vd54_switches_and_decomposed_readings(
    verb, direction, target, prefix, template
):
    # 17 verb forms x 4 objects x 4 courtesy and punctuation variants.
    text = template.format(body=verb + " " + target)
    equivalent = normalize("NFD", text.upper())
    code = prefix + direction
    _check(text, equivalent, code, code, True)


@pytest.mark.parametrize(
    "a,b,first,second,same",
    [
        (OFF, None, "off", None, False),
        ("", None, None, None, False),
        ("", "", None, None, False),
        ("  ", " ", None, None, False),
        ("?", ".", None, None, False),
        (OFF, "", "off", None, False),
        ("", OFF, None, "off", False),
        (OFF, "NEXA,APAGA LA LUZ!", "off", "off", True),
        (
            "Nexa, ¿me prendés el escritorio?",
            "nexa me prendes el escritorio",
            "room_on",
            "room_on",
            True,
        ),
        (OFF, "Nexa, ¿podés apagar la luz?", "off", "off", False),
        (OFF, "Nexa, apagá la luz del escritorio", "off", "off", False),
        (ON, "Nexa encendé la luz de acá.", "on", "on", False),
        (OFF, ON, "off", "on", False),
        (OFF, "Nexa apagá el escritorio", "off", "room_off", False),
        (
            "Nexa apagá el escritorio",
            "Nexa prendé el escritorio",
            "room_off",
            "room_on",
            False,
        ),
        ("no apagues", "NO APAGUES!", None, None, True),
        ("Nexa no apagá la luz", "NEXA, NO APAGA LA LUZ.", None, None, True),
        ("Niño pingüino", "NIN\u0303O PINGU\u0308INO", None, None, True),
        ("Niño", "Nino", None, None, False),
        ("Mañana", "MAÑANA por favor", None, None, False),
    ],
)
def test_words_meaning_and_availability_are_distinct(a, b, first, second, same):
    _check(a, b, first, second, same)
    if b is not None:
        _check(b, a, second, first, same)


@pytest.mark.parametrize(
    "text",
    [
        "Apagá la luz",
        "Apagá la luz, Nexa",
        "Alexa apagá la luz",
        "Nexa pagá la luz",
        "Nexa apagar la luz",
        "Nexa apagá luz",
        "Nexa apagá las luces",
        "Nexa apagá la luz de cocina",
        "Nexa apagá la luz del living",
        "Nexa activá la luz",
        "Nexa prendé el living",
        "Nexa desactivá el escritorio",
        "Nexa podés encenderme la luz",
        "Nexa me enciendes la luz",
        "Nexa no apagá la luz",
        "Nexa apagá la luz o prendé la luz",
        "Nexa apagá la luz, mejor no",
        "Nexa apagá la luz, cancelá",
        "Nexa apagá la luz, Nexa",
        "Nexa apagá apagá la luz",
        "Nexa apagá la luz por",
        "Nexa por favor por favor apagá la luz",
        "Nexa si podés apagá la luz",
        "¿Quién dijo Nexa apagá la luz?",
        "Nexa, apagá la luz y el escritorio",
        "Nexa, apaga,me la luz",
        "N,exa apagá la luz",
        "Nexa, ap agá la luz",
        "Nexa a,pagá la luz",
    ],
)
def test_no_synonyms_no_partial_or_contradictory_proposals(text):
    _check(text, OFF, None, "off", False)
    _check(OFF, text, "off", None, False)


@pytest.mark.parametrize(
    "insert",
    list("\"'\x60«»‹›‘’“”„‟")
    + [
        "\t",
        "\n",
        "\r",
        "\u2028",
        "\u00a0",
        "\u200b",
        "\ufeff",
        "\u200d",
        "\u202e",
        "\u0301",
        "\u0308",
        "\u0303",
        "\u0300",
        "\u0341",
        "😀",
        "あ",
        "я",
        "β",
        "¿?",
        "…",
        "...",
        "-",
        ":",
        ";",
        "/",
        "#",
        "€",
    ],
)
def test_failing_the_surface_cannot_gain_even_word_agreement(insert):
    text = f"Nexa, apagá {insert} la luz"
    # Tokenization alone would hide this interruption, leaving a perfect match.
    assert measure.words(text) == measure.words(OFF)
    _check(text, text, None, None, False)
    _check(OFF, text, "off", None, False)


@pytest.mark.parametrize(
    "text",
    [
        "Nexa.apagá la luz",
        "Nexa. Apagá la luz",
        "N.E.X.A. apagá la luz",
        "Nexa,apagá.la.luz",
        "Nexa,apagá la luz..",
        "Nexa,apagá la luz. . .",
        "Nexa,apagá la luz,",
        "Nexa,,apagá la luz",
        ",Nexa apagá la luz",
        "Nexa!apagá la luz",
        "Nexa¿apagá la luz?",
        "Nexa a¡pagá la luz!",
        "Nexa apagá ¿la luz?",
        "Nexa, poneme ¿la luz?",
        "Nexa apagá, ¡la luz!",
        "Nexa, ¿apagá la ¡luz!?",
        "Nexa, ¿apagá la luz",
        "Nexa, ¡apagá la luz?",
        "¿Nexa apagá la luz!",
        "¿Nexa, ¿apagá la luz?",
        "¡Nexa apagá la luz!!",
        "Nexa apagá la luz?!",
        "Nexa, apagá la luz 40%",
        "Nexa, apagá la luz 1",
        "Nexa, apagá la luz ２",
        "Nexа, apagá la luz",  # Cyrillic final a
        "Ｎexa, apagá la luz",
        "Nexa, apagà la luz",
        "Nexa, apagá la luź",
    ],
)
def test_digits_injected_separators_and_broken_punctuation_abstain(text):
    _check(text, text, None, None, False)


def test_nfc_must_not_launder_a_non_spanish_source_symbol():
    assert normalize("NFC", "Kilo") == "Kilo"
    _check("Kilo", "Kilo", None, None, False)
    _check("e\u0341", "é", None, None, False)


class Alias(str):
    pass


@pytest.mark.parametrize(
    "bad", [False, 0, {}, b"", Alias(ON), "x\0y", "\ud800", "a" * 4097, "ñ" * 2049]
)
@pytest.mark.parametrize("side", ["primary", "witness"])
def test_invalid_observation_is_not_a_missing_witness(side, bad):
    args = (bad, OFF) if side == "primary" else (OFF, bad)
    with pytest.raises(Invalid, match="^wk352w_text$"):
        compare(*args)


def test_only_witness_may_be_absent_and_raw_byte_limit_is_inclusive():
    with pytest.raises(Invalid, match="^wk352w_text$"):
        compare(None, OFF)
    padded = OFF + " " * (4096 - len(OFF.encode()))
    _check(padded, OFF, "off", "off", True)
    with pytest.raises(Invalid, match="^wk352w_text$"):
        compare(OFF, padded + " ")
