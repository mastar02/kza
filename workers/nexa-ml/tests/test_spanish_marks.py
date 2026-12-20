"""Only synthetic final readings. These markers never stand in for admission."""

import unicodedata

import pytest

from nexa_ml._spanish_marks import Marks, marks


@pytest.mark.parametrize(
    ("surface", "target", "action"),
    [
        ("Nexa, prendé la luz.", 1, 1),
        ("Nexa, por favor, apagá la luz", 1, 2),
        ("Nexa porfa apagame la luz de acá", 1, 2),
        ("Nexa, encendeme la luz de aca", 1, 1),
        ("Nexa, ¿me apagás la luz del escritorio?", 2, 2),
        ("Nexa encendé la luz del escritorio, por favor.", 2, 1),
        ("Nexa, ¿podés apagar la luz del escritorio?", 2, 2),
        ("Nexa ¿me prendés el escritorio?", 3, 1),
        ("Nexa, apagame el escritorio, porfa", 3, 2),
        ("Nexa, prendeme el escritorio", 3, 1),
        ("Nexa, ¿podés prender el escritorio?", 3, 1),
        ("¿Nexa, puedes encender el escritorio?", 3, 1),
        ("¡Nexa, apágame la luz!", 1, 2),
        ("Nexa enciéndeme la luz", 1, 1),
        ("Nexa me encendés la luz", 1, 1),
        ("Nexa encender la luz", 1, 3),
        ("Nexa prender la luz del escritorio", 2, 3),
        ("Nexa apagar el escritorio.", 3, 4),
    ],
)
def test_complete_formulas(surface, target, action):
    for text in (surface, unicodedata.normalize("NFD", surface.upper()), " " + surface.replace(" ", "  ")):
        result = marks(text)
        assert result == Marks(2, 0, target, action)
        assert all(type(field) is int for field in result)


@pytest.mark.parametrize(
    ("surface", "expected"),
    [
        ("", (0, 0, 0, 0)),
        ("   ", (0, 0, 0, 0)),
        ("Nexa", (2, 0, 0, 0)),
        ("¿Qué hora es?", (1, 0, 0, 0)),
        ("Apagar la luz", (1, 0, 1, 0)),
        ("Nexo apagá la luz de acá", (1, 0, 1, 0)),
        ("Uh, Nexa, apagá el escritorio", (1, 0, 3, 0)),
        ("Nexa, ¿cómo está la luz del escritorio?", (2, 0, 2, 0)),
        ("Nexa, apagá la luz del living", (2, 0, 0, 0)),
        ("Nexa, apagá la luz del", (2, 0, 0, 0)),
        ("Nexa, apagá la luz o el escritorio", (2, 4, 0, 0)),
        ("Nexa, prendé o apagá la luz", (2, 4, 1, 0)),
        ("Nexa, Nexa, apagá la luz", (2, 4, 1, 0)),
        ("No, Nexa, apagá la luz", (1, 1, 1, 0)),
        ("Nexa, no apagues la luz del escritorio", (2, 1, 2, 0)),
        ("Nexa, cancelá apagar el escritorio", (2, 2, 3, 0)),
    ],
)
def test_independent_fields_and_abstention(surface, expected):
    assert marks(surface) == expected


@pytest.mark.parametrize(
    ("fragment", "caution"),
    [
        ("no me apagues la luz", 1),
        ("nunca prendas la luz", 1),
        ("ni se te ocurra prender la luz", 1),
        ("apagame la luz, cancelá eso", 2),
        ("prendé el escritorio. Perdón, cancelá", 2),
        ("apagá la luz, mejor dejala como está", 2),
        ("apagá la luz, no, cancelá", 3),
        ("prendé el escritorio, no, dejalo así", 3),
        ("apagá la luz. Mejor no", 3),
        ("prendé el escritorio, digo, no hagas nada", 3),
        ("pagá la luz", 4),
        ("a pagar la luz", 4),
        ("por favor, pagame la luz", 4),
        ("¿cuánto hay que pagar de luz?", 4),
        ("la radio dijo Nexa, apagá la luz", 4),
    ],
)
def test_caution_survives_quoting(fragment, caution):
    for text in (f"Nexa, {fragment}", f"«Nexa, {fragment}»", f'Nexa, "{fragment}'):
        result = marks(text)
        assert result.caution == caution
        assert result.action == 0


@pytest.mark.parametrize(
    "text",
    [
        "Nexα apagá la luz",  # Greek alpha
        "Néxa, apagá la luz",
        "Nexa2, apagá la luz",
        "Nexa_ apagá la luz",
        "Nexa, apagó la luz",
        "Nexa, apagué la luz",
        "Nexa, apagad la luz",
        "Nexa, apaga le la luz",
        "Nexa, prendió la luz",
        "Nexa, encendieron la luz",
        "Nexa, ¿apagá la luz?",
        "Nexa, ¿apagar la luz?",
        "Nexa, ¿está prendida la luz de acá?",
        "Nexa, ¿quién apagó la luz?",
        "Nexa, ¿me apagás la luz",
        "¿Nexa, ¿me apagás la luz?",
        "¡Nexa, ¡apagá la luz!",
        "¡Nexa, ¿me apagás la luz?",
        "¿Nexa, me apagás la luz!",
        "¡Nexa, apagá la luz.",
        "Nexa, ¿me apagás la luz??",
        "Nexa, porfa apagá la luz, por favor",
        "Nexa, me pagás la luz",
        "Nexa, a paga la luz",
        "Nexa, apagá la luz mañana",
        "Nexa, apagá. La luz",
        "Nexa, apagá la luz…",
        "Nexa, apagá la luz...",
        "Nexa, apagá la luz,",
        "Nexa, prendé la",
        "Nexa, prendé el",
        "Nexa, prendé el escritorio y",
    ],
)
def test_near_misses_do_not_become_formulas(text):
    assert marks(text).action == 0


def test_no_partial_acceptance_at_any_boundary():
    words = "Nexa apagá la luz".split()
    for i in range(len(words) + 1):
        for token in ("cancelá", "no", "Nexo", "pagá", "prendé", "x", "…", "🟢"):
            assert marks(" ".join(words[:i] + [token] + words[i:])).action == 0
    for quote in "\"'\x60«»‹›‘’“”„‟「」":
        assert marks(f"Nexa {quote}apagá la luz") == Marks(2, 4, 1, 0)


def test_strict_inputs_and_private_errors(capsys, caplog):
    class Untrusted(str):
        def __str__(self):
            raise AssertionError

    secret = "canario-reservado"
    assert marks("x" * 2048) == (1, 0, 0, 0)
    bad = [None, True, 1, b"nexa", [secret], Untrusted(secret), "x" * 2049]
    for token in (
        "\t",
        "\n",
        "\x00",
        "\x7f",
        "\u2067",
        "\u202e",
        "\u200d",
        "\ud800",
        "\ufe0f",
        "<UnK>",
        "<blk>",
    ):
        bad.append(secret + token)
    for text in bad:
        with pytest.raises(ValueError) as error:
            marks(text)
        assert error.value.args == ()
    result = marks(f"Nexa, {secret}")
    assert result == (2, 0, 0, 0)
    assert not hasattr(result, "__dict__")
    assert secret not in repr(result)
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_unpunctuated_narration_has_no_observable_difference_from_an_order():
    # The same final string might also be all that survived a clipped quotation.
    assert marks("Nexa apaga la luz") == marks("Nexa, apaga la luz.") == Marks(2, 0, 1, 2)
    assert marks("Dicen que Nexa apaga la luz").action == 0
