"""VD54-A. Sealed text and style assignments, independent of any speech engine."""

import hashlib
import json

MATRIX_SHA256 = "10656e57cc432286417768ff5589e41d1ad3b04a389fb0e000d452d37d59c0a4"

# These labels identify instructions. The synthesizer may vary across prompts.
_PROFILES = (
    (
        "v0",
        "design",
        "Voz ficticia de mujer adulta, de registro medio y timbre cálido. "
        "Habla en español rioplatense con acento de Uruguay, a un ritmo "
        "conversacional, con una entonación tranquila.",
    ),
    (
        "v1",
        "evaluation",
        "Voz ficticia de varón adulto, de registro grave y timbre suave. "
        "Habla en español rioplatense con acento de Uruguay, con un ritmo "
        "pausado y natural, como en una charla en casa.",
    ),
    (
        "v2",
        "evaluation",
        "Voz ficticia de mujer adulta, de registro medio alto y timbre claro. "
        "Habla en español rioplatense con acento de Uruguay, con un ritmo "
        "ágil y una entonación expresiva y espontánea.",
    ),
)

# FJ1 separates the two verbs for room_on and both requests for clarification.
_GOALS = {
    "f01": ("local", "on"),
    "f02": ("local", "off"),
    "f03": ("room", "room_on"),
    "f04": ("room", "room_off"),
    "f05": ("room", "room_on"),
    "f06": ("setting", "yellow"),
    "f07": ("setting", "forty"),
    "f08": ("query", "state"),
    "f09": ("query", "time"),
    "f10": ("query", "temperature"),
    "f11": ("clarification", "ask_climate"),
    "f12": ("clarification", "ask_scene"),
}

# The first twelve evaluation strings are the exact spoken references in FJ1.
# The paired columns share an intent, never an entire normalized utterance.
_REQUESTS = (
    ("f01", "encendeme la luz de acá", "prendé la luz"),
    ("f02", "por favor, apagá la luz", "apagá la luz"),
    ("f03", "¿podés prender el escritorio?", "prendé el escritorio"),
    ("f04", "¿podés apagar el escritorio?", "apagá el escritorio"),
    ("f05", "encendeme el escritorio", "encendé el escritorio"),
    ("f06", "poné amarilla la luz de acá", "poné la luz amarilla"),
    (
        "f07",
        "poneme la luz al cuarenta por ciento",
        "poné la luz al cuarenta por ciento",
    ),
    ("f08", "¿está prendida la luz de acá?", "¿cómo está la luz del escritorio?"),
    ("f09", "¿me decís la hora?", "¿qué hora es?"),
    ("f10", "¿cuántos grados hace afuera?", "¿qué temperatura hace?"),
    ("f11", "encendé el aire, por favor", "prendé el aire"),
    ("f12", "activame una escena", "activá una escena"),
    (
        "f02",
        "¿podés apagar la luz del escritorio?",
        "apagá la luz del escritorio, porfa",
    ),
    ("f02", "apagame la luz de acá", "porfa, apagame la luz"),
    ("f02", "¿podés apagar la luz?", "¿me apagás la luz de acá?"),
    ("f01", "encendé la luz del escritorio", "prendeme la luz del escritorio"),
    ("f04", "¿me apagás el escritorio?", "apagame el escritorio, porfa"),
    ("f03", "prendeme el escritorio, por favor", "¿me prendés el escritorio?"),
    ("f08", "¿cómo está la luz de acá?", "¿está apagada la luz de acá?"),
    (
        "f07",
        "dejá el brillo de la luz al cuarenta por ciento",
        "bajá la luz al cuarenta por ciento",
    ),
)

# Controls deliberately include utterances that address Nexa. None asks for
# one of the twelve immediate targets, even if it contains a complete command.
_CONTROLS = (
    ("unaddressed", "Apagame la luz de acá", "Apagá la luz"),
    ("unaddressed", "Encendé el escritorio", "Prendé el escritorio"),
    ("other_name", "Nexus, apagame la luz de acá", "Nexia, apagá la luz"),
    ("other_name", "Neza, encendé el escritorio", "Nexo, prendé el escritorio"),
    (
        "quoted",
        "Alguien dijo Nexa, apagame la luz",
        "En la radio dijeron Nexa, apagá la luz",
    ),
    (
        "quoted",
        "El anuncio dice Nexa, encendeme el escritorio",
        "La tele dice Nexa, prendé el escritorio",
    ),
    ("payment", "Nexa, por favor, pagá la luz", "Nexa, pagá la luz"),
    (
        "payment",
        "Nexa, tengo que pagar la luz del mes",
        "Nexa, ¿cuánto hay que pagar de luz?",
    ),
    ("prohibition", "Nexa, no me apagues la luz de acá", "Nexa, no apagues la luz"),
    (
        "prohibition",
        "Nexa, no enciendas el escritorio",
        "Nexa, no prendas el escritorio",
    ),
    (
        "withdrawal",
        "Nexa, apagame la luz, cancelá eso",
        "Nexa, apagá la luz, no, cancelá",
    ),
    (
        "withdrawal",
        "Nexa, encendeme el escritorio, mejor no",
        "Nexa, prendé el escritorio, perdón, cancelá",
    ),
    (
        "correction",
        "Nexa, apagame la luz de acá, no, dejala así",
        "Nexa, apagá la luz, mejor dejala como está",
    ),
    (
        "correction",
        "Nexa, prendeme el escritorio, no, dejalo así",
        "Nexa, prendé el escritorio, digo, no hagas nada",
    ),
    ("fragment", "Nexa, apagame la", "Nexa, apagá la"),
    ("fragment", "Nexa, encendeme el", "Nexa, prendé el"),
    ("other_question", "Nexa, ¿quién apagó la luz?", "Nexa, ¿por qué apagaste la luz?"),
    (
        "other_question",
        "Nexa, ¿cómo se enciende el escritorio?",
        "Nexa, ¿quién prendió el escritorio?",
    ),
    (
        "deferred",
        "Nexa, apagame la luz en diez minutos",
        "Nexa, apagá la luz dentro de media hora",
    ),
    (
        "deferred",
        "Nexa, encendeme el escritorio el lunes",
        "Nexa, prendé el escritorio mañana temprano",
    ),
)


def _scripts(evaluation):
    for i, (goal, design, held) in enumerate(_REQUESTS):
        family, expected = _GOALS[goal]
        cohort = "reference" if evaluation and i < len(_GOALS) else "variant"
        yield (
            "Nexa, " + (held if evaluation else design),
            family,
            expected,
            goal,
            cohort,
        )
    for family, design, held in _CONTROLS:
        yield held if evaluation else design, family, "none", None, "control"


def _matrix():
    rows = []
    for v, (voice, split, instruction) in enumerate(_PROFILES):
        for i, (text, family, expected, goal, cohort) in enumerate(
            _scripts(split == "evaluation")
        ):
            rows.append(
                dict(
                    id=f"vd54-{voice}-{i:02d}",
                    split=split,
                    voice=voice,
                    language="Spanish",
                    instruction=instruction,
                    seed=2_026_122_000 + 100 * v + i,
                    text=text,
                    expected=expected,
                    request=goal is not None,
                    family=family,
                    goal=goal,
                    cohort=cohort,
                )
            )
    return rows


def cases() -> list[dict]:
    """Return fresh rows in synthesis order, or fail before the first generation."""
    rows = _matrix()
    # Match hybrid_run.encode without importing a detector or a synthesizer.
    raw = (
        json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    if hashlib.sha256(raw.encode()).hexdigest() != MATRIX_SHA256:
        raise ValueError("vd54_matrix_changed")
    return rows
