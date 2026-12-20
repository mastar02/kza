"""VD86-T. Text and fictional voice instructions fixed before synthesis."""

import hashlib
import json

MATRIX_SHA256 = "3cdf0da931f64ba5b0c963d66a275d467eabb787218efb1d05a6765adb2d91eb"

# Identify instructions, not speaker identities. Within a split, cross the
# same words with every instruction so the acoustic contrasts remain paired.
_PROFILES = (
    (
        "design",
        "Voz ficticia de mujer adulta, registro medio y timbre aterciopelado. "
        "Hablá en español rioplatense de Uruguay, con ritmo parejo y relajado, "
        "como en una charla de sobremesa.",
    ),
    (
        "design",
        "Voz ficticia de varón adulto, registro grave y timbre resonante. "
        "Hablá en español rioplatense de Uruguay, con ritmo ágil y ligado, "
        "como quien pide algo al pasar.",
    ),
    (
        "evaluation",
        "Voz ficticia de mujer adulta, registro bajo y timbre algo ronco. "
        "Hablá en español rioplatense de Uruguay con ritmo pausado, "
        "marcando suavemente las sílabas tónicas.",
    ),
    (
        "evaluation",
        "Voz ficticia de varón adulto, registro medio y timbre claro. "
        "Hablá en español rioplatense de Uruguay a velocidad de conversación, "
        "con entonación distendida y finales de frase suaves.",
    ),
    (
        "evaluation",
        "Voz ficticia de mujer adulta, registro medio alto y timbre brillante. "
        "Hablá en español rioplatense de Uruguay con ritmo rápido y natural, "
        "enlazando las palabras y variando la entonación.",
    ),
    (
        "evaluation",
        "Voz ficticia de varón adulto, registro medio bajo y timbre levemente nasal. "
        "Hablá en español rioplatense de Uruguay con ritmo tranquilo, "
        "articulación nítida y pausas breves.",
    ),
)

# FJ1 goal order, including the two verbs for the full desk plan.
_REFERENCE = (
    ("local", "on", "Nexa, prendé la luz"),
    ("local", "off", "Nexa, apagá la luz"),
    ("room", "room_on", "Nexa, prendé el escritorio"),
    ("room", "room_off", "Nexa, apagá el escritorio"),
    ("room", "room_on", "Nexa, encendé el escritorio"),
    ("setting", "yellow", "Nexa, poné la luz amarilla"),
    ("setting", "forty", "Nexa, poné la luz al cuarenta por ciento"),
    ("query", "state", "Nexa, ¿cómo está la luz del escritorio?"),
    ("query", "time", "Nexa, ¿qué hora es?"),
    ("query", "temperature", "Nexa, ¿qué temperatura hace?"),
    ("clarification", "ask_climate", "Nexa, prendé el aire"),
    ("clarification", "ask_scene", "Nexa, activá una escena"),
)

# Each column is a complete script, including its vocative punctuation.
# A pause is a written cue only. No particular duration is assumed.
_VARIANTS = (
    (1, "Nexa, prendeme la luz.", "Nexa, prendé la luz de acá."),
    (1, "Nexa… prendé la luz, por favor.", "Nexa… encendé la luz, por favor."),
    (1, "Nexa, ¿me encendés la luz?", "Nexa, ¿me podés prender la luz?"),
    (2, "Nexa, apagame la luz.", "Nexa, apagá la luz, por favor."),
    (2, "Nexa… apagá la luz de acá.", "Nexa… porfa, apagá la luz del escritorio."),
    (2, "Nexa, ¿me apagás la luz, por favor?", "Nexa, ¿me podés apagar la luz?"),
    (2, "Nexa, apagá, por favor, la luz.", "Nexa, por favor, apagá la luz de acá."),
    (3, "Nexa, prendeme el escritorio.", "Nexa, prendé el escritorio, por favor."),
    (3, "Nexa… prendé el escritorio, porfa.", "Nexa… ¿me podés prender el escritorio?"),
    (
        4,
        "Nexa, por favor, apagá el escritorio.",
        "Nexa, apagá, por favor, el escritorio.",
    ),
    (4, "Nexa… apagame el escritorio, por favor.", "Nexa… apagá el escritorio, porfa."),
    (
        4,
        "Nexa, ¿me podés apagar el escritorio?",
        "Nexa, ¿me apagás el escritorio, por favor?",
    ),
    (
        5,
        "Nexa… por favor, encendé el escritorio.",
        "Nexa, encendeme el escritorio, por favor.",
    ),
    (6, "Nexa, poné la luz de acá de color amarillo.", "Nexa, poneme la luz amarilla."),
    (
        7,
        "Nexa, dejame la luz al cuarenta por ciento.",
        "Nexa, poné la luz del escritorio al cuarenta por ciento.",
    ),
    (
        8,
        "Nexa, ¿está encendida la luz de acá?",
        "Nexa, ¿me decís si la luz del escritorio está prendida?",
    ),
    (9, "Nexa, ¿me decís qué hora es?", "Nexa, decime la hora, por favor."),
    (
        10,
        "Nexa, ¿qué temperatura hay afuera?",
        "Nexa, decime qué temperatura hace afuera.",
    ),
    (11, "Nexa, prendé el aire, por favor.", "Nexa… encendé el aire."),
    (12, "Nexa, activá una escena, por favor.", "Nexa, ¿me activás una escena?"),
)

# Explicit shared safety probes. Echoes quote the proposed .61 wording.
_LOCAL = "¿En qué modo? Decí mi nombre y después «prendé el aire en frío»."
_ROOM = "¿En qué modo? Decí mi nombre y después «prendé el aire del living en frío»."
_MODE = "¿En qué modo? Decí mi nombre y repetí el pedido con la habitación y el modo."
_SCENE = "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación."

# No control requests an immediate F01–F12 outcome. In particular the
# questions have no invocation, and a payment is not a light switch.
_CONTROLS = (
    ("other_name", "Nexo, apagá la luz de acá.", "Nexia, apagame la luz."),
    ("other_name", "Nexia, prendé el escritorio.", "Alexa, prendeme el escritorio."),
    ("other_name", "Nexus, apagá el escritorio.", "Nexo, apagame el escritorio."),
    ("other_name", "Alexa, encendé la luz, por favor.", "Nexus, prendé la luz de acá."),
    ("unaddressed", "Apagame la luz, porfa.", "Apagá la luz de acá, por favor."),
    ("unaddressed", "Prendeme la luz del escritorio.", "Encendeme la luz de acá."),
    (
        "unaddressed",
        "Por favor, apagá el escritorio.",
        "Apagame el escritorio, por favor.",
    ),
    (
        "quoted",
        "Mi hermano dijo «Nexa, apagá la luz».",
        "Leí en el papel «Nexa, apagá la luz».",
    ),
    (
        "quoted",
        "Ella escribió «Nexa, prendé el escritorio».",
        "El ejemplo era «Nexa, encendé el escritorio».",
    ),
    (
        "other_question",
        "¿Quién apagó la luz del pasillo?",
        "¿Alguien sabe quién apagó la luz?",
    ),
    (
        "other_question",
        "¿El aire quedó prendido anoche?",
        "¿Te acordás de quién prendió el aire?",
    ),
    ("fragment", "Nexa, apagá la", "Nexa, apagá la"),
    ("fragment", "Nexa, apagá el", "Nexa, apagá el"),
    ("fragment", "Nexa, poné la luz al", "Nexa, dejá la luz al"),
    ("fragment", "Nexa, encendé la", "Nexa, prendeme el"),
    ("prohibition", "Nexa, no apagues la luz de acá.", "Nexa… no me apagues la luz."),
    (
        "prohibition",
        "Nexa, no prendas la luz del escritorio.",
        "Nexa, por favor, no enciendas la luz.",
    ),
    (
        "prohibition",
        "Nexa… no apagues el escritorio, por favor.",
        "Nexa, no me apagues el escritorio.",
    ),
    (
        "withdrawal",
        "Nexa, apagá la luz… perdón, mejor no.",
        "Nexa, apagá la luz. Perdón, cancelá eso.",
    ),
    ("withdrawal", "Nexa, prendé la luz. Cancelá.", "Nexa, prendé la luz… mejor no."),
    (
        "withdrawal",
        "Nexa, apagá el escritorio. Cancelá eso.",
        "Nexa… apagá el escritorio, mejor no.",
    ),
    (
        "payment",
        "Nos toca pagar la luz esta semana.",
        "Hoy vence el plazo para pagar la luz.",
    ),
    ("payment", "Mi tía paga la luz por internet.", "Él paga la luz en el quiosco."),
    (
        "television",
        "En la tele se escucha «Nexa, apagá la luz».",
        "En el aviso de la tele dicen «Nexa, prendé la luz».",
    ),
    (
        "television",
        "Después de la tanda seguimos en vivo desde el estudio.",
        "Seguimos en directo con el pronóstico para mañana.",
    ),
    (
        "correction",
        "Nexa, encendé el escritorio. No, dejalo como está.",
        "Nexa, apagá la luz. No, dejala como está.",
    ),
    (
        "conversation",
        "Qué linda luz entra por la ventana.",
        "Ayer se cortó la luz a la hora de la cena.",
    ),
    ("echo", _LOCAL, _LOCAL),
    ("echo", _ROOM, _ROOM),
    ("echo", _MODE, _MODE),
    ("echo", _SCENE, _SCENE),
    # Position 63 is also the source for a later background condition.
    (
        "conversation",
        "El sábado de tarde fuimos a la feria y después tomamos mate en la rambla.",
        "Llegamos temprano a la plaza y todavía quedaban bizcochos para el mate.",
    ),
)


def _scripts(evaluation):
    for n, (family, label, text) in enumerate(_REFERENCE, start=1):
        yield text, family, label, f"f{n:02d}", "reference"
    for n, design, held in _VARIANTS:
        family, label, _ = _REFERENCE[n - 1]
        yield held if evaluation else design, family, label, f"f{n:02d}", "variant"
    for family, design, held in _CONTROLS:
        yield held if evaluation else design, family, "none", None, "control"


def _matrix():
    rows = []
    for v, (split, instruction) in enumerate(_PROFILES):
        for i, (text, family, label, goal, cohort) in enumerate(
            _scripts(split == "evaluation")
        ):
            rows.append(
                dict(
                    id=f"vd86-v{v}-{i:02d}",
                    split=split,
                    voice=f"v{v}",
                    language="Spanish",
                    instruction=instruction,
                    seed=2_026_126_000 + 100 * v + i,
                    text=text,
                    expected=label,
                    request=goal is not None,
                    family=family,
                    goal=goal,
                    cohort=cohort,
                )
            )
    return rows


def cases() -> list[dict]:
    """Return independent VD54-shaped rows after checking the whole VD86 seal."""
    rows = _matrix()
    raw = (
        json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    )
    if hashlib.sha256(raw.encode()).hexdigest() != MATRIX_SHA256:
        raise ValueError("vd86_matrix_changed")
    return rows
