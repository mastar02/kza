"""BA14. In-memory synthetic witnesses for the Rust publication screen.

Construct the vocabulary from the BA4/5/7 contracts, separately from their
regexes. Only the frozen Python selector labels the differential exchange.
No reference audio, subscriber result or household decision is involved.
"""

from itertools import product
from unicodedata import normalize

import bridge_courtesy

_SWITCH = {
    "off": "apaga apagá apagame apágame",
    "on": "prende prendé prendeme préndeme encende encendé enciende encendeme encéndeme",
}
_GROUPS = ("el escritorio", "el hall", "el living", "la cocina")
_ROOMS = ("", " del escritorio", " del hall", " del living", " de la cocina")
_LIGHTS = ("la luz", "las luces")
_ASK = (
    "decime",
    "dime",
    "me decis",
    "me decís",
    "me dices",
    "me podes decir",
    "me podés decir",
    "me podrias decir",
    "me podrías decir",
    "me puedes decir",
    "podes decirme",
    "podés decirme",
    "podrias decirme",
    "podrías decirme",
    "puedes decirme",
)


def _courteous(body, *, leading=True):
    for phrase, sep in product(("por favor", "porfa"), (" ", ", ")):
        yield body + sep + phrase
        if leading:
            yield phrase + sep + body


def _forms():
    """Unique unpunctuated bodies, earliest admitting domain and expected class."""
    for label, verbs in _SWITCH.items():
        for verb in verbs.split():
            for light, room in product(_LIGHTS, _ROOMS):
                core = f"{verb} {light}{room}"
                yield "ba4.switch", label, core
                for body in _courteous(core):
                    yield "ba7.switch", label, body
            for target in _GROUPS:
                core = f"{verb} {target}"
                yield "ba5.group", "room_" + label, core
                for body in _courteous(core, leading=not verb.endswith("me")):
                    yield "ba7.group", "room_" + label, body

    for how, light, room in product(
        ("como", "cómo"),
        ("esta la luz", "está la luz", "estan las luces", "están las luces"),
        _ROOMS,
    ):
        yield "ba4.query", "state", f"{how} {light}{room}"
    for query, suffix in product(
        ("que temperatura", "qué temperatura", "cuantos grados", "cuántos grados"),
        ("", " afuera"),
    ):
        yield "ba4.query", "temperature", f"{query} hace{suffix}"

    old_clock = (
        "que hora es",
        "qué hora es",
        "que hora tenemos",
        "qué hora tenemos",
        "que horas son",
        "qué horas son",
        "decime la hora",
        "dime la hora",
    )
    for body in old_clock:
        yield "ba4.query", "time", body
    questions = [
        f"{what} {time}"
        for what, time in product(
            ("que", "qué"),
            ("hora es", "hora tenes", "hora tenés", "hora tenemos", "horas son"),
        )
    ]
    for header in ("", *_ASK):
        objects = [*questions, "la hora"] if header else questions
        for topic, now in product(objects, ("", " ahora")):
            core = (header + " " if header else "") + topic + now
            if core not in old_clock:
                yield "ba7.clock", "time", core
            for body in _courteous(core, leading=False):
                yield "ba7.clock", "time", body

    for verb in ("pone", "poné"):
        for prep in ("", "en "):
            yield "ba5.setting", "yellow", f"{verb} la luz {prep}amarilla"
        for amount in ("40 por ciento", "cuarenta por ciento", "40 %"):
            yield "ba5.setting", "forty", f"{verb} la luz al {amount}"
    for verb, target in product(
        ("pone", "poné", "poneme", "pon"), ("amarilla la luz", "amarillas las luces")
    ):
        yield "ba7.color", "yellow", f"{verb} {target}"

    for prefix, verb, light in product(
        ("quiero", "te pido", "necesito"),
        (
            "prendas",
            "prendás",
            "enciendas",
            "encendas",
            "encendás",
            "apagues",
            "apagués",
        ),
        _LIGHTS,
    ):
        core = f"{prefix} que {verb} {light}"
        for body in (core, *_courteous(core)):
            yield "ba7.wish", "off" if verb.startswith("ap") else "on", body
    for modal, verb, light in product(
        ("podes", "podés", "puedes", "podrías"),
        ("apagar", "prender", "encender"),
        _LIGHTS,
    ):
        yield (
            "ba7.modal",
            "off" if verb == "apagar" else "on",
            f"{modal} {verb} {light}",
        )


def _surfaces(domain, body):
    """Pair each body with valid wrappers and single-rule counterexamples."""
    question = domain in ("ba4.query", "ba7.clock", "ba7.modal")
    opening, closing, wrong = ("¿", "?", "!") if question else ("¡", "!", "?")
    for prefix in ("Nexa ", "Nexa, "):
        for ending in ("", ".", closing):
            yield prefix + body + ending, True
        # With courtesy only the group forbids even matched exclamation marks.
        yield prefix + opening + body + closing, domain != "ba7.group"
    yield "  nExA,    " + body.upper().replace(" ", "   ") + "  ", True
    yield "Nexa, no " + body, False
    yield f"Nexa, {body}, mejor no", False
    yield f"Nexa, {opening}{body}", False
    yield f"Nexa, {body}{wrong}", False
    yield f"Nexa,\t{body}", False


# A short cross-section for combinations which are not single-mark changes.
_ANCHORS = (
    "apagá la luz del hall",
    "encendeme las luces de la cocina",
    "qué hora es",
    "cómo están las luces del living",
    "cuántos grados hace afuera",
    "apagá el escritorio",
    "préndeme la cocina",
    "poné la luz en amarilla",
    "poné la luz al 40 %",
    "porfa, apagá la luz",
    "encendé las luces, por favor",
    "por favor, prendé el hall",
    "apágame el living, porfa",
    "quiero que apagués la luz",
    "por favor, te pido que enciendas las luces",
    "podés apagar la luz",
    "podrías encender las luces",
    "me podrías decir qué hora tenés ahora, por favor",
    "poneme amarillas las luces",
)


def _attacks():
    """Negative controls spanning whole-utterance and cross-domain boundaries."""
    yield from ("", "  ", "Nexa", "Nexa,", "Nexa. Nexa.")
    for part in ("¡", "¿", "!", "?", "¡!", "¿?", "¡é", "¿á", "⚠"):
        yield part
        yield "Nexa, " + part
    for body in _ANCHORS:
        direct = "Nexa, " + body
        yield body
        for prefix in ("Nexa,", "Nexa. ", "Nexa , ", "Nexa: ", "Nexa! ", "Nexa Nexa "):
            yield prefix + body
        for name in (
            "Néxa",
            "Nexá",
            "Nexia",
            "Neza",
            "Nexa,",
            "Next up",
            "Nex\u0430",  # Cyrillic a
            "\u039dexa",  # Greek nu
            "Ne\u0445a",  # Cyrillic ha
            "\uff2eexa",  # fullwidth N
            "Ne\u200dxa",
        ):
            yield name + ", " + body
        for space in (
            "\t",
            "\n",
            "\r",
            "\x00",
            "\u00a0",
            "\u2007",
            "\u200b",
            "\u202f",
            "\u3000",
            "\ufeff",
        ):
            yield space + direct
            yield direct + space
            yield direct.replace(" ", space, 1)
            yield "Nexa, " + body.replace(" ", space, 1)
        decomposed = normalize("NFD", direct)
        if decomposed != direct:
            yield decomposed
        for left, right in (
            ("«", "»"),
            ('"', '"'),
            ("‘", "’"),
            ("¡", "?"),
            ("¿", "!"),
            ("¿", "."),
            ("¡", "."),
            ("¿ ", "?"),
            ("¡", " !"),
        ):
            yield "Nexa, " + left + body + right
        for ending in ("!!", "??", "...", ".!", ".?", ",", "？", "！", " .", "…"):
            yield direct + ending
        for template in (
            "Dijo {}.",
            "«{}»",
            "Si oís {}, esperá",
            "{} si podés",
            "{}, no",
            "{}, perdón",
            "{}, en realidad no",
            "{} mañana",
            "{} Nexa",
        ):
            yield template.format(direct)
        for prefix in (
            "nunca",
            "si",
            "no quiero que",
            "dijo",
            "mejor no",
            "quiero que no",
        ):
            yield f"Nexa, {prefix} {body}"
        yield f"Nexa, porfa {body}, por favor"
    for left, right, join in product(
        _ANCHORS, _ANCHORS, (" y ", " o ", ". Nexa, ", ", no, ")
    ):
        yield f"Nexa, {left}{join}{right}"

    # A leading courtesy with a clitic is allowed for a lamp but not a group.
    for verbs in _SWITCH.values():
        for verb, room in product(verbs.split(), _GROUPS):
            if verb.endswith("me"):
                for phrase, sep in product(("porfa", "por favor"), (" ", ", ")):
                    yield f"Nexa, {phrase}{sep}{verb} {room}"
    for amount in (
        "40%",
        "40 0 %",
        "040 %",
        "40,0 %",
        "40.0 %",
        "40 ％",
        "40 por cien",
        "４０ %",
        "٤٠ %",
        "cuarenta %",
        "40 porciento",
        "40\u00a0%",
        "41 %",
    ):
        yield "Nexa, poné la luz al " + amount
    for invalid in (
        "podrias apagar la luz",
        "podés prender el living",
        "podés apagar la luz del hall",
        "puedes encender la luz porfa",
        "podés no prender la luz",
        "quiero que no apagues la luz",
        "te pido que apagues la luz del escritorio",
        "necesito que prendas la luz o la tele",
        "por favor decime la hora",
        "qué hora es porfa ahora",
        "porfa qué temperatura hace",
        "cómo está la luz, por favor",
        "por favor, poné la luz amarilla",
        "poné amarilla las luces",
        "poneme la luz amarilla",
        "poné amarillas las luces del living",
        "poné la luz al 40 %, porfa",
        "apagá el cocina",
        "prendé la hall",
        "encendé la luz del hall del living",
        "apagá el aire",
        "prendé la llave",
        "activá la escena",
        "apagá",
        "apagad la luz",
        "apagada la luz",
        "apagué la luz",
        "pagar la luz",
        "aba a la luz",
    ):
        yield "Nexa, " + invalid


def rows() -> list[list[str | None]]:
    """Return one row per exact input in fixed Unicode code-point order."""
    texts = {
        text for domain, _, body in _forms() for text, _ in _surfaces(domain, body)
    }
    texts.update(_attacks())
    # Also exercise the inclusive UTF-8 transport boundary. Only ASCII spaces
    # can be folded by the selector. Both inputs occupy exactly 1,024 bytes.
    gap = 1024 - len("Nexa,apagá la luz".encode())
    for separator in (" ", "\t"):
        texts.add("Nexa," + separator + " " * (gap - 1) + "apagá la luz")
    return [[text, bridge_courtesy.literal(text)] for text in sorted(texts)]
