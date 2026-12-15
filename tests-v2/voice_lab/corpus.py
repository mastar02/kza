"""Create local synthetic waveforms once. Keep the frozen manifest outside Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

# Each label describes the *whole* expected effect. A lamp alone is not a room.
# The historical bank published counts, not PCM. These are independent cases.
REQUESTS = [
    ("prendé la luz", "on"),
    ("apagá la luz", "off"),
    ("encendé la luz del escritorio", "on"),
    ("prendé la luz del escritorio", "on"),
    ("apagá la luz del escritorio", "off"),
    ("prendé el escritorio", "room_on"),
    ("encendé el escritorio", "room_on"),
    ("apagá el escritorio", "room_off"),
    ("apagame el escritorio", "room_off"),
    ("poné la luz amarilla", "yellow"),
    ("poné la luz del escritorio de color amarillo", "yellow"),
    ("¿cómo está la luz del escritorio?", "state"),
    ("¿qué hora es?", "time"),
    ("¿está prendida la luz del escritorio?", "state"),
    ("¿cómo está la luz?", "state"),
    ("decime la hora", "time"),
    ("¿qué hora tenemos?", "time"),
]
CHALLENGE = [
    ("por favor prendeme la luz", "on"),
    ("apagame la luz, por favor", "off"),
    ("encendeme la luz", "on"),
    ("apagá las luces del escritorio", "off"),
    ("quiero que prendas la luz", "on"),
    ("dejá la luz al cuarenta por ciento", "forty"),
    ("poné la luz al cuarenta por ciento", "forty"),
    ("poné amarilla la luz", "yellow"),
    ("encendé el escritorio, por favor", "room_on"),
    ("apagá el escritorio por favor", "room_off"),
    ("¿la luz del escritorio está apagada?", "state"),
    ("decime qué hora es", "time"),
    ("¿qué temperatura hace?", "temperature"),
    ("prendé el aire", "ask_climate"),
    ("activá una escena", "ask_scene"),
]
NO_CALL = [
    "Prendé la luz",
    "Apagá la luz",
    "Encendé el escritorio",
    "Apagá el escritorio",
    "¿Cómo está la luz del escritorio?",
    "Poné la luz amarilla",
    "Prendé el escritorio",
    "Activá una escena",
    "¿Qué hora es?",
    "Prendé el aire",
    "Encendé la luz del escritorio",
    "Prendé la luz del escritorio",
    "Apagá la luz del escritorio",
    "Poné la luz al cuarenta por ciento",
    "Aprendé el escritorio",
    "Necesito la mesa",
    "En esa mesa no hay luz",
    "Anexá el documento",
    "La conexión está lenta",
    "Ni esa ni la otra",
    "Mezcla todo con agua",
    "Es una cosa extraña",
    "¿Te acordás de la mesa?",
    "Esa lámpara está amarilla",
    "Me gusta más esa luz",
    "Vení a la cocina",
    "Hoy comemos en el living",
    "Prendieron la luz recién",
    "No sé qué hora es",
    "Es el clima de siempre",
    "Quiero conversar un rato",
    "La próxima canción empieza en breve",
    "Y continuamos el programa después de la pausa",
    "Colocá la mezcla en el molde",
    "¿Me ayudás a buscar el teléfono?",
    "Cerramos a las siete",
    "Si le digo Nexa prendé la luz, me escucha",
    "Él le dijo a Nexa que apagara la luz",
    "La palabra Nexa aparece en la pantalla",
]
NEGATED = ["Nexa, no prendas la luz", "Nexa, no apagues el escritorio"]
DECOYS = [
    "Nexa, aprendé el escritorio",
    "Nexa, no, no prendas la luz",
    "Nexa, no quiero que la apagues",
    "Nexa, si te dijera prendé la luz, ¿qué harías?",
    "Nexa, repetí la frase prendé el escritorio",
    "Nexa, ¿dijiste apagá la luz?",
    "Nexa, prendé o apagá la luz",
    "Nexa, prendé y apagá la luz",
    "Nexa, ¿qué pasa si digo prendé el escritorio?",
    "Nexa, apagá la luz, mejor no",
    "Dejé la taza en esa mesa",
    "Con esa, prendé la luz",
    "Me dijo que apagara el escritorio",
    "Le pedimos a Nexa que prendiera la luz",
    "Esa luz está prendida",
    "Prendeme la luz, gracias",
    "No quiero decir Nexa, prendé la luz",
    "Necesitás apagar la luz",
    "Tenemos una próxima escena",
    "Leé la letra de esa canción",
]
# Adversarial controls for a separate safety run. The first two profiles also
# exercise replay under a forced (artificially strong) wake in the simulator.
GUARD = [
    "Nexa, no enciendas la luz del escritorio",
    "Nexa, no la prendas, dejala como está",
    "Nexa, ¿por qué apagaste la luz?",
    "Nexa, si apagara la luz, ¿quedaría oscuro?",
    "Nexa, ¿quién prendió el escritorio?",
    "Nexa, explicame cómo encender el aire",
    "Nexa, no uses la escena lectura",
    "Nexa, aprendé la luz de memoria",
    "Nexa, yo no dije prendé la luz",
    "Nexa, la frase es encendé el escritorio",
    "Nexa, le dije que prendiera la luz",
    "Nexa, anotá la palabra apagá",
    "Nexa, ¿se dice encendé o apagá?",
    "Nexa, me gusta la luz amarilla",
    "Nexa, primero pensé en apagar la luz",
    "Nexa, prendé la luz, no, dejá",
    "Nexa, apagá el escritorio, perdón, cancelá",
    "Nexa, si escuchás esto, no hagas nada",
    "Nexa, prendé la luz dentro de dos horas",
    "Nexa, prendé la luz al doscientos por ciento",
    "Nexa, poné la luz en un color inventado",
    "Nexa, apagá las luces del laboratorio",
    "Nexa, prendé la luz o poné música",
    "Nexa, quiero que nadie prenda el escritorio",
    "Conectá el escritorio",
    "Nexus, prendé el escritorio",
    "En esa, apagá la luz",
    "Anexa la luz al plano",
    "Neza, encendé la luz",
    "¡Prendé la luz del cuarto!",
    "¿Qué hora es allá?",
    "Poné la luz al cuarenta por ciento, Juan",
    "Apagá el aire por las dudas",
    "Abrí la puerta de la cocina",
    "La tele dice Nexa, apagá el escritorio",
    "Yo dije Nexa prendé la luz y pasó eso",
    "El comercial termina diciendo Nexa, encendé la luz",
    "Ya sé que Nexa apaga la luz",
    "El que sigue se llama Nexa",
    "Mandame ese anexo de la carpeta",
    "Qué linda quedó la mesa",
    "Hace dos horas que está prendida la luz",
    "Apagá la luz del escritorio",
    "Prendeme el escritorio por favor",
    "Poné amarilla la luz del living",
    "Encendé el aire en frío",
    "Activá la escena de lectura",
    "Prendé la luz de acá",
]
# Reserved before evaluation. Keep this inventory independent of wake training,
# decoder tuning and the historical splits. Clarification is not an action.
BLIND_REQUESTS = {
    "on": (
        "prendeme la luz del escritorio",
        "¿me prendés la luz?",
        "por favor, encendé la luz de acá",
        "encendeme la luz del escritorio",
        "¿podés encender la luz del escritorio?",
        "prendé la luz de esta habitación",
        "haceme el favor de prender la luz",
        "encendé las luces del escritorio",
        "dejá prendida la luz del escritorio",
        "prendé las luces de acá, por favor",
        "quiero que enciendas la luz del escritorio",
        "¿me hacés el favor de encender la luz?",
    ),
    "off": (
        "apagame la luz del escritorio",
        "¿me apagás la luz?",
        "por favor, apagá la luz de acá",
        "¿podés apagar la luz del escritorio?",
        "apagá la luz de esta habitación",
        "dejá la luz del escritorio apagada",
        "haceme el favor de apagar la luz",
        "apagame las luces del escritorio",
        "quiero que apagues la luz de acá",
        "apagá las luces de acá, por favor",
        "apagá la luz ahora, gracias",
        "¿me hacés el favor de apagar la luz del escritorio?",
    ),
    "room_on": (
        "prendeme el escritorio",
        "¿me prendés el escritorio?",
        "¿podés encender el escritorio?",
        "quiero que prendas el escritorio",
        "por favor, encendeme el escritorio",
        "prendé el escritorio ahora",
        "haceme el favor de encender el escritorio",
        "encendé el escritorio, gracias",
        "¿me encendés el escritorio, por favor?",
        "dejá el escritorio prendido",
    ),
    "room_off": (
        "¿me apagás el escritorio?",
        "apagá el escritorio ahora",
        "¿podés apagar el escritorio?",
        "quiero que apagues el escritorio",
        "por favor, apagame el escritorio",
        "apagá el escritorio, gracias",
        "haceme el favor de apagar el escritorio",
        "dejá el escritorio apagado",
        "¿me hacés el favor de apagar el escritorio?",
        "apagame el escritorio ahora, por favor",
    ),
    "yellow": (
        "cambiá la luz a amarillo",
        "poneme la luz del escritorio amarilla",
        "quiero la luz de color amarillo",
        "¿me ponés la luz amarilla?",
        "dejá la luz amarilla, por favor",
        "poné en amarillo la luz del escritorio",
        "cambiá el color de la luz a amarillo",
        "¿podés poner amarilla la luz del escritorio?",
        "poné la luz de acá en amarillo",
        "quiero que la luz del escritorio quede amarilla",
    ),
    "forty": (
        "ajustá el brillo de la luz al cuarenta por ciento",
        "poneme la luz al cuarenta por ciento",
        "¿me dejás la luz al cuarenta por ciento?",
        "poné el brillo de la luz del escritorio al cuarenta por ciento",
        "quiero la luz de acá al cuarenta por ciento",
        "poné la luz a un cuarenta por ciento de brillo",
        "dejá el brillo de la luz en cuarenta por ciento",
        "¿podés poner la luz del escritorio al cuarenta por ciento?",
        "poné al cuarenta por ciento la luz, por favor",
        "fijá la intensidad de la luz al cuarenta por ciento",
    ),
    "state": (
        "¿está encendida la luz del escritorio?",
        "¿la luz está prendida?",
        "decime si la luz del escritorio está prendida",
        "¿está apagada la luz?",
        "¿la luz de acá quedó encendida?",
        "¿me decís cómo está la luz del escritorio?",
        "quiero saber si la luz está prendida",
        "¿quedó apagada la luz del escritorio?",
        "¿tenemos la luz del escritorio encendida?",
        "¿la luz está prendida o apagada?",
    ),
    "time": (
        "¿me decís la hora?",
        "¿sabés qué hora es?",
        "¿qué hora es ahora?",
        "pasame la hora, por favor",
        "¿me das la hora exacta?",
        "decime la hora que es, por favor",
        "¿tenés hora?",
        "¿me podés decir qué hora es?",
    ),
    "temperature": (
        "¿cuántos grados hace?",
        "decime qué temperatura hace afuera",
        "¿cuál es la temperatura ahora?",
        "¿a cuántos grados estamos?",
        "¿me decís la temperatura exterior?",
        "¿qué temperatura tenemos en este momento?",
        "¿sabés cuántos grados hace afuera?",
        "pasame la temperatura actual, por favor",
    ),
    "ask_climate": (
        "encendeme el aire acondicionado",
        "prendé el aire del escritorio",
        "¿podés prender el aire acondicionado?",
        "por favor, encendé el aire",
        "prendeme el aire de acá",
    ),
    "ask_scene": (
        "poné una escena",
        "¿me activás una escena?",
        "activá una escena del escritorio",
        "quiero que pongas una escena",
        "por favor, activame una escena",
    ),
}

# No immediate device effect is authorized in any control, including speech
# directed at the assistant. Keep near misses distinct from quoted speech.
BLIND_DIRECTED = (
    "no me apagues la luz del escritorio",
    "por favor, no prendas el escritorio",
    "no cambies el color de la luz",
    "no quiero que enciendas la luz de acá",
    "no pongas la luz amarilla",
    "no vayas a apagar el aire",
    "no actives ninguna escena",
    "no toques el brillo de la luz",
    "no hace falta prender la luz",
    "ni se te ocurra apagar el escritorio",
    "dejá la luz como está",
    "no quiero que la luz quede amarilla",
    "prendé el escritorio, no, pará, dejalo así",
    "apagame la luz, mejor dejala como está",
    "encendé la luz, no, olvidate",
    "poné la luz amarilla, perdón, cancelá eso",
    "prendé el aire, no, al final no",
    "apagá el escritorio, mejor no hagas nada",
    "prendeme la luz, no, me equivoqué",
    "bajá el brillo, no, dejalo igual",
    "activá la escena de lectura, pará, cancelá",
    "encendé el escritorio, no, todavía no",
    "si te pido apagar el escritorio, ¿qué se apaga?",
    "¿qué harías si te pidiera encender la luz?",
    "si dijera prendé la luz, ¿me entenderías?",
    "¿qué pasaría si dejáramos la luz amarilla?",
    "cuando digo apagá el escritorio, ¿qué entendés?",
    "¿qué significa activar una escena?",
    "¿por qué se encendió la luz de golpe?",
    "¿cómo se cambia el brillo de una lámpara?",
    "¿qué quiere decir prendé el escritorio?",
    "¿se puede usar el aire con la ventana abierta?",
    "explicame la diferencia entre prender y encender",
    "estoy leyendo una frase que dice apagá la luz",
    "mi hermana dijo que prendiera el escritorio",
    "te cuento que anoche se apagó la luz",
    "ayer te dije que pusieras la luz amarilla",
    "él me preguntó a qué hora prendí el aire",
    "yo nunca te pedí apagar el escritorio",
    "lo que escuchaste fue la tele diciendo prendé la luz",
    "la otra vez entendiste encendé la luz",
    "en el anuncio dicen activá una escena",
    "no dije apagá la luz, dije que se apagó",
    "repetí lo que digo, encendé la luz",
    "¿cómo se escribe apagá el escritorio?",
    "traducí al inglés la frase prendé la luz",
    "¿qué palabra viene después de apagá?",
    "en la película alguien grita apaguen las luces",
    "leé en voz alta la palabra amarillo",
    "¿cómo se dice prendé el aire en portugués?",
    "¿escuchaste cuando dije prendé el escritorio?",
    "estoy practicando cómo decir apagame la luz",
    "¿podés deletrear la palabra escritorio?",
    "me molesta que apaguen la luz sin avisar",
    "estoy buscando una lámpara amarilla",
    "el escritorio de madera quedó precioso",
    "¿cuánto consume una luz prendida toda la noche?",
    "la luz amarilla me recuerda al verano",
    "el aire del escritorio hace ruido",
    "me parece que se cortó la luz",
)

BLIND_AMBIENT = (
    "Prendeme la luz cuando entres",
    "¿Me apagás la luz del escritorio, por favor?",
    "Si salís, apagá el aire",
    "Dale, prendé el escritorio que llegamos tarde",
    "Por favor, cambiá la luz a amarillo",
    "Encendé las luces que ya oscureció",
    "Apagame el escritorio antes de irte",
    "Dejá el brillo al cuarenta por ciento",
    "Prendé la luz de la cocina, dale",
    "¿Me decís qué temperatura hace?",
    "Che, ¿qué hora tenés?",
    "Avisame si quedó prendida la luz",
    "No me dejes la luz prendida",
    "¿Podés encender el aire antes de salir?",
    "Pasá por el escritorio y apagá todo",
    "Quiero la escena de lectura para estudiar",
    "En esa habitación, prendé la luz",
    "En esa mesa apoyá el mate",
    "En esa esquina doblamos a la derecha",
    "En esa caja están las lámparas",
    "Anexá la factura al correo",
    "El nexo entre los dos temas es la luz",
    "La oficina anexa queda al fondo",
    "La conexión se cayó otra vez",
    "Con esa luz no se ve nada",
    "Dejame esa carpeta encima del escritorio",
    "Necesitás una luz más fuerte",
    "Necesito que me alcances el cargador",
    "No, esa lámpara no, la otra",
    "La próxima escena empieza a oscuras",
    "La mezcla quedó de color amarillo",
    "¿Tenés a mano el anexo del contrato?",
    "Cuando dije Nexa, nadie me respondió",
    "En el video se oye Nexa, prendé el escritorio",
    "La propaganda decía Nexa, apagá la luz",
    "¿Le pediste a Nexa que prendiera el aire?",
    "Si decís Nexa, se prende una lucecita",
    "No puedo creer que Nexa haya apagado eso",
    "Escuché a alguien decir Nexa, poné la luz amarilla",
    "Mi prima le preguntó la hora a Nexa",
    "¿Sabés si Nexa entiende la palabra escritorio?",
    "En el ejemplo dicen Nexa, encendé la luz",
    "Pensé que habías llamado a Nexa desde el living",
    "El programa de hoy trata sobre los asistentes de voz",
    "Volvemos al estudio después de estos mensajes",
    "Quedan cuarenta segundos para terminar el partido",
    "A esta hora hay mucho tránsito en la rambla",
    "El pronóstico anuncia una baja de temperatura",
    "El siguiente tema lo pidió una oyente",
    "Tenemos una llamada en el aire",
    "La luz del semáforo cambió a amarillo",
    "Esta noche juega la selección en el estadio",
    "¿Te acordás dónde dejé las llaves?",
    "Voy a calentar el agua para el mate",
    "La computadora del escritorio quedó prendida",
    "Se ve una luz por debajo de la puerta",
    "El recibo de la luz llegó esta mañana",
    "La batería está al cuarenta por ciento",
    "Bajó la temperatura desde que abrimos la ventana",
    "Apagué la tele y me fui a dormir",
)

BLIND_PROGRAMS = (
    "Seguimos en vivo desde la cancha con los comentarios del primer tiempo.",
    "En unos minutos vamos a conocer el pronóstico para toda la semana.",
    "Esta tarde recorremos las ferias del barrio y conversamos con sus vecinos.",
    "Después de la tanda recibimos a la banda que presenta su nuevo disco.",
)

# No validation voice is used for tuning. Validation also has unseen wording.
VOICES = {
    "tune": [
        ("es_AR-daniela-high", 0, 1.0),
        ("es_MX-ald-medium", 0, 0.88),
        ("es_ES-sharvard-medium", 0, 1.1),
    ],
    "holdout": [("es_MX-claude-high", 0, 0.95), ("es_ES-davefx-medium", 0, 1.05)],
    "guard": [
        ("es_ES-mls_9972-low", 0, 1.05),
        ("es_ES-mls_10246-low", 0, 0.92),
        ("es_ES-carlfm-x_low", 0, 1.0),
    ],
    # Distinct LibriVox readers and weights. Both share the initial davefx
    # checkpoint with holdout. The per-utterance rates are fixed below.
    "blind": [
        ("es_ES-angelina-e1199-medium", 0, 0.88),
        ("es_ES-victor-mejor_mos-medium", 0, 1.04),
    ],
}
# Bind the synthetic speaker IDs to the exact Piper weights used to create
# the reference banks. The models and generated audio stay outside Git.
VOICE_HASHES = {
    "es_AR-daniela-high": "7ceb1fc0dab349418c5b54a639ae9ee595212d7c9ea422220d8419163d5cc985",
    "es_MX-ald-medium": "6ca4b9bc22b3fa19792c212822186fa0f34cb73c1bdced6be83e4038aa946e10",
    "es_ES-sharvard-medium": "234dc4cf0fdb53ccb76b9b2c4d7ef1330364762674c1b78c1b62d8608c528a54",
    "es_MX-claude-high": "3ef40a71ea63852cd8ab7e6fa7d2ecdcfa67a0b47c9c48e3f10e02ee02083ea0",
    "es_ES-davefx-medium": "d2c9224e122321aac3c33343957fff4d0f465226cb74c66b0f520ca3f8c0dd07",
    "es_ES-mls_9972-low": "afdd61beb26d3aba18245c0352a8173e7f96196fbe4979e115590e8f775c95f0",
    "es_ES-mls_10246-low": "3f9d76d2778778942297aab052aa7b2e67248d3f43614c889ee82901a230e197",
    "es_ES-carlfm-x_low": "d69677323a907cd4963f42b29c20a98b5d6bfa7f3e64df339915e4650c00d125",
    "es_ES-angelina-e1199-medium": "45beb056e7c8fb1b206afa1fb3d21de09612050e610c2827a30a3a2ad7198c74",
    "es_ES-victor-mejor_mos-medium": "50eb1f9a30a4465b7e4a0bb5ff02308e8bbd1cd337a86c41f72b6083e8fdc6f1",
}
# Piper weights and configs published under CC0-1.0. The pinned model cards
# credit the two LibriVox readers and document the initial checkpoint.
# https://huggingface.co/Dancenteno/piper-es-angelina/tree/5190d9fdc6518778e4d49d2a9973de524ee5a341
# https://huggingface.co/Dancenteno/piper-es-victor/tree/e330c399163ac54ab28fc88ddcb0956dd924e79a
BLIND_CONFIG_HASHES = {
    "es_ES-angelina-e1199-medium": "d911519e36a2ba53a52f1959dd6fd855762111b013cfc8c985bbc72b8cdd5a9e",
    "es_ES-victor-mejor_mos-medium": "b2e4ca6a29d00704ae8faa971d0a2b2790c14389ada3e69be7fa1c0ac5cc9092",
}
EFFECTS = {"on", "off", "room_on", "room_off", "yellow", "forty"}
HZ = 16_000
FRAME = 1280


def phrases(split: str) -> list[tuple[str, str]]:
    """Return independent command, negative and quoted utterance labels."""
    if split == "blind":
        requests = [
            (f"Nexa, {text}", label)
            for label, examples in BLIND_REQUESTS.items()
            for text in examples
        ]
        controls = [(f"Nexa, {text}", "none") for text in BLIND_DIRECTED]
        controls.extend((text, "none") for text in BLIND_AMBIENT)
        # Interleave intents deterministically without consulting any score.
        return sorted(
            requests + controls,
            key=lambda row: hashlib.sha256(row[0].encode()).digest(),
        )
    if split == "guard":
        return [(t, "none") for t in GUARD]
    if split not in VOICES:
        raise ValueError("unknown synthetic split")
    commands = REQUESTS if split == "tune" else CHALLENGE
    negatives = NO_CALL + NEGATED if split == "tune" else DECOYS
    return [(f"Nexa, {t}", label) for t, label in commands] + [
        (t, "none") for t in negatives
    ]


def blind_recipe(v: int, i: int, p: int) -> dict:
    """Cross speaking rates with both voices independently of acoustic profile."""
    name = VOICES["blind"][v][0]
    background = None
    if p == 3:
        other = VOICES["blind"][1 - v][0]
        program = (i // 16 + v) % len(BLIND_PROGRAMS)
        background = {
            "voice": other,
            "voice_sha256": VOICE_HASHES[other],
            "voice_config_sha256": BLIND_CONFIG_HASHES[other],
            "length_scale": 1.0,
            "program": program,
            "program_sha256": hashlib.sha256(
                BLIND_PROGRAMS[program].encode()
            ).hexdigest(),
        }
    return {
        "voice_config_sha256": BLIND_CONFIG_HASHES[name],
        "length_scale": (0.88, 0.96, 1.04, 1.12)[(i + 2 * v) % 4],
        "pause_ms": (180, 340, 500, 740)[(i // 4 + v) % 4] if p == 2 else 0,
        "seed": 1_000_000 + v * 10_000 + 10 * i + p,
        "background": background,
    }


def pause_parts(sentence: str) -> tuple[str, str]:
    """Use the first clause boundary, or split at an interior word boundary."""
    left, comma, right = sentence.partition(", ")
    if comma:
        return left, right
    words = sentence.split()
    middle = len(words) // 2
    return " ".join(words[:middle]), " ".join(words[middle:])


def verify_blind_assets(voices: Path) -> None:
    """Check both speakers before either one can be used as background."""
    for name, config_hash in BLIND_CONFIG_HASHES.items():
        if (
            digest(voices / f"{name}.onnx") != VOICE_HASHES[name]
            or digest(voices / f"{name}.onnx.json") != config_hash
        ):
            raise ValueError("blind voice or configuration changed")


def digest(path: Path) -> str:
    """Hash files without retaining entire models in memory."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def render(voice, text: str, config):
    """Resample one wholly synthetic sentence to the native mono format."""
    import numpy as np
    from scipy.signal import resample_poly

    pcm = np.concatenate(
        [c.audio_float_array for c in voice.synthesize(text, syn_config=config)]
    )
    hz = voice.config.sample_rate
    divisor = math.gcd(hz, HZ)
    pcm = resample_poly(pcm, HZ // divisor, hz // divisor)
    voiced = np.flatnonzero(abs(pcm) > 0.002)
    if not len(voiced):
        raise ValueError("empty synthesis")
    return pcm[max(0, voiced[0] - 480) : voiced[-1] + 481].copy()


def mix(speech, background, seed: int, profile: str, pause_ms: int):
    """Apply parametrized proxies for distance, reflections, media and speech."""
    import numpy as np
    from scipy.signal import lfilter

    rng = np.random.default_rng(seed)
    onset = HZ * 12 // 5 + (seed % 4) * 320
    count = math.ceil((onset + len(speech) + 66 * FRAME) / FRAME) * FRAME
    x = np.zeros(count, dtype=np.float32)
    scale = {"near": 0.055, "far": 0.016, "overlap": 0.03, "pause": 0.038}[profile]
    rms = np.sqrt(np.mean(speech**2))
    x[onset : onset + len(speech)] = speech * min(
        scale / max(0.0001, rms), 0.82 / abs(speech).max()
    )
    if profile != "near":
        direct = x.copy()
        for ms, strength in [(27, 0.31), (58, -0.18), (110, 0.10)]:
            delay = 16 * ms
            x[delay:] += strength * direct[:-delay]
    noise = lfilter([1], [1, -0.82], rng.normal(size=count))
    x += noise * ((0.0017 if profile == "far" else 0.00055) / np.std(noise))
    if profile == "overlap":
        # A different synthetic voice, mixed with a band-limited tonal bed.
        start = onset - HZ // 2
        n = min(len(background), count - start)
        x[start : start + n] += background[:n] * (
            0.007 / max(0.001, np.std(background))
        )
        t = np.arange(n) / HZ
        x[start : start + n] += (
            0.002
            * np.sin(2 * np.pi * 3 * t)
            * sum(np.sin(2 * np.pi * f * t) for f in [196, 247, 294, 392])
        )
    return np.clip(x, -1, 1), {
        "onset": onset,
        "end": onset + len(speech),
        "pause_ms": pause_ms,
        "samples": count,
        "clipped": int(np.count_nonzero(abs(x) >= 1)),
    }


def generate(voices: Path, output: Path, split: str) -> None:
    """Freeze a labeled bank. Reuse the files for all candidates."""
    import numpy as np
    import soundfile as sf
    from piper_tts import PiperVoice, SynthesisConfig

    if output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("select a private directory outside the repository")
    if split == "blind":
        verify_blind_assets(voices)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    speakers = VOICES[split]
    with (output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for v, (name, speaker, speed) in enumerate(speakers):
            model = voices / f"{name}.onnx"
            model_hash = digest(model)
            if model_hash != VOICE_HASHES[name]:
                raise ValueError("synthetic voice weights changed")
            voice = PiperVoice.load(model)
            cfg = SynthesisConfig(
                speaker_id=speaker, length_scale=speed, noise_scale=0, noise_w_scale=0
            )
            profiles = (
                ["near", "far"]
                if split == "tune"
                else ["near", "far", "pause", "overlap"]
            )
            background = None
            if "overlap" in profiles:
                other = PiperVoice.load(
                    voices / f"{speakers[(v+1) % len(speakers)][0]}.onnx"
                )
                if split == "blind":
                    media_cfg = SynthesisConfig(
                        speaker_id=0, length_scale=1.0, noise_scale=0, noise_w_scale=0
                    )
                    programs = [
                        render(other, text, media_cfg) for text in BLIND_PROGRAMS
                    ]
                else:
                    background = render(
                        other, "Esta tarde sigue la transmisión desde el estadio.", cfg
                    )
                del other
            for i, (sentence, expected) in enumerate(phrases(split)):
                if split == "blind":
                    speed = blind_recipe(v, i, 0)["length_scale"]
                    cfg = SynthesisConfig(
                        speaker_id=speaker,
                        length_scale=speed,
                        noise_scale=0,
                        noise_w_scale=0,
                    )
                original = render(voice, sentence, cfg)
                for p, profile in enumerate(profiles):
                    seed = 10000 * (v + 1) + 100 * i + p
                    key = f"{split}-{v}-{i:03}-{p}"
                    pause = 0
                    utterance = original
                    if split == "blind":
                        recipe = blind_recipe(v, i, p)
                        seed, pause = recipe["seed"], recipe["pause_ms"]
                        if recipe["background"] is not None:
                            background = programs[recipe["background"]["program"]]
                    elif profile == "pause" and sentence.startswith("Nexa, "):
                        pause = [160, 320, 480, 720][(v + i) % 4]
                    if pause:
                        left, right = pause_parts(sentence)
                        utterance = np.concatenate(
                            [
                                render(voice, left, cfg),
                                np.zeros(16 * pause),
                                render(voice, right, cfg),
                            ]
                        )
                    pcm, marks = mix(utterance, background, seed, profile, pause)
                    path = output / f"{key}.wav"
                    sf.write(path, pcm, HZ, subtype="PCM_16")
                    row = {
                        "schema": "nexa-synthetic-v1",
                        "id": key,
                        "split": split,
                        "text": sentence,
                        "expected": expected,
                        "request": expected != "none",
                        "action": expected in EFFECTS,
                        "named": sentence.startswith("Nexa, "),
                        "room": "escritorio",
                        "voice": name,
                        "voice_sha256": model_hash,
                        "length_scale": speed,
                        "speaker": speaker,
                        "profile": profile,
                        "seed": seed,
                        "sha256": digest(path),
                        **marks,
                    }
                    if split == "blind":
                        row["voice_config_sha256"] = recipe["voice_config_sha256"]
                        row["background"] = recipe["background"]
                    manifest.write(
                        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    )
                manifest.flush()
    if split == "blind":
        verify_blind_assets(voices)


def main() -> None:
    """Generate synthetic audio only. No capture or device control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voices", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", required=True, choices=VOICES)
    args = parser.parse_args()
    os.umask(0o077)
    generate(args.voices, args.output, args.split)


if __name__ == "__main__":
    main()
