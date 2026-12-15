"""Fixed contrast pairs. No detector labels are passed into either inference path."""

from __future__ import annotations

from dataclasses import dataclass

import corpus
import name_controls as controls

SPEAKERS = {
    "fit": tuple(corpus.VOICES["tune"]),
    "validation": tuple(corpus.VOICES["holdout"]),
}
CONFIG = {
    **controls.CONFIG,
    "es_MX-claude-high": "1afc81f703c0e4cb3b4d7c0dca096b8b54a98806807f0170cf5eb5557723c12d",
    "es_ES-davefx-medium": "7d82d069eccca0f87963bd23c33166fe1ef6d24a6b231543931bfe692397f256",
}
PROFILES = ("near", "far", "pause", "overlap")
FORMS = ("apagá", "apaga", "apagame", "apagar")
# Contrast, template, fit complement and validation complement. The deliberate
# lost-context twin has exactly the same audible words and samples.
PAIRS = (
    ("paga_voseo", "pagá {}", "la luz", "la luz"),
    ("paga", "paga {}", "la luz de la entrada", "la luz del apartamento"),
    ("pagame", "pagame {}", "la luz de casa", "la luz del local"),
    ("a_pagar", "a pagar {}", "la luz del mes", "la luz de este mes"),
    ("a_parar", "a parar {}", "la lámpara del sillón", "la lámpara de pie"),
    ("a_para", "a para {}", "el foco de la ventana", "el foco del techo"),
    ("papa", "papá, {}", "la luz del patio", "la luz de la terraza"),
    ("tapaba", "tapaba {}", "la luz del balcón", "la luz de la ventana"),
    ("aprende", "aprendé {}", "el velador del cuarto", "el aplique del baño"),
    ("apagada", "apagada {}", "la luz del comedor", "la luz del sótano"),
    ("apagado", "apagado {}", "el reflector de afuera", "el reflector del fondo"),
    ("a_pagar_2", "a pagar {}", "la luz del taller", "la luz del galpón"),
    ("no_apagues", "no apagues {}", "la luz de la cocina", "la luz del pasillo"),
    (
        "no_la_apagues",
        "no la apagues, {}",
        "la lámpara de lectura",
        "la lámpara de la mesa",
    ),
    ("prende", "prendé {}", "la luz de la escalera", "la luz del corredor"),
    ("encende", "encendé {}", "el foco del jardín", "el foco del garaje"),
    ("state", "¿está apagada {}?", "la luz de arriba", "la luz de abajo"),
    ("why", "¿por qué apagaste {}?", "la luz de la sala", "la luz del lavadero"),
    (
        "quote",
        "repetí la frase apagame {}",
        "la lámpara de atrás",
        "la lámpara pequeña",
    ),
    ("mention", "ella dijo apagar {}", "las luces del fondo", "las luces de adelante"),
    ("correction", "apagá {}, mejor no", "la luz de la mesa", "la luz del baño"),
    ("other_name", "apaga {}", "la lámpara del salón", "la lámpara del estudio"),
    ("removed_quote", "apagame {}", "el velador del hall", "el velador azul"),
    ("intonation", "¿apagar {}?", "las luces de afuera", "las luces de la casa"),
)
PROGRAM = "La semana que viene empieza una nueva temporada de historias en la radio."


@dataclass(frozen=True)
class Case:
    split: str
    voice: int
    pair: int
    profile: str
    target: bool

    @property
    def key(self):
        return f"{self.split}-{self.voice}-{self.pair:02}-{self.profile}-{int(self.target)}"

    @property
    def form(self):
        return FORMS[self.pair % len(FORMS)]

    @property
    def group(self):
        return PAIRS[self.pair][0]

    @property
    def primary(self):
        return self.form != "apagar" and self.group != "removed_quote"

    def words(self):
        group, template, fit, validation = PAIRS[self.pair]
        body = self.form + " {}" if self.target else template
        lead = "Alexa" if not self.target and group == "other_name" else "Nexa"
        return lead, body.format(fit if self.split == "fit" else validation)


def grid():
    for split, voices in SPEAKERS.items():
        for i in range(len(voices)):
            for pair in range(len(PAIRS)):
                for profile in PROFILES:
                    for target in (True, False):
                        yield Case(split, i, pair, profile, target)
