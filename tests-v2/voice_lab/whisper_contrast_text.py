"""WLA2. Matched address contrasts for training, with no waveform or model I/O."""

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass

import measure
import polarity_corpus_text as vp
from experiment import require
from nbest import fingerprint

VOICES = vp.VOICES
PROFILES = vp.PROFILES
PAUSES = vp.PAUSES
ROWS = 2160
ROLES = ("on", "off", "rival", "bare", "quote", "negative")
RIVALS = ("Alexa", "Nexo", "Neza", "Nexus", "Mexa", "Nela")
LEADS = ("Ella dijo", "Ayer dije", "Él pidió", "Vos dijiste", "Escuché decir")
# Positive imperatives and their negative forms, including the clitic.
FORMS = (
    ("prendé", "apagá", "prendas", "apagues"),
    ("encendé", "apagá", "enciendas", "apagues"),
    ("prendeme", "apagame", "me prendas", "me apagues"),
    ("encendeme", "apagame", "me enciendas", "me apagues"),
)
DESTINATIONS = (
    "la luz del zaguán",
    "el farol de la entrada",
    "la lámpara de la cómoda",
    "las luces del parrillero",
    "el foco del patio",
    "el velador de la mesita",
    "el aplique del pasillo",
    "la luz de la despensa",
    "las luces de la pérgola",
    "la tira de la mesada",
    "el farol del jardín",
    "el reflector del portón",
    "las luces del balcón",
    "el foco del lavadero",
    "la lámpara colgante",
    "la luz de la cochera",
    "el velador de madera",
    "los focos del alero",
    "la luz del placar",
    "la lámpara del comedor",
    "el farol de la reja",
    "las luces del estar",
    "la tira del mueble",
    "el foco de la parrilla",
    "los focos de la galería",
    "la luz del recibidor",
    "el aplique de la escalera",
    "la lámpara del piano",
    "el velador de vidrio",
    "el reflector de la cancha",
    "la lámpara de la repisa",
    "la luz del dormitorio",
    "el foco del baño",
    "las luces de la pileta",
    "el farol de la vereda",
    "la tira de la alacena",
    "la luz del vestidor",
    "el plafón de la cocina",
    "las luces del patio chico",
    "la lámpara del rincón",
    "el foco de la puerta",
    "el velador de cerámica",
    "el aplique del espejo",
    "la luz de la barra",
    "los focos del taller",
    "el farol del camino",
    "la lámpara del living",
    "el tubo del garaje",
    "las luces de la fuente",
    "la luz de la biblioteca",
    "el velador blanco",
    "el foco de la azotea",
    "el aplique del respaldo",
    "la lámpara de costura",
    "el farol de la huerta",
    "la luz del depósito",
    "los focos de la terraza",
    "la lámpara del escritorio",
    "la luz del altillo",
    "el tubo del galpón",
)


@dataclass(frozen=True)
class Sentence:
    group: int
    label: str
    role: str
    text: str

    @property
    def phrase(self) -> str:
        return f"g{self.group:02}"

    def parts(self) -> tuple[str, str]:
        # Keep the entire narrative lead before the pause. Without a name,
        # split after the first word, as in VP1-D.
        left, _, right = self.text.partition(", " if ", " in self.text else " ")
        require(
            bool(left and right)
            and measure.words(left) + measure.words(right) == measure.words(self.text),
            "bad_pause",
        )
        return left, right


def _group(g: int, target: str) -> tuple[Sentence, ...]:
    # Opposite directions in consecutive blocks, then rotate the name.
    # Independently rotate forms so each pause column gets all four.
    block, column = divmod(g, 6)
    rotation = block // 2
    rival = RIVALS[(column + rotation) % 6]
    use_on = (column + block) % 2 == 0
    on, off, not_on, not_off = FORMS[((column + 1) // 2 - rotation) % 4]
    verb, negated = (on, not_on) if use_on else (off, not_off)
    body = f"{verb} {target}"
    return (
        Sentence(g, "on", "on", f"Nexa, {on} {target}"),
        Sentence(g, "off", "off", f"Nexa, {off} {target}"),
        Sentence(g, "reject", "rival", f"{rival}, {body}"),
        Sentence(g, "reject", "bare", body),
        Sentence(g, "reject", "quote", f"{LEADS[rotation]} Nexa, {body}"),
        Sentence(g, "reject", "negative", f"Nexa, no {negated} {target}"),
    )


def inventory() -> tuple[tuple[Sentence, ...], dict]:
    previous, _ = vp.inventory()
    excluded = vp.excluded() | {tuple(measure.words(s.text)) for s in previous}
    targets = {tuple(measure.words(t)) for t in DESTINATIONS}
    groups = tuple(_group(g, t) for g, t in enumerate(DESTINATIONS))
    scripts = tuple(s for group in groups for s in group)
    texts = {tuple(measure.words(s.text)) for s in scripts}
    matches = Counter(
        (rival.parts()[0], direct.label)
        for on, off, rival, bare, quote, _ in groups
        for direct in (on, off)
        if direct.parts()[1] == rival.parts()[1] == bare.text == quote.parts()[1]
    )
    require(
        len(targets) == 60
        and all(t and t != words[-len(t) :] for t in targets for words in excluded)
        and len(texts) == len(scripts) == 360
        and texts.isdisjoint(excluded)
        and matches == {(name, k): 5 for name in RIVALS for k in ("on", "off")}
        and Counter(s.role for s in scripts) == dict.fromkeys(ROLES, 60),
        "training_overlap_or_imbalance",
    )
    return scripts, dict(
        texts=len(texts),
        excluded=len(excluded),
        excluded_sha256=fingerprint(sorted(excluded)),
        templates_sha256=fingerprint([asdict(s) for s in scripts]),
    )


@dataclass(frozen=True)
class Example:
    line: Sentence
    voice: int
    profile: str

    @property
    def key(self) -> str:
        token = f"WLA2/{self.voice}/{self.line.phrase}/{self.profile}/{self.line.role}"
        return "w2-" + hashlib.sha256(token.encode("ascii")).hexdigest()[:24]

    @property
    def seed(self) -> int:
        return (
            520000
            + 2 * (60 * self.voice + self.line.group)
            + PROFILES.index(self.profile)
        )

    @property
    def pause_ms(self) -> int:
        return PAUSES[(self.line.group + 2 * self.voice) % 6]

    def identity(self) -> dict:
        return dict(
            id=self.key,
            label=self.line.label,
            voice=self.voice,
            phrase=self.line.phrase,
            profile=self.profile,
            role=self.line.role,
            pause_ms=self.pause_ms,
            seed=self.seed,
            text_sha256=hashlib.sha256(self.line.text.encode("utf8")).hexdigest(),
        )


def grid() -> tuple[tuple[Example, ...], dict]:
    scripts, checks = inventory()
    examples = tuple(
        Example(line, v, profile)
        for v in range(len(VOICES))
        for line in scripts
        for profile in PROFILES
    )
    require(len(examples) == len({e.key for e in examples}) == ROWS, "bad_grid")
    counts = Counter((e.voice, e.profile, e.line.label, e.pause_ms) for e in examples)
    require(
        counts
        == {
            (v, profile, label, ms): (30 if ms == 0 else 10)
            * (4 if label == "reject" else 1)
            for v in range(3)
            for profile in PROFILES
            for label in vp.LABELS
            for ms in set(PAUSES)
        },
        "unbalanced_profiles",
    )
    return examples, checks | {
        "cells": [
            dict(voice=v, profile=p, label=k, pause_ms=ms, rows=n)
            for (v, p, k, ms), n in sorted(counts.items())
        ]
    }
