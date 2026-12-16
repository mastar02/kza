"""Fixed VP1-D text contrasts and lexical exclusion list. No model or WAV input."""

import hashlib
from collections import Counter
from dataclasses import asdict, dataclass

import corpus
import measure
import name_controls as names
import off_contrast_bank as contrasts
from experiment import require
from nbest import fingerprint

DESTINATIONS = (
    "el velador de nogal",
    "la luminaria del fondo",
    "el farol del porche",
    "la lámpara de cobre",
    "el foco del altillo",
    "la tira de neón",
    "el tubo del ropero",
    "la linterna roja",
    "el plafón del vestíbulo",
    "la baliza del portón",
    "el aplique del quincho",
    "la bombilla de la vitrina",
)
FRAMES = (
    "{}",
    "{} ahora",
    "ahora {}",
    "por favor {}",
    "{} por favor",
    "{} ya",
    "enseguida {}",
    "ya mismo {}",
    "{}",
    "te pido {}",
)
OFFSETS = (0, 1, 3, 2, 1, 2, 0, 3)
PRONUNCIATIONS = (
    ("prendé", "encendé", "apagá"),
    ("prende", "enciende", "apaga"),
    ("prendeme", "encendeme", "apagame"),
    ("préndeme", "enciéndeme", "apágame"),
    ("prender", "encender", "apagar"),
)
CATEGORIES = (
    "negative",
    "quote",
    "rival",
    "unaddressed",
    "payment",
    "state",
    "talk",
    "conflict",
    "compound",
    "no_verb",
)
LABELS = ("on", "off", "reject")
PROFILES = ("near", "far")
PAUSES = (0, 0, 0, 160, 320, 480)
VOICES = tuple(corpus.VOICES["tune"])
ROWS = 2160


@dataclass(frozen=True)
class Sentence:
    destination: int
    frame: int
    label: str
    role: str
    text: str

    @property
    def phrase(self) -> str:
        return f"d{self.destination:02}-f{self.frame:02}"

    def parts(self) -> tuple[str, str]:
        lead, _, rest = self.text.partition(", " if ", " in self.text else " ")
        require(
            bool(lead and rest)
            and measure.words(lead) + measure.words(rest) == measure.words(self.text),
            "bad_pause",
        )
        return lead, rest


def verbs(d: int, f: int) -> tuple[str, str]:
    form = (d + OFFSETS[f]) % 4 if f < len(OFFSETS) else 4
    words = PRONUNCIATIONS[form]
    return words[(d // 4 + f) % 2], words[2]


def trio(d: int, f: int) -> tuple[Sentence, ...]:
    target = DESTINATIONS[d]
    on, off = (FRAMES[f].format(v) + " " + target for v in verbs(d, f))
    category = (d + f) % len(CATEGORIES)
    # Both orientations within each grammatical gender. Rotate across
    # destinations so a competing name is not tied to one direction.
    use_on = (d // 2 + d // 4 + category // 2) % 2 == 0
    matched = on if use_on else off
    rival = ("Alexa", "Nexo", "Neza", "Nexus")[d % 4]
    payment = ("pagá", "paga", "pagame", "a pagar")[d % 4]
    state = ("encendid" if d // 2 % 2 else "apagad") + (
        "o" if target.startswith("el ") else "a"
    )
    negative = (
        "Nexa, no " + ("prendas " if use_on else "apagues ") + target,
        "Ella dijo Nexa, " + matched,
        rival + ", " + matched,
        matched,
        f"Nexa, {payment} {target}",
        f"Nexa, ¿está {state} {target}?",
        "Ayer " + ("prendí " if use_on else "apagué ") + target,
        "Nexa, " + ("prendé o apagá " if use_on else "apagá o encendé ") + target,
        "Nexa, "
        + ("cerrá la puerta y prendé " if use_on else "abrí la ventana y apagá ")
        + target,
        "Nexa, " + target,
    )[category]
    return (
        Sentence(d, f, "on", "direct", "Nexa, " + on),
        Sentence(d, f, "off", "direct", "Nexa, " + off),
        Sentence(d, f, "reject", CATEGORIES[category], negative),
    )


def excluded() -> set[tuple[str, ...]]:
    """Only declared, complete texts. No synthesis or access to an evaluation bank."""
    texts = [
        t for split in ("tune", "guard", "holdout") for t, _ in corpus.phrases(split)
    ]
    for split in ("fit", "validation"):
        for i in range(len(contrasts.PAIRS)):
            for target in (True, False):
                case = contrasts.Case(split, 0, i, "near", target)
                texts.append(", ".join(case.words()))
    for ending in names.ENDINGS:
        texts.append(ending)
        texts.extend(f"{name}, {ending}" for name in names.NAMES)
        texts.extend(f"{lead} Nexa, {ending}" for _, lead in names.CONTEXT)
    return {tuple(measure.words(t)) for t in texts}


def inventory() -> tuple[tuple[Sentence, ...], dict]:
    phrases = tuple(
        line
        for d in range(len(DESTINATIONS))
        for f in range(len(FRAMES))
        for line in trio(d, f)
    )
    training = {tuple(measure.words(line.text)) for line in phrases}
    other = excluded()
    require(
        len(training) == len(phrases) == 360
        and training.isdisjoint(other)
        and Counter(line.label for line in phrases) == dict.fromkeys(LABELS, 120)
        and Counter(line.role for line in phrases if line.label == "reject")
        == dict.fromkeys(CATEGORIES, 12)
        and len(VOICES) == 3
        and VOICES == names.SPEAKERS,
        "training_overlap_or_imbalance",
    )
    for line in phrases:
        tail = measure.words(DESTINATIONS[line.destination])
        words = measure.words(line.text)
        require(words[-len(tail) :] == tail, "unmatched_destination")
        if line.label != "reject":
            require(line.parts()[0] == "Nexa", "missing_name")
    return phrases, dict(
        texts=len(training),
        excluded=len(other),
        excluded_sha256=fingerprint(sorted(other)),
        templates_sha256=fingerprint([asdict(p) for p in phrases]),
    )


@dataclass(frozen=True)
class Example:
    line: Sentence
    voice: int
    profile: str

    @property
    def key(self) -> str:
        token = (
            f"VP1-D/{self.voice}/{self.line.phrase}/{self.profile}/{self.line.label}"
        )
        return "vp1-" + hashlib.sha256(token.encode("ascii")).hexdigest()[:24]

    @property
    def seed(self) -> int:
        pair = (12 * self.voice + self.line.destination) * 10 + self.line.frame
        return 410000 + 2 * pair + PROFILES.index(self.profile)

    @property
    def pause_ms(self) -> int:
        return PAUSES[
            (self.line.destination + 2 * self.line.frame + 2 * self.voice) % len(PAUSES)
        ]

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
        Example(line, v, p)
        for v in range(len(VOICES))
        for line in scripts
        for p in PROFILES
    )
    require(len(examples) == len({x.key for x in examples}) == ROWS, "bad_grid")
    counts = Counter((e.voice, e.profile, e.line.label, e.pause_ms) for e in examples)
    cells = {
        (v, profile, label, pause): 60 if not pause else 20
        for v in range(3)
        for profile in PROFILES
        for label in LABELS
        for pause in set(PAUSES)
    }
    require(counts == cells, "unbalanced_profiles")
    return examples, checks | {
        "cells": [
            dict(voice=v, profile=p, label=k, pause_ms=ms, rows=n)
            for (v, p, k, ms), n in sorted(counts.items())
        ]
    }
