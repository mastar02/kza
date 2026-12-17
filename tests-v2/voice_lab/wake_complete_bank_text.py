"""WN5-X. Read the preregistered text tables, never a waveform or evaluation file."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import polarity_corpus_text as vp
import wake_address_bank_signal as held
import whisper_contrast_text as wla

PLAN = "5c56d257c05afd73c251e6c2b38202f8ce156f27ab2a64f4b4b53d4b73ba9d3b"
INVENTORY = "c0822e50eb369ea443371e83aa43ae8b40f269bb68a81a08e35507cd06746461"
ROWS = 1728
ROLES = (
    "on",
    "off",
    "on_polite",
    "off_polite",
    "past",
    "state",
    "payment",
    "rival",
    "quote",
    "negative",
    "retract",
    "continuation",
)
PAUSES = (0, 160, 320, 480)
SCALES = (0.88, 1.0, 1.1)


@dataclass(frozen=True)
class Sentence(wla.Sentence):
    direction: str


@dataclass(frozen=True)
class Example(wla.Example):
    """Only label is a whole-phrase target. Direction pairs rejects with switches."""

    line: Sentence

    @property
    def group(self) -> int:
        return self.line.group

    @property
    def role(self) -> str:
        return self.line.role

    @property
    def label(self) -> str:
        return self.line.label

    @property
    def direction(self) -> str:
        return self.line.direction

    @property
    def key(self) -> str:
        return (
            "wn5-" + sha(encode([self.voice, self.group, self.role, self.profile]))[:24]
        )

    @property
    def seed(self) -> int:
        return (
            530000
            + 2 * (24 * self.voice + self.group)
            + vp.PROFILES.index(self.profile)
        )

    @property
    def pause_ms(self) -> int:
        return PAUSES[(self.group + self.voice) % 4]

    @property
    def length_scale(self) -> float:
        return SCALES[(self.group // 4 + self.voice) % 3]

    def identity(self) -> dict:
        return super().identity() | dict(
            group=self.group, direction=self.direction, length_scale=self.length_scale
        )


def _table():
    path = exp.LAB / "WAKE_COMPLETE_BANK.md"
    require(path.resolve() == path and path.is_file(), "wn5_plan")
    raw = path.read_bytes()
    require(sha(raw) == PLAN, "wn5_plan")
    table = [
        tuple(cell.strip() for cell in s.split("|")[1:-1])
        for s in raw.decode().splitlines()
        if s.startswith("| ")
    ]
    targets = tuple(t for g, t in table[1:25] if g.isdigit())
    patterns = {row[0]: row[1:] for row in table[26:]}
    require(
        [row[0] for row in table[1:25]] == list(map(str, range(24)))
        and len(targets) == 24
        and len(patterns) == 11
        and all(len(row) == 3 for row in patterns.values()),
        "wn5_table",
    )
    return targets, patterns


def _scripts(v, g, target, patterns):
    k = (g + g // 12 + 2 * v) % 3
    b = g // 6
    r = (g + b + v) % 6
    rival_on = (b + r + v) % 2 == 0
    varying = ((j + g + 2 * v) % 5 < 3 for j in range(5))
    past_on, state_on, negative, retract, continuation = varying
    on = (
        True,
        False,
        True,
        False,
        past_on,
        state_on,
        False,
        rival_on,
        not rival_on,
        negative,
        retract,
        continuation,
    )
    article = target.split()[0]
    plural = article.endswith("s")
    ending = ("a" if article in ("la", "las") else "o") + ("s" if plural else "")
    for role, positive in zip(ROLES, on, strict=True):
        direction = "on" if positive else "off"
        label = direction if role in ROLES[:4] else "reject"
        past = ("prendió", "prendió", "encendió")[k] if positive else "apagó"
        state = (
            ("prendid", "prendid", "encendid")[k] if positive else "apagad"
        ) + ending
        direct = patterns["A " + direction][k].replace("T", target)
        polite = patterns["B " + direction][k].replace("T", target)
        question = patterns["S"][k].replace("D", state)
        if plural:
            question = question.replace("está", "están").replace("quedó", "quedaron")
        body = {
            "past": patterns["P"][k].replace("V", past).replace("T", target),
            "state": question.replace("T", target),
            "payment": direct[1:],
            "negative": patterns["N " + direction][k].replace("T", target),
            "retract": direct + patterns["R"][k],
            "continuation": direct + " " + patterns["I"][k],
        }.get(role, polite if role.endswith("_polite") else direct)
        text = f"Nexa, {body}"
        if role == "rival":
            text = f"{wla.RIVALS[r]}, {polite}"
        elif role == "quote":
            text = f"{patterns['C'][k]} “{text}”"
        yield Sentence(g, label, role, text, direction)


def _normalized(texts):
    return [tuple(measure.words(t)) for t in texts]


def _exclusions():
    # WN4-V2's *public* exclusion list already covers WLA2, WN2, BA15 and BA1.
    prompts, _ = held.grid()
    prior, _ = vp.inventory()
    return (
        held._exclusions()
        | set(_normalized(p.text for p in prompts))
        | vp.excluded()
        | set(_normalized(p.text for p in prior))
    )


def _inventory():
    targets, patterns = _table()
    destinations = set(_normalized(targets))
    other_objects = (
        t for _, _, fit, validation in vp.contrasts.PAIRS for t in (fit, validation)
    )
    require(
        len(destinations) == 24
        and destinations.isdisjoint(_normalized(other_objects))
        and destinations.isdisjoint(_normalized((*wla.DESTINATIONS, *vp.DESTINATIONS)))
        and tuple(sorted(s[2] for s in wla.VOICES)) == SCALES,
        "wn5_destinations",
    )
    examples = tuple(
        Example(line, v, profile)
        for v in range(3)
        for g, target in enumerate(targets)
        for line in _scripts(v, g, target, patterns)
        for profile in vp.PROFILES
    )
    lines = _normalized(e.line.text for e in examples[::2])
    other = _exclusions()
    require(
        len(lines) == len(set(lines)) == 864 and other.isdisjoint(lines), "wn5_text"
    )
    require(
        len(examples) == ROWS == len({e.key for e in examples})
        and Counter(e.label for e in examples)
        == {"on": 288, "off": 288, "reject": 1152},
        "wn5_grid",
    )
    return examples, dict(
        texts=len(lines),
        normalized_sha256=sha(encode(lines)),
        excluded=len(other),
        excluded_sha256=sha(encode(sorted(other))),
        grid_sha256=sha(encode([e.identity() for e in examples])),
    )


def grid() -> tuple[tuple[Example, ...], dict]:
    examples, checks = _inventory()
    require(sha(encode(checks)) == INVENTORY, "wn5_inventory")
    return examples, checks
