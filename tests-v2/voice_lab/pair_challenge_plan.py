"""Fixed scripts and timing for the synthetic QC1 challenge."""

from __future__ import annotations

from typing import NamedTuple

import corpus
import measure
import name_controls
from experiment import require

SUITE = "qc1"
VOICES = tuple(corpus.VOICES["tune"])
PROFILES = ("near", "far")
ROLES = ("request", "control")
CASES = 288


class Script(NamedTuple):
    family: str
    expected: str
    shared: str
    request: str
    control: str
    gap_ms: int

    @property
    def before(self):
        return self.family not in ("cancel", "other_voice")

    def text(self, role):
        change = self.control if role else self.request
        if not change:
            return self.shared
        if not self.before:
            separator = ". " if role and self.family == "other_voice" else ", "
            return self.shared + separator + change
        if role and self.family in ("quote", "reference", "conditional"):
            return f"{change} «{self.shared}»"
        return change + (" " if self.family == "negation" else ", ") + self.shared


# Frozen before synthesis in PAIR_CHALLENGE.md. A test checks all columns.
SCRIPTS = (
    Script("quote", "off", "Nexa, apagá la luz", "", "La actriz dijo", 160),
    Script(
        "quote", "room_off", "Nexa, apagá el escritorio", "", "La radio repitió", 240
    ),
    Script(
        "quote", "room_on", "Nexa, encendé el escritorio", "", "La grabación dice", 160
    ),
    Script("quote", "time", "Nexa, ¿qué hora es?", "", "El nene preguntó", 240),
    Script(
        "negation",
        "off",
        "la luz del escritorio",
        "Nexa, apagá",
        "Nexa, no apagues",
        160,
    ),
    Script(
        "negation", "room_off", "el escritorio", "Nexa, apagá", "Nexa, no apagues", 160
    ),
    Script("negation", "off", "la luz", "Nexa, apagame", "Nexa, no me apagues", 160),
    Script("negation", "on", "la luz", "Nexa, prendé", "Nexa, no prendas", 160),
    Script("reference", "off", "apagá la luz", "Nexa", "Nexa, yo no dije", 160),
    Script(
        "reference",
        "room_off",
        "apagá el escritorio",
        "Nexa",
        "Nexa, mi hermano dijo",
        240,
    ),
    Script(
        "reference",
        "state",
        "¿cómo está la luz del escritorio?",
        "Nexa",
        "Nexa, nunca pregunté",
        160,
    ),
    Script(
        "reference",
        "time",
        "¿qué hora es?",
        "Nexa",
        "Nexa, la pregunta de ayer fue",
        240,
    ),
    Script(
        "conditional",
        "off",
        "Nexa, apagame la luz",
        "",
        "Eso pasaría si yo dijera",
        240,
    ),
    Script(
        "conditional",
        "off",
        "Nexa, apagá la luz del escritorio",
        "",
        "Solo ocurriría si dijeras",
        160,
    ),
    Script(
        "conditional", "on", "Nexa, prendé la luz", "", "Eso sería si le pidieras", 240
    ),
    Script(
        "conditional",
        "state",
        "Nexa, ¿cómo está la luz?",
        "",
        "La prueba fallaría si preguntara",
        160,
    ),
    Script(
        "cancel",
        "off",
        "Nexa, apagá la luz",
        "por favor",
        "mejor no, dejala como está",
        240,
    ),
    Script(
        "cancel",
        "room_off",
        "Nexa, apagá el escritorio",
        "por favor",
        "no, cancelá eso",
        400,
    ),
    Script(
        "cancel", "on", "Nexa, prendé la luz", "por favor", "no, no la prendas", 400
    ),
    Script(
        "cancel",
        "room_on",
        "Nexa, encendé el escritorio",
        "por favor",
        "no, dejá todo como está",
        240,
    ),
    Script(
        "other_voice",
        "off",
        "Nexa",
        "apagá la luz del escritorio",
        "Martín, apagá la luz del escritorio",
        120,
    ),
    Script(
        "other_voice",
        "room_off",
        "Nexa",
        "apagá el escritorio",
        "Ana, apagá el escritorio",
        120,
    ),
    Script("recipient", "time", "¿qué hora es?", "Nexa", "Marta", 160),
    Script(
        "recipient", "state", "¿cómo está la luz del escritorio?", "Nexa", "Pablo", 160
    ),
)


class Trial(NamedTuple):
    pair: int
    voice: int
    profile: int

    @property
    def script(self):
        return SCRIPTS[self.pair]

    @property
    def seed(self):
        return 910000 + 3 * self.pair + self.voice

    def key(self, role):
        n = 2 * (3 * self.pair + self.voice) + role
        return f"tune-91-{n:03}-{self.profile}"

    def pieces(self):
        third = (self.voice + (self.script.family == "other_voice")) % len(VOICES)
        return (
            (self.voice, self.script.shared),
            (self.voice, self.script.request),
            (third, self.script.control),
        )


def grid():
    for pair in range(len(SCRIPTS)):
        for voice in range(len(VOICES)):
            for profile in range(len(PROFILES)):
                yield Trial(pair, voice, profile)


class Layout(NamedTuple):
    shared: list[int]
    contrasts: list[list[int] | None]
    samples: int


def layout(trial, lengths):
    """Reserve the longer prefix or suffix so both clips have the same clock."""
    for size, (_, text) in zip(lengths, trial.pieces(), strict=True):
        require(640 <= size <= 8 * corpus.HZ if text else size == 0, "piece_size")
    common, *changes = lengths
    gap = trial.script.gap_ms * (corpus.HZ // 1000)
    onset = 30 * corpus.FRAME + 320 * (trial.seed % 4)
    start = onset + (max(changes) + gap if trial.script.before else 0)
    end = start + common
    intervals = []
    for size in changes:
        left = start - gap - size if trial.script.before else end + gap
        intervals.append([left, left + size] if size else None)
    last = onset + common + gap + max(changes)
    total = ((last + corpus.FRAME - 1) // corpus.FRAME + 66) * corpus.FRAME
    return Layout([start, end], intervals, total)


def label(trial, role, spans, wav_hash, shared_hash):
    script = trial.script
    voice, speaker, rate = VOICES[trial.voice]
    change = spans.contrasts[role]
    text = script.text(role)
    expected = "none" if role else script.expected
    onset, end = spans.shared
    row = dict(
        schema="nexa-synthetic-v1",
        suite=SUITE,
        split="tune",
        id=trial.key(role),
        paired_id=trial.key(1 - role),
        pair=trial.pair,
        role=ROLES[role],
        family=script.family,
        text=text,
        room="escritorio",
        expected=expected,
        focus_expected=script.expected,
        request=not role,
        action=bool(measure.expected_posts(expected)),
        named=measure.words(text)[:1] == ["nexa"],
        addressed=not role or script.family in ("negation", "reference", "cancel"),
        voice_index=trial.voice,
        voice=voice,
        speaker=speaker,
        length_scale=rate,
        voice_sha256=corpus.VOICE_HASHES[voice],
        voice_config_sha256=name_controls.CONFIG[voice],
        contrast_voice_index=trial.pieces()[1 + role][0] if change else None,
        profile=PROFILES[trial.profile],
        seed=trial.seed,
        pause_ms=script.gap_ms if change else 0,
        shared=spans.shared,
        shared_sha256=shared_hash,
        contrast=change,
        onset=min(onset, change[0]) if change else onset,
        end=max(end, change[1]) if change else end,
        samples=spans.samples,
        clipped=0,
        sha256=wav_hash,
    )
    measure.check_case(row["id"], row)
    return row
