"""WN4-V. Closed scripts and paired acoustic controls. No detector or model I/O."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import addressed_bank as ba15
import corpus
import experiment as exp
import fresh_wake as fw
import measure
import wake_sequence_pairs as wn2
import whisper_contrast_text as wla2
from experiment import require
from hybrid_run import encode, sha

PLAN = "604414f1547ef1f4b9ae0358358f05f3d7bfd6b4b22e408de647d63fe861f7ac"
FAMILIES = ("off", "on", "room_off", "room_on", "time", "state", "yellow", "forty")
ROLES = ("direct", "negated", "cancel", "quoted", "rival", "unnamed")
PROFILES = ("near", "room")
HZ, FRAME = 16_000, 1280
SAMPLES = 320 * FRAME
LOW, HIGH = 6400, 320_000
PEAK = 22_937
ECHOES = ((19, 0.30), (61, -0.16), (137, 0.09))


@dataclass(frozen=True)
class Case:
    """Held by the scorer only. No labels enter the streaming detector."""

    key: str
    voice: int
    profile: str
    family: str
    role: str
    addressed: bool
    onset: int
    end: int
    original_samples: int


@dataclass(frozen=True)
class Prompt:
    v: int
    f: int
    r: int
    left: str
    right: str

    @property
    def key(self):
        return sha(f"WN4-D/{self.v}/{self.f}/{self.r}".encode("ascii"))

    @property
    def pause(self):
        return (0, 0, 180, 420)[(self.v + self.f) % 4]

    @property
    def start(self):
        return 32_000 + (127 + 211 * self.v + 293 * self.f) % FRAME

    @property
    def text(self):
        return (" " if self.r == 5 else ", ").join((self.left, self.right))

    @property
    def parts(self):
        return (self.left, self.right) if self.pause else (self.text,)


def _exclusions():
    # Only public texts. Avoid the training-bank builders, whose exclusion
    # machinery would traverse unrelated evaluation inventories.
    base = [
        wla2.Example(s, 0, "near")
        for i, target in enumerate(wla2.DESTINATIONS)
        for s in wla2._group(i, target)
    ]
    variants = list(wn2._scripts(base))
    table = list(ba15._scripts())
    require((len(base), len(variants), len(table)) == (360, 180, 72), "wn4_lexicon")
    old = (
        *(e.line.text for e in base),
        *(s.text for s in variants),
        *(f"{a}, {b}" if a else b for _, _, a, b in table),
        *(p.text for p in fw._ITEMS),
        *(
            text
            for split in ("tune", "holdout", "guard")
            for text, _ in corpus.phrases(split)
        ),
    )
    return {tuple(measure.words(t)) for t in old}


def _scripts():
    doc = exp.LAB / "WAKE_ADDRESS_HELD.md"
    require(doc.resolve() == doc and doc.is_file(), "wn4_plan")
    raw = doc.read_bytes()
    require(sha(raw) == PLAN, "wn4_plan")
    entries = [
        tuple(c.strip() for c in s.split("|")[1:-1])
        for s in raw.decode().splitlines()
        if s.startswith("| ") and "·" in s
    ]
    require(tuple(row[0] for row in entries) == FAMILIES, "wn4_families")
    for _, request, negative, cancel, intro, rival in entries:
        left, right = request.split("·")
        body = f"{left} {right}"
        yield (
            ("Nexa", body),
            ("Nexa", negative),
            ("Nexa", f"{body}, {cancel}"),
            (f"{intro} Nexa", body),
            (rival, body),
            (left, right),
        )


def grid():
    excluded = _exclusions()
    scripts = tuple(_scripts())
    new = []
    cases = []
    for f, group in enumerate(scripts):
        require(len(group) == len(ROLES), "wn4_patterns")
        for r, (left, right) in enumerate(group):
            for v in range(4):
                prompt = Prompt(v, f, r, left, right)
                words = measure.words(prompt.text)
                require(
                    words == measure.words(left) + measure.words(right)
                    and (words[0] == "nexa") == (r < 3)
                    and words.count("nexa") == int(r < 4),
                    "wn4_address",
                )
                cases.append(prompt)
            new.append(tuple(words))
    require(
        len(new) == len(set(new)) == 48
        and len(excluded) == 763
        and excluded.isdisjoint(new)
        and len(cases) == len({c.key for c in cases}) == 192
        and sum(len(c.parts) for c in cases) == 288,
        "wn4_inventory",
    )
    return tuple(sorted(cases, key=lambda c: c.key)), dict(
        texts=48,
        normalized_sha256=sha(encode(new)),
        excluded=len(excluded),
        excluded_sha256=sha(encode(sorted(excluded))),
    )


def dry(c: Prompt, synth) -> bytes:
    """One rendering per voice and text. Preserve silence and both pause boundaries."""
    parts = []
    for text in c.parts:
        pcm = fw._source(synth, c.v, text, fw.VOICES[c.v][2])
        require(
            len(pcm) <= HIGH and 0.002 < float(np.abs(pcm).max()) <= 2, "wn4_source"
        )
        parts.append(pcm)
    signal = np.concatenate([*parts[:-1], np.zeros(c.pause * 16), parts[-1]])
    require(LOW <= len(signal) <= HIGH, "wn4_length")
    return np.rint(signal / np.abs(signal).max() * PEAK).astype("<i2").tobytes()


def signal(c: Prompt, raw: bytes, p: int) -> tuple[Case, bytes]:
    require(
        type(raw) is bytes
        and 2 * LOW <= len(raw) <= 2 * HIGH
        and len(raw) % 2 == 0
        and type(p) is int
        and p in (0, 1),
        "wn4_format",
    )
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    magnitude = np.abs(samples)
    active = np.flatnonzero(magnitude > 65)
    require(magnitude.max() == PEAK and active.size > 0, "wn4_activity")
    start = c.start
    stop = start + len(samples)
    onset = start + int(active[0])
    end = start + int(active[-1]) + 1
    tail = stop + 16 * ECHOES[-1][0]
    require(
        2 * HZ <= start <= onset < end <= stop < tail <= SAMPLES - 40_000,
        "wn4_bounds",
    )
    direct = samples / 32768 * (0.60, 0.18)[p]
    mixed = fw._noise([20261217, 4, c.v, c.f, p], SAMPLES, (0.00030, 0.00350)[p])
    require(mixed.shape == (SAMPLES,) and mixed.dtype == np.float64, "wn4_noise")
    mixed[start:stop] += direct
    for delay, gain in ECHOES if p else ():
        shift = 16 * delay
        mixed[start + shift : stop + shift] += gain * direct
    # No clipping, normalization or truncation, even for the final room tap.
    require(np.isfinite(mixed).all() and np.abs(mixed).max() < 0.95, "wn4_mix")
    pcm = np.rint(mixed * 32768).astype("<i2").tobytes()
    key = sha(f"WN4-V/{c.v}/{c.f}/{c.r}/{p}".encode("ascii"))
    case = Case(
        key,
        c.v,
        PROFILES[p],
        FAMILIES[c.f],
        ROLES[c.r],
        c.r < 3,
        onset,
        end,
        len(samples),
    )
    return case, pcm
