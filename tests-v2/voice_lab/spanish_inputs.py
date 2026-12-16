"""SC1-I. Bind the ordered SI1 speech cuts to the original synthetic S16LE."""

from __future__ import annotations

import hashlib
import os
import stat
import struct
from dataclasses import dataclass, field
from pathlib import Path

import experiment as exp
import solo_island as si
import solo_island_inputs as inputs
import solo_island_score as score
from corpus import FRAME, HZ
from experiment import Invalid, require

# groups[split].pins["segments.jsonl"] from the sealed SI1 report
# c5e5b0ab8c9a1103816624acf9603a0eaeac7f3f8990559c7369a9ce56b6457a.
SEGMENTS = {
    "tune": "d7bb44b48bce8c33f0291860d1f01bdde95708ef087049b2ae367aa873d1916f",
    "guard": "b63157cbb7dddb762e4445a2743fb956d55a1737e0176fba807e9c0522db009f",
    "holdout": "9223c521678477dbac09d4a7d132e91c771176423a5c9eeb2432a78e81d3aa2a",
}
HEADER = struct.Struct("<4sI4s4sIHHIIHH4sI")


@dataclass(frozen=True, slots=True)
class Cut:
    """Half-open sample boundaries within one waveform, before any rescaling."""

    start: int
    end: int
    pcm: bytes = field(repr=False)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _layout(cases, decisions, split):
    require(
        score._manifest(cases) == split
        and type(decisions) is dict
        and list(decisions) == list(cases),
        "sc1_grid",
    )
    for key, group in decisions.items():
        require(type(group) is list, "sc1_decisions")
        previous = 0
        for decision in group:
            cut = score._cut(decision, previous, cases[key]["samples"] // FRAME)
            previous = cut.decided
    # Use the same serialization sent to the SI1 decoder. Verify EVERY
    # interval before reading PCM, including those without a wake crossing.
    views = tuple(si.segments(cases, decisions))
    pin = _sha(b"".join(map(si.encoded, views)))
    require(pin == SEGMENTS[split], "sc1_segments")
    return views, pin


def _check_fd(fd, stamp):
    s = os.fstat(fd)
    require(
        stat.S_ISREG(s.st_mode)
        and s.st_nlink == 1
        and (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) == stamp,
        "sc1_changed_wave",
    )


def _pcm(directory, name, samples, pin, stamp):
    size = samples * 2
    require(
        type(samples) is int
        and samples > 0
        and samples % FRAME == 0
        and stamp[2] == size + HEADER.size < 8 * 2**20,
        "sc1_length",
    )
    # A single read from an identified regular file. Reject a short read,
    # even if the file at this pathname has since reverted to a valid WAV.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        _check_fd(fd, stamp)
        raw = os.read(fd, stamp[2] + 1)
        _check_fd(fd, stamp)
    finally:
        os.close(fd)
    require(len(raw) == stamp[2] and _sha(raw) == pin, "sc1_wave_digest")
    header = HEADER.pack(
        b"RIFF",
        size + 36,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        HZ,
        HZ * 2,
        2,
        16,
        b"data",
        size,
    )
    require(raw.startswith(header), "sc1_wave_format")
    return memoryview(raw)[HEADER.size :]


def _sequence(cuts):
    digest = hashlib.sha256()
    for key, group in cuts.items():
        clips = [
            dict(start=c.start, end=c.end, pcm_s16le_sha256=_sha(c.pcm)) for c in group
        ]
        digest.update(si.encoded(dict(id=key, clips=clips)))
    return digest.hexdigest()


def _slice(wave, item):
    a, b = item["start"], item["end"]
    require(
        type(a) is type(b) is int
        and 0 <= a < b <= len(wave) // 2
        and a % FRAME == b % FRAME == 0,
        "sc1_sample_bounds",
    )
    return Cut(a, b, bytes(wave[2 * a : 2 * b]))


def _extract(bank, cases, views, pins, stamps):
    require(exp.outside(bank) == bank, "sc1_bank")
    directory = os.open(bank, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    cuts = {}
    try:
        for (key, case), view in zip(cases.items(), views, strict=True):
            name = key + ".wav"
            path = bank / name
            require(
                path.parent == bank
                and path.name == name
                and key == case["id"] == view["id"]
                and case["sha256"] == view["sha256"] == pins[path],
                "sc1_wave_id",
            )
            wave = _pcm(directory, name, case["samples"], pins[path], stamps[path])
            cuts[key] = tuple(_slice(wave, item) for item in view["clips"])
    finally:
        os.close(directory)
    return cuts


def _load(root, split):
    require(type(split) is str and split in SEGMENTS, "sc1_split")
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and exp.outside(root) == root
        and root.is_dir(),
        "sc1_root",
    )
    # Span both the historical replay and the new WAV reads with the same
    # file identities. SI1 independently authenticates the inputs internally.
    pins, stamps, *_ = inputs._inventory(root, split)
    cases, _, decisions = inputs.load(root, split)
    views, segments = _layout(cases, decisions, split)
    bank = root / split
    cuts = _extract(bank, cases, views, pins, stamps)
    sequence = _sequence(cuts)
    require(
        inputs._check(pins) == stamps
        and set(bank.iterdir()) == {p for p in pins if p.parent == bank},
        "sc1_inputs_changed",
    )
    files = {p.relative_to(root).as_posix(): pins[p] for p in sorted(pins)}
    return (
        cases,
        cuts,
        dict(files=files, segments_sha256=segments, sequence_sha256=sequence),
    )


def load(root: Path, split: str) -> tuple[dict, dict[str, tuple[Cut, ...]], dict]:
    """No inference, name filtering or SI1 recognition output in this view."""
    try:
        return _load(root, split)
    except Invalid:
        raise
    except Exception:
        raise Invalid("sc1_input") from None
