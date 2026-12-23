"""HX926. Rebuild the ordered HX904 representatives in either WT102 or HX904.

The caller seals the synthetic BA1 bank and authenticates every occurrence,
including duplicates not in this table. Only representatives are reopened.
Like FJ1, this expects canonical RIFF files in a stable, private source tree.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import struct

import numpy as np

from experiment import Invalid, require

_FRAME = 1280
_LIMIT = 1 << 20
_GRID = {"tune": (3, 58, 2), "guard": (3, 48, 4), "holdout": (2, 35, 4)}


def _digest(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def _split(key):
    match = type(key) is str and re.fullmatch(
        r"(tune|guard|holdout)-([0-9])-([0-9]{3})-([0-9])", key
    )
    require(match, "hx926_id")
    split, voice, item, profile = match.groups()
    voices, items, profiles = _GRID[split]
    require(
        int(voice) < voices and int(item) < items and int(profile) < profiles,
        "hx926_id",
    )
    return split


def _plan(rows, pin):
    require(type(rows) is list and 2 <= len(rows) <= 4608, "hx926_count")
    require(_digest(pin), "hx926_pin")
    by_wave, seen = {}, set()
    for row in rows:
        require(type(row) is list and len(row) == 6, "hx926_row")
        key, wave, wav, n, start, end = row
        split = _split(wave)
        require(_digest(key) and _digest(wav) and key not in seen, "hx926_digest")
        seen.add(key)
        require(
            type(n) is type(start) is type(end) is int
            and 0 <= start < end <= n
            and 44 + 2 * n <= _LIMIT
            and n % _FRAME == start % _FRAME == end % (_FRAME // 2) == 0
            and end - start <= 112000,
            "hx926_range",
        )
        source, size, cuts = by_wave.setdefault((split, wave), (wav, n, []))
        require(source == wav and size == n, "hx926_wave")
        cuts.append((key, start, end))
    # Match hybrid_run.encode, including the terminal LF, in both checkouts.
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(sha256((encoded + "\n").encode()).hexdigest() == pin, "hx926_pin")
    return by_wave


def _stamp(info):
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "hx926_file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _bind(path):
    try:
        parent = path.parent.resolve(strict=True)
    except (RuntimeError, ValueError):  # Symlink loop or invalid path.
        raise Invalid("hx926_path") from None
    require(parent == path.parent, "hx926_path")
    return _stamp(path.lstat())


def _verified_bytes(path, before, pin, error):
    size = before[2]
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as f:
        require(_stamp(os.fstat(f.fileno())) == before, "hx926_changed")
        raw = f.read(size + 1)
        require(_stamp(os.fstat(f.fileno())) == before, "hx926_changed")
    require(len(raw) == size and sha256(raw).hexdigest() == pin, error)
    return raw


def _wave(path, pin, n):
    before = _bind(path)
    size = 44 + 2 * n
    require(before[2] == size, "hx926_size")
    raw = _verified_bytes(path, before, pin, "hx926_wav")
    header = struct.pack(
        "<4sI8sIHHIIHH4sI",
        b"RIFF",
        size - 8,
        b"WAVEfmt ",
        16,
        1,
        1,
        16000,
        32000,
        2,
        16,
        b"data",
        n * 2,
    )
    require(raw[:44] == header, "hx926_header")
    return before, raw[44:]


def _cut(pcm, key, start, end):
    part = pcm[2 * start : 2 * end]
    # Only frame-aligned starts are searched by the native harness.
    require(
        sum(pcm.startswith(part, j) for j in range(0, len(pcm), 2 * _FRAME)) == 1,
        "hx926_ambiguous",
    )
    values = np.frombuffer(part, dtype="<i2").astype("<f4")
    values /= 32768
    raw = values.tobytes()
    require(sha256(raw).hexdigest() == key, "hx926_pcm")
    return np.frombuffer(raw, dtype="<f4")


def load(root: Path, rows: list, pin: str) -> dict:
    """Verify the complete schedule before I/O and return immutable cuts in its order."""
    plan = _plan(rows, pin)
    require(isinstance(root, Path) and root.is_absolute(), "hx926_root")
    result = dict.fromkeys(row[0] for row in rows)
    stamps = {}
    try:
        for (split, wave), (wav, n, cuts) in plan.items():
            path = root / split / f"{wave}.wav"
            before, pcm = _wave(path, wav, n)
            stamps[path] = before, wav
            for key, start, end in cuts:
                result[key] = _cut(pcm, key, start, end)
        # On some filesystems two writes can share a timestamp. A matching
        # stat alone cannot prove that earlier waves still have the pinned bytes.
        for path, (before, wav) in stamps.items():
            require(_bind(path) == before, "hx926_changed")
            _verified_bytes(path, before, wav, "hx926_changed")
        require(all(_bind(p) == s for p, (s, _) in stamps.items()), "hx926_changed")
    except OSError:
        raise Invalid("hx926_source") from None
    require(_plan(rows, pin) == plan, "hx926_changed")
    return result
