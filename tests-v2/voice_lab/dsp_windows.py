"""HF211-B. Reconstruct the offered HF208 intervals from the two HF204 copies.

The caller authenticates both receipts and their decisions. Preserve the
producer's positional traversal even when the JSON objects have sorted keys.
Only the returned CT2 catalog is deduplicated, never the checks on each view.
"""

from pathlib import Path

import numpy as np

from corpus import FRAME
import ct2_reads
from experiment import require
from hybrid_run import sha
import profile_stage as stage
import voice_design_bank as vd

FOLDER = "hf204-dsp"
ORDERS = ("forward", "reverse")
SOURCES = ("native", "bed", "fan")
ARMS = ("raw", "web1", "web2", "sp12", "sp24")
VIEWS = ("raw", "web1", "sp12")
POLICIES = ("web1", "sp12", "both")
_LINES = (0, 1, 2, 3, 7, 8, 12, 13, 14, 20, 24, 28)
SLOTS = tuple(80 * v + 2 * i + p for v in range(3) for i in _LINES for p in (0, 1))
_MARKS = {"samples", "onset", "end", "active_onset", "active_end"}
_ENTRY = _MARKS | {"id", "slot", "history", "mode", "sha256", "pcm_sha256"}
_REASONS = frozenset(
    "present blocked aux_blocked missing multiple secondary not_solo shadow cut "
    "tail length unpaired disjoint start_gap end_gap union_length offer".split()
)


def _fields(obj, keys):
    return (
        type(obj) is dict
        and obj.keys() == set(keys)
        and all(type(k) is str for k in obj)
    )


def _sources(row, entries, position):
    slot, source = row["slot"], row["source"]
    signals = {}
    for j, arm in enumerate(ARMS, position * len(ARMS)):
        m = entries[j]
        alias = f"blind-hf204-{j:04d}"
        require(
            _fields(m, _ENTRY)
            and type(m["slot"]) is type(m["history"]) is int
            and m["slot"] == slot
            and m["history"] == 30
            and type(m["id"]) is type(m["mode"]) is str
            and m["id"] == alias
            and m["mode"] == f"{source}_{arm}"
            and all(type(m[k]) is int and m[k] == row["marks"][k] for k in _MARKS),
            "hf211b_entry",
        )
        wave, raw = vd._pin(m["sha256"]), vd._pin(m["pcm_sha256"])
        if arm in VIEWS:
            require(vd._pin(row["waves"][arm]) == wave, "hf211b_link")
            signals[arm] = (alias, wave, raw)
    return tuple(signals[arm] for arm in VIEWS)


def _offers(row):
    offers = []
    selected = set()
    for policy in POLICIES:
        choice = row["choices"][policy]
        require(
            _fields(choice, {"start", "end", "reason"})
            and type(choice["reason"]) is str
            and choice["reason"] in _REASONS,
            "hf211b_choice",
        )
        start, end = choice["start"], choice["end"]
        if choice["reason"] != "offer":
            require(start is end is None, "hf211b_absent")
            continue
        require(
            type(start) is type(end) is int
            and 0 <= start < end <= row["marks"]["samples"]
            and start % FRAME == end % (FRAME // 2) == 0
            and 17_920 <= end - start <= 64_000,
            "hf211b_span",
        )
        selected.add(policy)
        parts = row["views"].get(policy)
        require(_fields(parts, VIEWS), "hf211b_views")
        keys = []
        for arm in VIEWS:
            part = parts[arm]
            require(
                _fields(part, {"start", "end", "key", "closed"})
                and type(part["start"]) is type(part["end"]) is int
                and (part["start"], part["end"]) == (start, end)
                and part["closed"] is None,
                "hf211b_part",
            )
            keys.append(vd._pin(part["key"]))
        offers.append((start, end, keys))
    require(_fields(row["views"], selected), "hf211b_views")
    return offers


def _schedule(rows, entries):
    require(
        type(rows) is type(entries) is list
        and len(rows) == len(SLOTS) * len(SOURCES) == 216
        and len(entries) == len(rows) * len(ARMS) == 1080,
        "hf211b_grid",
    )
    jobs = []
    for pos, row in enumerate(rows):
        slot, source = SLOTS[pos // len(SOURCES)], SOURCES[pos % len(SOURCES)]
        require(
            _fields(row, {"slot", "source", "marks", "choices", "views", "waves"})
            and type(row["slot"]) is int
            and row["slot"] == slot
            and type(row["source"]) is str
            and row["source"] == source
            and _fields(row["waves"], VIEWS)
            and _fields(row["choices"], POLICIES)
            and type(row["views"]) is dict,
            "hf211b_row",
        )
        m = row["marks"]
        require(
            _fields(m, _MARKS)
            and all(type(n) is int for n in m.values())
            and m["samples"] % FRAME == 0
            and m["onset"] - 30 * FRAME in (0, 320, 640, 960)
            and m["onset"]
            <= m["active_onset"]
            < m["active_end"]
            <= m["end"]
            <= m["samples"]
            and m == rows[pos - pos % len(SOURCES)]["marks"],
            "hf211b_marks",
        )
        signals = _sources(row, entries, pos)
        offers = _offers(row)
        if offers:
            jobs.append((m["samples"], signals, offers))
    return jobs


def _wave(folder, samples, alias, wave_pin, pcm_pin):
    # The reverse traversal reverses the manifest, not the aliases or the PCM.
    a, b = (
        stage.locked(folder / order / (alias + ".wav"), wave_pin) for order in ORDERS
    )
    data = a[44:]
    require(
        a == b
        and len(data) == 2 * samples
        and sha(data) == pcm_pin
        and vd.to_wave(data) == a,
        "hf211b_wave",
    )
    return np.frombuffer(data, dtype="<i2")


def rebuild(root: Path, rows, entries):
    """Return immutable mono f32le views keyed by their exact byte digests."""
    jobs = _schedule(rows, entries)
    require(isinstance(root, Path), "hf211b_root")
    folder = root / FOLDER
    for path in (root, folder, *(folder / order for order in ORDERS)):
        stage.private(path, folder=True)
    pcm = {}
    for samples, signals, offers in jobs:
        waves = [_wave(folder, samples, *signal) for signal in signals]
        for start, end, keys in offers:
            for key, codes in zip(keys, waves, strict=True):
                # Independent of HF208's vd._decode. Quantizing an alleged
                # float view back to S16 would miss sub-LSB substitutions.
                raw = (
                    (codes[start:end].astype("<f4") / np.float32(32768))
                    .astype("<f4", copy=False)
                    .tobytes()
                )
                x = pcm.setdefault(key, np.frombuffer(raw, dtype="<f4"))
                require(x.base == raw, "hf211b_reuse")
                ct2_reads._signal(key, x)
    return pcm
