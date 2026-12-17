"""BA14. Recheck the freshly computed activations against every BA1 frame."""

import json
import math
import os
import re
import stat

import ambient_contrast_cache as format_v1
import experiment as exp
import guard_pressure as original
import rebind_reads as binder
from causal_cover_cache import probability
from experiment import require
from hybrid_run import sha

BANKS = {"tune": 348, "guard": 576, "holdout": 280}
NATIVE = "rc51ba14n2"
SOURCE = "c302d2927e7d6410dd0bcbe1440191a4bc15232a"
BINARY = "d6847b5783454926637132f39177c250827e9e148d32fde810bca44921642fdd"
ASSETS = "a0e605d20c8678181c3c65813d453b68ba7de3740a716ff69d53f8d36b346639"
HEADER = ("executable.sha256", "commit", "inputs")
RUN = (".jsonl", ".jsonl.cache.json", ".time")


def read(folder, name, pin, limit=128 << 20):
    path = folder / name
    require(
        folder == exp.outside(folder)
        and path == path.resolve()
        and path.is_relative_to(folder)
        and path.is_file(),
        "regular_file",
    )
    info = path.stat()
    require(
        info.st_uid == os.getuid()
        and info.st_nlink == 1
        and stat.S_IMODE(info.st_mode) & 0o077 == 0
        and 0 < info.st_size <= limit,
        "file_access",
    )
    data = path.read_bytes()
    require(len(data) == info.st_size and sha(data) == pin, "file_identity")
    return data


def inventory(folder, digest, names, source, binary):
    """Authenticate the closed list first. Never take paths from a data file."""
    expected = [*names, *HEADER]
    raw = read(folder, "CHECKSUMS", digest, 16384).decode("ascii")
    require(len(set(expected)) == len(expected), "duplicate_file")
    lines = raw.split("\n")
    require(len(lines) == len(expected) + 1 and not lines.pop(), "seal_size")
    pins = {}
    for name, line in zip(expected, lines, strict=True):
        pin, suffix = line[:64], line[64:]
        require(
            re.fullmatch("[0-9a-f]{64}", pin) and suffix == "  " + name,
            "seal_entry",
        )
        pins[name] = pin
    require(
        pins["inputs"] == ASSETS
        and pins["commit"] == sha((source + "\n").encode())
        and pins["executable.sha256"] == sha((binary + "\n").encode()),
        "producer",
    )
    for name, pin in pins.items():
        read(folder, name, pin)
    return pins


def native_files():
    for split in BANKS:
        for ext in RUN:
            yield f"native-{split}{ext}"
        yield f"{split}.json"


def _archive(root, name, digest):
    saved = json.loads(read(root, name, digest), object_pairs_hook=original.unique)
    return format_v1.authenticated(saved, digest)


def compare(old, new, size):
    changed = format_v1._adapters(old["key"], new["key"])
    require(len(old["waves"]) == len(new["waves"]) == size, "wave_count")
    keys = set()
    times = [[], []]
    differences = 0
    for a, b in zip(old["waves"], new["waves"], strict=True):
        signal = a["signal"]
        require(
            a.keys() == b.keys() == {"signal", "scores"}
            and binder.same(signal, b["signal"])
            and signal["id"] not in keys
            and len(signal["frames"]) == len(a["scores"]) == len(b["scores"]) > 0,
            "wave_identity",
        )
        keys.add(signal["id"])
        for x, y in zip(a["scores"], b["scores"], strict=True):
            require(x.keys() == y.keys() == format_v1.history.SCORES, "score_fields")
            for key in format_v1.SCORES:
                probability(x[key])
                require(type(y[key]) is int and x[key] == y[key], "different_score")
            for i, row in enumerate((x, y)):
                times[i].append(format_v1._ms(row["native_wake_ms"]))
            differences += x["native_wake_ms"] != y["native_wake_ms"]
    return dict(
        waves=size,
        frames=len(times[0]),
        scores_identical=True,
        changed_adapters=changed,
        changed_native_times=differences,
        native_time_ms=[math.fsum(t) for t in times],
    )


def proof(root, seal):
    folder = root / NATIVE
    pins = inventory(folder, seal, native_files(), SOURCE, BINARY)
    require(
        [exp.digest(exp.ROOT / p) for p in binder.ADAPTERS] == format_v1.NEW_ADAPTERS,
        "adapter_source",
    )
    results = {}
    for split, size in BANKS.items():
        prior, fresh = original.CACHES[split], pins[f"{split}.json"]
        old = _archive(root, f"rc24b-cache-{split}/inference.json", prior)
        new = _archive(folder, f"{split}.json", fresh)
        require(
            old["key"]["manifest"]
            == exp.digest(root / split / "manifest.jsonl")
            == binder.BANKS[split],
            "bank_identity",
        )
        results[split] = dict(
            previous=prior,
            current=fresh,
            **compare(old, new, size),
        )
    require(
        inventory(folder, seal, native_files(), SOURCE, BINARY) == pins, "input_change"
    )
    return pins, results
