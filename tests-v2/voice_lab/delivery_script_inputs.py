"""FT70-I. In-memory scripted transcription doubles for synthetic FJ2.

All three PCM identities use the first recorded read and its original f32
statistics. In the reference arm only, a complete delivery gets its script
text instead, including on controls. Repetition is scripted, never a measured
retry. No waveform, permission, tail or route is part of the response book.
"""

from pathlib import Path

import activity_pcm
import delivery_echo as echo
import delivery_echo_tables as tables
import delivery_signal_runs as runs
import delivery_signals as signals
from experiment import require
from hybrid_run import encode, sha
from journey_identity import digest
import journey_run as journey

ARMS = ("recorded", "reference")
_PADDING = {"native": 0, "left160": 2560, "left320": 5120}
PROFILES = tuple(_PADDING)


def _identities(entry, samples, views):
    """Bind every F32LE prefix and suffix before discarding the PCM."""
    native = views["native"]
    require(
        samples == entry["end"] - entry["begin"] == native.size
        and sha(native) == entry["key"],
        "ft70i_native",
    )
    result = {}
    for profile, pad in _PADDING.items():
        pcm = views[profile]
        # Exact S16/32768, immutable bytes, one contiguous channel and no -0.
        activity_pcm._units(pcm, publication=False)
        require(
            pcm.size == samples + pad
            and pcm.base.startswith(bytes(4 * pad))
            and pcm.base.endswith(native.base),
            "ft70i_padding",
        )
        pin = sha(pcm)
        require(pin not in result, "ft70i_alias")
        result[pin] = dict(samples=pcm.size, profile=profile)
    return result


def _pack(case, entry, item, views):
    ids = _identities(entry, item["samples"], views)
    first = item["reads"][0]
    reference = case["text"] if entry["complete"] is True else first["text"]
    return {
        arm: {
            pin: dict(id=case["id"], **fields, read=dict(first, text=text))
            for pin, fields in ids.items()
        }
        for arm, text in (("recorded", first["text"]), ("reference", reference))
    }


def _packet(key, packet):
    require(type(packet) is dict and len(packet) == len(PROFILES), "ft70i_packet")
    native = next(iter(packet.values()))
    n, first = native["samples"], native["read"]
    require(
        type(n) is int
        and 0 < n <= 112000
        and n % 1280 == 0
        and type(first) is dict
        and first == echo._read(first),
        "ft70i_read",
    )
    for (pin, row), (profile, pad) in zip(
        packet.items(), _PADDING.items(), strict=True
    ):
        require(
            digest(pin)
            and type(row) is dict
            and row.keys() == {"id", "samples", "profile", "read"}
            and row["id"] == key
            and row["profile"] == profile
            and type(row["samples"]) is int
            and row["samples"] == n + pad
            and type(row["read"]) is dict
            and encode(row["read"]) == encode(first),
            "ft70i_profile",
        )
    return n, first


def _check(books):
    require(
        type(books) is dict
        and books.keys() == set(ARMS)
        and all(type(book) is dict and len(book) == 312 for book in books.values())
        and list(books["recorded"]) == list(books["reference"]),
        "ft70i_books",
    )
    seen = set()
    for k, recorded in books["recorded"].items():
        reference = books["reference"][k]
        n, original = _packet(k, recorded)
        m, replacement = _packet(k, reference)
        require(
            type(k) is str
            and runs.probe._ID.fullmatch(k)
            and seen.isdisjoint(recorded)
            and list(recorded) == list(reference)
            and n == m
            and encode(dict(original, text=replacement["text"])) == encode(replacement),
            "ft70i_pair",
        )
        seen.update(recorded)


def load(root: Path):
    """Return the untouched FT64 inventory followed by both ordered books."""
    with journey._evidence():
        data = signals.load(root)
        runs._waves(data)
        cases, ledger, baseline, items, views = data
        _, delivered = tables._inventory(cases, ledger, baseline, items)
        require(list(views) == delivered, "ft70i_schedule")
        books = {arm: {} for arm in ARMS}
        for k in delivered:
            packets = _pack(cases[k], ledger[k], items[k], views[k])
            for arm in ARMS:
                books[arm][k] = packets[arm]
        _check(books)
        return cases, ledger, baseline, items, books


def batch(books, arm, keys):
    """Flatten 1..80 distinct delivered case IDs in the caller's order.

    The caller authenticates the source books before reuse. Return fresh rows
    and read dicts so modifications to a batch cannot affect any other block.
    """
    with journey._evidence():
        require(
            type(arm) is str
            and arm in ARMS
            and type(keys) in (list, tuple)
            and 1 <= len(keys) <= 80
            and all(type(k) is str for k in keys)
            and len(set(keys)) == len(keys),
            "ft70i_block",
        )
        _check(books)
        book = books[arm]
        require(all(k in book for k in keys), "ft70i_unknown")
        return {
            pin: dict(row, read=row["read"].copy())
            for k in keys
            for pin, row in book[k].items()
        }
