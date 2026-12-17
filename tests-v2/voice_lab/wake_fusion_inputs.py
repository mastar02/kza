"""WN14-I. Join sealed Turbo and character matrices at the same synthetic crop."""

from pathlib import Path

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_encoder_fit as turbo
import wake_encoder_votes as votes
import wake_events_run as events
import wake_literal_run as literal
import wake_posterior_fit as ctc

PLAN = "999afcc2bc5c6acccb12e2c93c8b841881b6f5c45121b1b3eac533f39e609c02"
PROTOCOL = "07ad2af96e47dad186fe47cc6db8d5da71d4528c120d7a81518905bbb7c0ec51"
ORIGIN = "163d17d3ed9c7b949cb084d157b136c8259ae1674a198bab73413237a6da5936"
TRANSFER = (
    "f65a894dd6334bd6be07d0ae87f29df47a2df0a3aa6de9358ea2979e9bff27d7",
    "33f39ab07ed71a26526b2cdf669b75ebb5a982242eef81df36041763f809ac75",
)


def _origin():
    return dict(
        wn12=sha(encode(events.source())),
        wn6=sha(encode(ctc.source())),
        wn9=sha(encode(literal.cache.source())),
        wn9_run=exp.digest(exp.LAB / "wake_literal_run.py"),
        producers=[turbo.CACHED_BY, ctc.CACHED_BY, literal.CACHED_BY],
        fit=[list(events.TRAIN), list(literal.TRAIN)],
        transfer=[list(events.TRANSFER), list(TRANSFER)],
    )


def source():
    upstream = _origin()
    require(
        exp.digest(exp.LAB / "WAKE_FUSION.md") == PLAN
        and exp.digest(exp.LAB / "WAKE_FUSION_INPUTS.md") == PROTOCOL
        and sha(encode(upstream)) == ORIGIN
        and events.fit.wn8 is turbo
        and turbo.front is literal.cache.front is ctc.cache
        and literal.cache.votes is votes
        and events.old.TRANSFER == literal.cache.AGENDA,
        "wn14i_source",
    )
    return dict(
        plan=PLAN,
        protocol=PROTOCOL,
        upstream=upstream,
        inputs=exp.digest(Path(__file__)),
    )


def _receipts(root, purpose):
    require(purpose in ("fit", "transfer"), "wn14i_purpose")
    store.private(root, folder=True)
    fit = purpose == "fit"
    for i in (1, 2):
        a = turbo.cache._folder(root, purpose, i)
        b = root / ctc.cache.BINS[i - 1] if fit else literal.cache._folder(root, i)
        store.private(a, folder=True)
        store.private(b, folder=True)
        yield (
            (a / turbo.cache.REPORT, (events.TRAIN if fit else events.TRANSFER)[i - 1]),
            (
                b / (ctc.cache.REPORT if fit else literal.cache.INDEX),
                (literal.TRAIN if fit else TRANSFER)[i - 1],
            ),
        )


def unchanged(root, purpose):
    """Recheck both signed-off indexes of both readers after the caller's work."""
    for receipts in _receipts(root, purpose):
        for path, pin in receipts:
            store.locked(path, pin)


def _frames(receipt, seal):
    row = store.record(store.locked(*receipt), "wn14i_index")
    require(
        type(row) is dict
        and type(row.get("frames")) is list
        and row.get("semantic_sha256") == seal == sha(encode(row["frames"])),
        "wn14i_seal",
    )
    return row["frames"]


def _records(root, purpose, i, sa, sb):
    # Both original readers have already checked the files and both directions.
    # The fit adapters discard the interleaved slots. Recover them from the
    # selected indexes, never by sorting hashes or pairing equally sized clips.
    receipts = list(_receipts(root, purpose))[i - 1]
    left = _frames(receipts[0], sa)
    blocks = _frames(receipts[1], sb)
    right = []
    for block in blocks:
        require(
            type(block) is list and len(block) == 3 and type(block[2]) is list,
            "wn14i_block",
        )
        right.extend(block[2])
    require(len(left) == len(right) == votes.inputs.COUNTS[purpose], "wn14i_count")
    records = []
    for a, b in zip(left, right, strict=True):
        require(
            type(a) is type(b) is list and len(a) == len(b) == 5,
            "wn14i_record",
        )
        part, index, key, steps, digest = a
        require(
            type(part) is str
            and type(index) is int
            and index >= 0
            and type(steps) is int
            and 8 <= steps <= 412
            and steps % 4 == 0
            and type(key) is str
            and encode(b[:4]) == encode([part, index, key, steps - 1]),
            "wn14i_coordinate",
        )
        records.append((part, index, key, steps, digest, b[4]))
    return records, dict(turbo=sa, ctc=sb, paired=sha(encode(records)))


def _readonly(x):
    # The loaders own fresh C arrays or immutable bytes. Retain their storage
    # behind a read-only buffer, not another multi-gigabyte copy.
    return np.frombuffer(memoryview(x).toreadonly(), dtype="<f4").reshape(x.shape)


def _pair(row, a, b):
    _, _, _, steps, turbo_pin, ctc_pin = row
    turbo.model._window(a)
    ctc.cache._prob(b, steps - 1)
    require(a.dtype == np.dtype("<f4") and len(a) == steps, "wn14i_length")
    with np.errstate(over="ignore"):
        half = a.astype("<f2")
    require(
        np.array_equal(half, a) and sha(half) == turbo_pin and sha(b) == ctc_pin,
        "wn14i_matrix",
    )
    return _readonly(a), _readonly(b)


def _split(split):
    inv = split.inventory
    require(
        type(split.windows) is type(split.exposures) is set
        and sha(encode(inv)) == ctc.cache.INVENTORY
        and inv["exposure_sha256"] == sha(encode(sorted(split.exposures)))
        and inv["windows_sha256"] == sha(encode(sorted(split.windows)))
        and len(split.held) == len(split.diagnostics),
        "wn14i_inventory",
    )
    metadata = []
    for (x, label), (src, role, actual, feature) in zip(
        split.held, split.diagnostics, strict=True
    ):
        require(x is feature and label == actual, "wn14i_identity")
        metadata.append((src, role, actual))
    require(sha(encode(metadata)) == events.fit.DIAGNOSTICS, "wn14i_diagnostics")


def training(root, i):
    """Return a WN5 Split of ((Turbo, CTC), direction) rows and three seals."""
    require(type(i) is int and i in (1, 2), "wn14i_replica")
    source()
    # Finish loading the smaller branch (including its second copy) first.
    b, sb = ctc._inputs(root, literal.TRAIN, i)
    a, sa = turbo._inputs(root, events.TRAIN, i)
    _split(a)
    _split(b)
    rows, seals = _records(root, "fit", i, sa, sb)
    pairs = []
    counts = dict(train=0, held=0)
    windows = {k: set() for k in counts}
    for row in rows:
        part, index, key = row[:3]
        require(
            part in counts
            and index == counts[part]
            and index < len(getattr(a, part))
            and index < len(getattr(b, part)),
            "wn14i_offset",
        )
        x, y = getattr(a, part)[index]
        z, label = getattr(b, part)[index]
        require(type(y) is type(label) is str and y == label, "wn14i_label")
        pairs.append(_pair(row, x, z))
        counts[part] += 1
        windows[part].add(key)
    require(
        all(counts[k] == len(getattr(a, k)) == len(getattr(b, k)) for k in counts)
        and windows["train"].isdisjoint(windows["held"])
        and windows["train"] | windows["held"] == a.windows,
        "wn14i_partition",
    )
    split = ctc.cache._bind(a, (r[:4] for r in rows), pairs)
    events.fit._targets(split)
    unchanged(root, "fit")
    return split, seals


def _slots(bank):
    votes._population(bank)
    require(sha(encode(bank.inventory())) == literal.cache.AGENDA, "wn14i_transfer")
    return [(part, idx, key, len(clip) // 320) for part, idx, key, clip in bank.slots]


def transfer(root, i):
    """Return the full WN8 population, paired closed windows and three seals."""
    require(type(i) is int and i in (1, 2), "wn14i_replica")
    source()
    first, b, sb = literal.cache.verified(root, TRANSFER, literal.CACHED_BY, replica=i)
    slots = _slots(first)
    del first
    bank, a, sa = turbo.cache.verified(
        root, "transfer", events.old.TRANSFER, events.TRANSFER, turbo.CACHED_BY, keep=i
    )
    rows, seals = _records(root, "transfer", i, sa, sb)
    require(
        slots == _slots(bank) == [r[:4] for r in rows]
        and len(rows) == len(a) == len(b),
        "wn14i_slots",
    )
    values = [_pair(*triple) for triple in zip(rows, a, b, strict=True)]
    unchanged(root, "transfer")
    return bank, values, seals
