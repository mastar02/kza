"""WN14-I. Synthetic receipt and matrix doubles. No engine, audio or cache files."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid, require
from hybrid_run import encode, sha
import test_wake_encoder_votes as vote_fixtures
import test_wake_events_fit as fit_fixtures
import wake_fusion_inputs as fusion

targets = fit_fixtures.targets
transfer_bank = vote_fixtures.sample
ROOT = Path("/synthetic-wn14")


def test_upstream_and_both_purposes_are_frozen(monkeypatch):
    source = fusion.source()
    assert source["upstream"]["fit"] == [fusion.events.TRAIN, fusion.literal.TRAIN]
    assert source["upstream"]["transfer"] == [
        fusion.events.TRANSFER,
        list(fusion.TRANSFER),
    ]
    assert sha(encode(source["upstream"])) == fusion.ORIGIN
    monkeypatch.setattr(fusion, "TRANSFER", fusion.TRANSFER[::-1])
    with pytest.raises(Invalid, match="wn14i_source"):
        fusion.source()


@pytest.mark.parametrize("i", [0, 3, False, True, 1.0, "1"])
def test_invalid_replica_fails_before_io(i):
    for run in (fusion.training, fusion.transfer):
        with pytest.raises(Invalid, match="wn14i_replica"):
            run(ROOT, i)
    with pytest.raises(Invalid, match="wn14i_purpose"):
        fusion.unchanged(ROOT, "other")


def _posterior(x):
    y = np.zeros((len(x) - 1, 41), dtype="<f4")
    y[:, int(x[0, 0]) % 41] = 1.0
    return y


def _indexes(monkeypatch, purpose, slots, x, y):
    # Independent row reconstruction, including the original interleaving.
    rows = [
        [
            part,
            i,
            key,
            len(clip) // 320,
            sha(a.astype("<f2").tobytes()),
            sha(b.tobytes()),
        ]
        for (part, i, key, clip), a, b in zip(slots, x, y, strict=True)
    ]
    left = [r[:5] for r in rows]
    if purpose == "fit":
        _, right = fusion.ctc.cache._format(slots, y)
        a_pins, b_pins = fusion.events.TRAIN, fusion.literal.TRAIN
    else:
        _, right = fusion.literal.cache._blocks(slots, y)
        a_pins, b_pins = fusion.events.TRANSFER, fusion.TRANSFER
    seals = dict(
        turbo=sha(encode(left)), ctc=sha(encode(right)), paired=sha(encode(rows))
    )
    files = {}
    seen = []
    for i in (1, 2):
        a = ROOT / f"wn8-{purpose}-enc{i}"
        b = ROOT / (f"wn6-cache{i}" if purpose == "fit" else f"wn9-ctc{i}")
        files[a / "index.json"] = (a_pins[i - 1], left)
        files[b / "index.json"] = (b_pins[i - 1], right)

    def locked(path, pin):
        frozen, rows = files[path]
        require(frozen == pin, "bad_test_receipt")
        seen.append(path)
        return encode(dict(frames=rows, semantic_sha256=sha(encode(rows))))

    def private(path, *, folder):
        assert folder and (path == ROOT or path / "index.json" in files)

    monkeypatch.setattr(fusion.store, "private", private)
    monkeypatch.setattr(fusion.store, "locked", locked)
    return NS(seals=seals, files=files, seen=seen, left=left, right=right)


def _fake_split(slots, train, held, diagnostics):
    windows = {pin for _, _, pin, _ in slots}
    inv = dict(
        exposure_sha256=sha(encode(["wave"])),
        windows_sha256=sha(encode(sorted(windows))),
    )
    return fusion.turbo.base.data.Split(
        train, held, diagnostics, inv, {"wave"}, windows
    )


def _marker(slot):
    clip, pin, a, _ = vote_fixtures._fixture(slot, 2)
    return pin, clip, a, _posterior(a)


def test_full_fit_interleaving_identity_and_wn12_labels(monkeypatch, targets):
    train, held, meta = targets
    labels = {(1, 4, 8): "on", (1, 5, 8): "off"}
    split_rows = [[(None, labels.get(y, "reject")) for y in ys] for ys in (train, held)]
    markers = [_marker(i) for i in range(1, 7)]
    slots, x, y = [], [], []
    for i in range(len(train)):
        for j, part in enumerate(("train", "held")):
            if i >= len(split_rows[j]):
                continue
            key, clip, a, b = markers[3 * j + i % 3]
            slots.append((part, i, key, clip))
            x.append(a)
            y.append(b)
    indexes = _indexes(monkeypatch, "fit", slots, x, y)
    split = _fake_split(slots, *split_rows, [(*r, "held") for r in meta])
    bank = fusion.votes.inputs.Population(split, slots)
    monkeypatch.setattr(fusion.ctc.cache, "INVENTORY", sha(encode(split.inventory)))
    monkeypatch.setattr(fusion.turbo, "AGENDA", sha(encode(bank.inventory())))
    calls = []

    def ctc(root, pins, producer, *, replica):
        assert (root, pins, producer) == (
            ROOT,
            tuple(fusion.literal.TRAIN),
            fusion.ctc.CACHED_BY,
        )
        calls.append(("ctc", replica))
        return fusion.ctc.cache._bind(split, slots, y), indexes.seals["ctc"]

    def encoder(root, purpose, agenda, pins, producer, *, keep):
        assert (root, purpose, agenda, pins, producer) == (
            ROOT,
            "fit",
            fusion.turbo.AGENDA,
            tuple(fusion.events.TRAIN),
            fusion.turbo.CACHED_BY,
        )
        calls.append(("turbo", keep))
        return bank, x, indexes.seals["turbo"]

    monkeypatch.setattr(fusion.ctc.cache, "verified", ctc)
    monkeypatch.setattr(fusion.turbo.cache, "verified", encoder)
    for i in (1, 2):
        out, seals = fusion.training(ROOT, i)
        assert seals == indexes.seals
        assert indexes.seen[-4:] == list(indexes.files)
        assert out.inventory is split.inventory
        assert all(
            d[-1] is item[0] for d, item in zip(out.diagnostics, out.held, strict=True)
        )
        for rows, expected in zip(
            fusion.events.fit._targets(out), (train, held), strict=True
        ):
            assert [r[1] for r in rows] == expected
        for (part, offset, _, _), a, b in zip(slots, x, y, strict=True):
            pair, label = getattr(out, part)[offset]
            assert label == getattr(split, part)[offset][1]
            assert np.shares_memory(a, pair[0]) and np.shares_memory(b, pair[1])
            assert all(not v.flags.writeable for v in pair)
    assert calls == [("ctc", 1), ("turbo", 1), ("ctc", 2), ("turbo", 2)]


def test_full_transfer_preserves_absences_and_order(monkeypatch, transfer_bank):
    bank, x, seal, _ = transfer_bank
    y = [_posterior(a) for a in x]
    indexes = _indexes(monkeypatch, "transfer", bank.slots, x, y)
    assert indexes.seals["turbo"] == seal
    agenda = sha(encode(bank.inventory()))
    monkeypatch.setattr(fusion.literal.cache, "AGENDA", agenda)
    monkeypatch.setattr(fusion.events.old, "TRANSFER", agenda)
    calls = []

    def ctc(root, pins, producer, *, replica):
        assert (root, pins, producer) == (
            ROOT,
            fusion.TRANSFER,
            fusion.literal.CACHED_BY,
        )
        calls.append(("ctc", replica))
        return bank, y, indexes.seals["ctc"]

    def encoder(root, purpose, digest, pins, producer, *, keep):
        assert (root, purpose, digest, pins, producer) == (
            ROOT,
            "transfer",
            agenda,
            fusion.events.TRANSFER,
            fusion.turbo.CACHED_BY,
        )
        calls.append(("turbo", keep))
        return bank, x, seal

    monkeypatch.setattr(fusion.literal.cache, "verified", ctc)
    monkeypatch.setattr(fusion.turbo.cache, "verified", encoder)
    for i in (1, 2):
        out, pairs, seals = fusion.transfer(ROOT, i)
        assert out is bank and seals == indexes.seals
        assert len(pairs) == len(out.slots) == 2567
        assert (
            sum(len(rows) for rows in out.before.values()) + len(out.journey_rows)
            == 2740
        )
        assert indexes.seen[-4:] == list(indexes.files)
        for (a, b), left, right in zip(pairs, x, y, strict=True):
            assert np.array_equal(a, left) and np.array_equal(b, right)
            assert len(a) == len(b) + 1
    assert calls == [("ctc", 1), ("turbo", 1), ("ctc", 2), ("turbo", 2)]
    # WN9 retained the correct order, but the other reader swapped equal shapes.
    x[0], x[1] = x[1], x[0]
    with pytest.raises(Invalid, match="wn14i_matrix"):
        fusion.transfer(ROOT, 1)
    x[0], x[1] = x[1], x[0]
    # Remove an abstention gap in one branch without changing a single matrix.
    original = bank.slots.copy()

    def renumbered(*args, **kwargs):
        part, i, key, clip = original[-1]
        bank.slots[-1] = (part, i + 1, key, clip)
        return encoder(*args, **kwargs)

    monkeypatch.setattr(fusion.turbo.cache, "verified", renumbered)
    with pytest.raises(Invalid, match="wn8v_order"):
        fusion.transfer(ROOT, 2)


@pytest.fixture
def tiny(monkeypatch):
    slots, x, y = [], [], []
    for k, (part, i) in enumerate((("train", 0), ("held", 0), ("train", 1)), 1):
        key, clip, a, b = _marker(k)
        slots.append((part, i, key, clip))
        x.append(a)
        y.append(b)
    idx = _indexes(monkeypatch, "fit", slots, x, y)
    split = _fake_split(
        slots,
        [(None, "on"), (None, "on")],
        [(None, "off")],
        [("wn2", "off", "off", "held")],
    )
    a = fusion.ctc.cache._bind(split, slots, x)
    b = fusion.ctc.cache._bind(split, slots, y)
    monkeypatch.setattr(fusion.ctc.cache, "INVENTORY", sha(encode(split.inventory)))
    monkeypatch.setattr(
        fusion.events.fit, "DIAGNOSTICS", sha(encode([["wn2", "off", "off"]]))
    )
    monkeypatch.setitem(fusion.votes.inputs.COUNTS, "fit", 3)
    monkeypatch.setattr(fusion.turbo, "_inputs", lambda *_: (a, idx.seals["turbo"]))
    monkeypatch.setattr(fusion.ctc, "_inputs", lambda *_: (b, idx.seals["ctc"]))
    monkeypatch.setattr(fusion.events.fit, "_targets", lambda _: None)
    return idx, a, b


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("inventory", "inventory"),
        ("exposure", "inventory"),
        ("crop", "inventory"),
        ("label", "label"),
        ("role", "diagnostics"),
        ("copy", "identity"),
        ("swap", "matrix"),
        ("posterior", "matrix"),
        ("next_float", "matrix"),
        ("semantic", "seal"),
        ("missing", "offset"),
        ("corrupt_replica", "bad_test_receipt"),
    ],
)
def test_fit_drift_is_not_an_abstention(tiny, mutation, code):
    idx, a, b = tiny
    fusion.training(ROOT, 1)
    if mutation == "inventory":
        b.inventory["extra"] = 1
    elif mutation == "exposure":
        b.exposures = {"alien"}
    elif mutation == "crop":
        a.windows.clear()
    elif mutation == "label":
        b.train[1] = (b.train[1][0], "reject")
    elif mutation == "role":
        b.diagnostics[0] = ("wn2", "other", "off", b.held[0][0])
    elif mutation == "copy":
        a.diagnostics = deepcopy(a.diagnostics)
    elif mutation == "swap":
        b.train.reverse()
    elif mutation == "posterior":
        b.train[0][0][:] = b.train[1][0]
    elif mutation == "next_float":
        altered = a.train[0][0].copy()
        altered[0, 0] = np.nextafter(altered[0, 0], np.float32(2))
        a.train[0] = (altered, "on")
    elif mutation == "semantic":
        idx.seals["turbo"] = "0" * 64
    elif mutation == "missing":
        a.train.pop()
    else:
        idx.files[ROOT / "wn6-cache2" / "index.json"] = ("0" * 64, [])
    with pytest.raises(Invalid, match=code):
        fusion.training(ROOT, 1)


@pytest.mark.parametrize(
    ("idx", "value"), [(0, "held"), (1, False), (1, 2), (2, "0" * 64), (3, 8)]
)
def test_ctc_coordinate_mismatch_even_if_semantic_hash_tracks_it(tiny, idx, value):
    receipts, _, _ = tiny
    receipts.right[0][2][0][idx] = value
    receipts.seals["ctc"] = sha(encode(receipts.right))
    with pytest.raises(Invalid, match="wn14i_coordinate"):
        fusion.training(ROOT, 1)


def test_storage_is_read_only_and_checks_are_on_the_original_precision(tiny):
    _, a, b = tiny
    split, _ = fusion.training(ROOT, 2)
    x, y = split.train[0][0]
    for data in (x, y):
        assert data.dtype == np.dtype("<f4") and data.flags.c_contiguous
        with pytest.raises(ValueError):
            data.setflags(write=True)
    assert np.shares_memory(x, a.train[0][0]) and np.shares_memory(y, b.train[0][0])
    b.train[0][0][0] = 0
    with pytest.raises(Invalid, match="wn6_probability"):
        fusion.training(ROOT, 1)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("bad_block", "wn14i_block"),
        ("bad_row", "wn14i_record"),
        ("short", "wn14i_count"),
        ("duplicate", "wn14i_offset"),
        ("partition", "wn14i_partition"),
    ],
)
def test_no_partial_pairing_even_if_both_reports_change_together(tiny, change, reason):
    receipts, _, _ = tiny
    a = receipts.left
    b = receipts.right[0][2]
    if change == "bad_block":
        receipts.right[0].pop()
    elif change == "bad_row":
        a[1].pop()
    elif change == "short":
        a.pop()
        b.pop()
    elif change == "duplicate":
        a[2][1] = b[2][1] = 0
    else:
        a[1][2] = b[1][2] = a[0][2]
    receipts.seals.update(turbo=sha(encode(a)), ctc=sha(encode(receipts.right)))
    with pytest.raises(Invalid, match=reason):
        fusion.training(ROOT, 1)
