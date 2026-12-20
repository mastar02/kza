"""WN15-I. Synthetic ramps and FJ1 doubles, no ASR, files of speech or sockets."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from corpus import FRAME
from experiment import Invalid
from hybrid_run import encode, sha
import literal_complement_inputs as reader
from test_journey_onset import _batch, OFF, OTHER
from test_journey_join import server
from test_late_prefix_pair import bank as bank, VAR, FAR, CANARY
from test_late_prefix_run import _specs

lp5 = reader.lp5
ROOT = Path("/synthetic")


def _track(c):
    # Repeated aligned slices for one deliberately ambiguous source.
    if c["id"] == OTHER:
        return np.zeros(c["samples"], dtype="<f4")
    v = np.arange(c["samples"], dtype="<i2") + np.int16(c["seed"])
    return v.astype("<f4") / np.float32(32768)


@pytest.fixture
def synthetic(request, monkeypatch):
    cases, side = request.getfixturevalue("bank")

    def tracks(root, c, scene):
        assert root == ROOT and scene == "solo"
        return {"escritorio": (_track(c), 0)}

    monkeypatch.setattr(reader.crops, "_tracks", tracks)

    def triple(key=VAR, **kwargs):
        track = _track(cases[key])
        rows, calls = _batch((cases, {key: track}), key, **kwargs)
        for e in rows[0]["events"]:
            if e["event"] == "publication":
                e["body"].update(parent="", continues=False)
        (item,) = lp5.score.analyze(track, cases, rows, calls)
        (row,) = rows
        return row, item, lp5.onset._wave(track, row, item)

    return cases, side, triple


def test_source_includes_indirect_rpc_reader_and_frozen_plan(monkeypatch):
    before = reader.source()
    assert len(bytes.fromhex(before)) == 32
    old = Path.read_bytes

    def edit(path):
        raw = old(path)
        return raw + b"\n" if path.name == "journey_join.py" else raw

    monkeypatch.setattr(Path, "read_bytes", edit)
    assert reader.source() != before
    monkeypatch.setattr(reader, "_PLAN", "0" * 64)
    with pytest.raises(Invalid, match="wn15_plan"):
        reader.source()


@pytest.mark.parametrize(
    "n,size,counts",
    [
        (2, 142, (0, 80, 62, 0)),
        (3, 222, (30, 80, 112, 0)),
        (16, 1204, (30, 80, 112, 982)),
    ],
)
def test_cohorts_preserve_original_positions_and_both_directions(
    synthetic, n, size, counts
):
    cases, side, triple = synthetic
    full = side(
        triple(warning=True, hyp=CANARY, earlier=True),
        triple(FAR, hi=57),
        triple(OFF),
        full=n > 2,
        repeat=True,
    )
    data = {
        k: [
            t
            for t in full["forward" if k == "af" else "reverse"]
            if n != 3 or t[1]["case"]["cohort"] != "control"
        ]
        for k in ("af", "ar")
    }
    # B views are authenticated separately, never inspected for extraction.
    data.update(bf=None, br=None)
    got = reader._materialize(ROOT, cases, data, n)
    assert len(got.forward) == size and got.forward == got.reverse
    assert [w.index for w in got.forward] == [
        i
        for i, c in enumerate(cases.values())
        if n == 16 or (c["cohort"] != "control" if n == 3 else c["cohort"] == "variant")
    ]
    assert (
        sum(w.literal for w in got.forward),
        sum(bool(w.expected) and not w.literal for w in got.forward),
        sum(not w.control and w.expected is None for w in got.forward),
        sum(w.control for w in got.forward),
    ) == counts
    assert sum(w.literal and w.expected == "off_light" for w in got.forward) == (
        6 if n > 2 else 0
    )
    first = next(w for w in got.forward if w.index == list(cases).index(VAR))
    assert first.cut and first.status == "complete" and first.first == CANARY
    assert CANARY not in repr(got) and CANARY not in repr(first)
    assert any(
        w.status == "unpublished"
        and w.first is w.pcm_sha256 is w.slot is None
        and w.samples == 0
        for w in got.forward
    )
    assert got.slots == sorted(set(got.slots))
    assert len(got.slots) == (3 if n > 2 else 2)
    for x, k in zip(got.pcm, got.slots, strict=True):
        assert x.dtype == np.dtype("<f4") and (sha(x), len(x)) == k
        with pytest.raises(ValueError):
            x.setflags(write=True)


def test_directional_disagreement_and_equal_lengths_do_not_pool_different_bytes(
    synthetic,
):
    cases, side, triple = synthetic
    forward = side(triple(hyp=""), triple(FAR))["forward"]
    reverse = side(triple(lo=31, hi=57), triple(FAR), repeat=True)["reverse"]
    result = reader._materialize(ROOT, cases, dict(af=forward, ar=reverse), 2)
    assert len(result.slots) == 3 and len({n for _, n in result.slots}) == 1

    def pair(key):
        i = list(cases).index(key)
        return next(
            (a, b)
            for a, b in zip(result.forward, result.reverse, strict=True)
            if a.index == i
        )

    a, b = pair(VAR)
    assert a.status == "complete" and b.status == "partial" and a.slot != b.slot
    assert a.first == "" and b.first
    x, y = pair(FAR)
    assert x.status == y.status == "complete" and x.slot == y.slot


@pytest.mark.parametrize(
    "key,opts,status",
    [
        (VAR, {"lo": 31}, "partial"),
        (VAR, {"hi": 55}, "partial"),
        (VAR, {"lo": 31, "hi": 55}, "partial"),
        (VAR, {"warning": True}, "complete"),
        (VAR, {"lo": 20, "hi": 21}, "partial"),
        (VAR, {"lo": 0, "hi": 91}, "complete"),
        (OTHER, {}, "unlocated"),
        (VAR, {"unaligned": True}, "unlocated"),
    ],
)
def test_unique_window_and_independent_cut_and_size(synthetic, key, opts, status):
    cases, _, triple = synthetic
    seen = {}
    t = triple(key, **opts)
    w, k = reader._extract(ROOT, cases[key], t, 4, seen)
    assert w.status == status and w.cut == opts.get("warning", False)
    assert w.pcm_sha256 and w.samples > 0 and w.first
    if status == "unlocated":
        assert not seen and k is None
    else:
        assert k == (w.pcm_sha256, w.samples)
        assert (
            seen[k]
            == _track(cases[key])[
                opts.get("lo", 30) * FRAME : opts.get("hi", 56) * FRAME
            ].tobytes()
        )


def test_retry_never_supplies_missing_text_or_overwrites_initial_text(synthetic):
    cases, _, triple = synthetic
    t = triple(hyp=CANARY)
    row, item, w = t
    events = row["events"]
    start, finish = deepcopy(events[2:4])
    finish["body"].update(start=len(events), text="otro texto")
    events.extend((start, finish))
    item["signal"]["calls"] = 2
    assert reader._extract(ROOT, cases[VAR], t, 0, {})[0].first == CANARY
    item["signal"].update(primary_read=None, asr_ok=False, reasons=["unpaired_rpc"])
    assert reader._extract(ROOT, cases[VAR], t, 0, {})[0].first is None


@pytest.mark.parametrize(
    "bad",
    [
        "rpc",
        "interval",
        "pcm",
        "status",
        "coverage",
        "scene",
        "collision",
        "rate",
        "wav",
    ],
)
def test_reject_substitution_or_inconsistent_geometry(synthetic, bad, monkeypatch):
    cases, _, triple = synthetic
    row, item, w = t = triple()
    found = {}
    if bad == "rpc":
        row["events"][2]["body"]["pcm_sha256"] = "a" * 64
    elif bad == "interval":
        w["begin"] += FRAME
        w["end"] += FRAME
    elif bad == "pcm":
        w["pcm_sha256"] = "1" * 64
    elif bad == "status":
        w["status"] = "ambiguous"
    elif bad == "coverage":
        item["signal"]["coverage"] = False
    elif bad == "scene":
        row["case"]["scene"] = "delayed"
    elif bad == "collision":
        found[(w["pcm_sha256"], w["samples"])] = b""
    elif bad == "rate":
        row["events"][2]["body"]["rate"] = 8000
    else:
        monkeypatch.setattr(
            reader.crops, "_tracks", lambda *_: {"escritorio": (_track(cases[FAR]), 0)}
        )
    with pytest.raises(Invalid):
        reader._extract(ROOT, cases[VAR], t, 0, found)


@pytest.fixture
def replay(synthetic, monkeypatch):
    cases, side, _ = synthetic
    sides = side(repeat=True)

    def bundle(root, out, pin, inventory):
        assert inventory is cases and root == ROOT
        batch = int(out.name[-1])
        assert pin == _specs(2)[batch].split("=")[1]
        lanes = {}
        for k in lp5.pool.LANES:
            rows = sides["forward" if k.endswith("f") else "reverse"]
            lanes[k] = (
                [t[0] for t in rows[batch * 80 : (batch + 1) * 80]],
                server(),
                dict(native={}, source=dict(git=lp5.PRODUCER)),
            )
        return dict(
            arm="variant",
            batch=batch,
            samples=[dict(temp_c=50, free_mib=1000, mem_available_mib=2000)],
        ), lanes

    monkeypatch.setattr(lp5, "SOURCE", sha(encode(dict(git=lp5.PRODUCER))))
    monkeypatch.setattr(lp5.pool, "verified", bundle)
    monkeypatch.setattr(lp5.pool, "_stamp", lambda _: 1)
    monkeypatch.setattr(lp5.src, "bank", lambda _: cases)
    monkeypatch.setattr(reader, "source", lambda: "7" * 64)
    return bundle


def test_complete_lp5_proof_and_recheck_even_unmeasured_legs(replay, monkeypatch):
    blocks = _specs(2)
    got = reader.load(ROOT, blocks)
    assert len(got.forward) == len(got.reverse) == 142 and len(got.seal) == 64
    assert reader.recheck(ROOT, blocks, got) is None
    changed = replace(got, reverse=list(reversed(got.reverse)))
    with pytest.raises(Invalid, match="wn15_changed"):
        reader.recheck(ROOT, blocks, changed)

    def tamper(*args):
        meta, lanes = replay(*args)
        lanes["br"][2]["source"]["git"] = "1" * 40
        return meta, lanes

    monkeypatch.setattr(lp5.pool, "verified", tamper)
    with pytest.raises(Invalid, match="lp5_source"):
        reader.load(ROOT, blocks)
    with pytest.raises(Invalid, match="lp5_source"):
        reader.recheck(ROOT, blocks, got)


def test_recheck_detects_changed_source_slot_and_read(replay, synthetic, monkeypatch):
    cases, side, triple = synthetic
    blocks = _specs(2)
    a = side(triple(hyp=CANARY), repeat=True)
    data = {k: a["forward" if k.endswith("f") else "reverse"] for k in lp5.pool.LANES}
    monkeypatch.setattr(lp5, "_collect", lambda *_: (data, []))
    got = reader.load(ROOT, blocks)
    reader.recheck(ROOT, blocks, got)
    # JSON encoding alone flattens a list and a tuple to the same array.
    for name in ("forward", "reverse", "slots", "pcm"):
        changed = replace(got, **{name: tuple(getattr(got, name))})
        with pytest.raises(Invalid, match="wn15_bank"):
            reader.recheck(ROOT, blocks, changed)
    with pytest.raises(Invalid, match="wn15_bank"):
        reader.recheck(ROOT, blocks, replace(got, pcm=[]))
    with pytest.raises(Invalid, match="wn15_samples"):
        reader.recheck(ROOT, blocks, replace(got, pcm=[got.pcm[0].copy()]))
    corrupt = np.frombuffer(bytes(got.pcm[0].nbytes), dtype="<f4")
    with pytest.raises(Invalid, match="wn15_samples"):
        reader.recheck(ROOT, blocks, replace(got, pcm=[corrupt]))
    corrupt_text = [replace(w, first="") if w.first else w for w in got.forward]
    with pytest.raises(Invalid, match="wn15_changed"):
        reader.recheck(ROOT, blocks, replace(got, forward=corrupt_text))
    monkeypatch.setattr(reader, "source", lambda: "d" * 64)
    with pytest.raises(Invalid, match="wn15_changed"):
        reader.recheck(ROOT, blocks, got)


def test_partial_or_duplicated_inventory_rejected(synthetic):
    cases, side, triple = synthetic
    a = side(triple(), repeat=True)
    rows = a["forward"]
    for invalid in (rows[:-1], [rows[0]] + rows[:-1]):
        with pytest.raises(Invalid, match="wn15_population"):
            reader._materialize(ROOT, cases, dict(af=invalid, ar=a["reverse"]), 2)


@pytest.mark.parametrize("bad", ["short", "duplicate", "invalid"])
def test_reject_wrong_cohort_or_pins_before_io(bad):
    specs = _specs(2)
    broken = {
        "short": specs[:1],
        "duplicate": specs[:1] * 2,
        "invalid": [specs[0], "../" + specs[1]],
    }
    with pytest.raises(Invalid, match="lp5_"):
        reader.load(ROOT, broken[bad])
