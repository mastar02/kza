"""Synthetic WT6 inventory, sealed-column and sample-boundary tests."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import tail_ablation_inputs as wt
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_bridge_admission import event, turbo
from test_bridge_proof import S, N, clip

ROOT = Path("/synthetic")
DATA = np.resize(np.array([-32768, 32767, -1, 1, 0], dtype="<i2"), S * N)
WAV = to_wave(DATA.tobytes())
PIN = sha(WAV)


def _case(label):
    return dict(
        label,
        sha256=PIN,
        samples=len(DATA),
        onset=label.get("onset", 32 * S),
        end=46 * S,
        source_start=31 * S,
        source_end=48 * S,
    )


def _sparse(grid):
    cases = {c["id"]: _case(c) for c in grid()}
    entries = {k: dict(id=k, sha256=PIN, clips=[]) for k in cases}
    return cases, entries, {}, {"manifest": PIN}


def _publish(dataset, key, *clips):
    cases, entries, rows, _ = dataset
    entries[key]["clips"] = list(clips)
    for i, spec in enumerate(clips):
        rows[key, i] = turbo(cases[key], spec) | dict(clip=i)


@pytest.fixture
def frozen(monkeypatch):
    ba = _sparse(wt.ai.bank.grid)
    ma = _sparse(wt.ma.ma1_reserve.grid)
    _publish(ba, "blind-40-000-0", clip() | dict(kind=1, shadow="", shadow_ms=0))
    _publish(ba, "blind-40-001-0", clip())  # outside WT6
    _publish(ba, "blind-40-004-0", clip() | dict(end=44 * S))
    _publish(ma, "blind-0-720-0", clip() | dict(start=32 * S), clip())
    seen = []

    def locked(path, pin):
        assert pin == PIN
        seen.append(path)
        return WAV

    monkeypatch.setattr(wt.stage, "private", lambda root, *, folder: None)
    monkeypatch.setattr(wt.stage, "locked", locked)
    monkeypatch.setattr(wt, "_ba15", lambda root: ba)
    monkeypatch.setattr(wt, "_ma1", lambda root: ma)
    return ba, ma, seen


def test_full_grid_first_delivery_including_partials_absent_and_rival(frozen):
    ba, ma, seen = frozen
    items, seals = wt.load(ROOT)
    assert len(items) == 224
    assert [r.meta["id"] for r in items] == [
        key
        for group, pairs in ((ba, (0, 4)), (ma, (0,)))
        for key, c in group[0].items()
        if c["pair"] in pairs
    ]
    assert Counter(r.meta["category"] for r in items[:192]) == {
        name: 32
        for name in (
            "request",
            "negated",
            "cancelled",
            "quoted",
            "confusable",
            "omitted",
        )
    }
    assert Counter(r.meta["category"] for r in items[192:]) == {
        "request": 16,
        "rival": 16,
    }
    assert [r.meta["voice"] for r in items[192:]] == [
        v for v in range(4) for _ in range(8)
    ]
    assert seen == [
        ROOT / "ba15-bank-a/blind-40-000-0.wav",
        ROOT / "ba15-bank-a/blind-40-004-0.wav",
        ROOT / "ma1-bank-a/blind-0-720-0.wav",
    ]
    first, absent = items[:2]
    assert first.meta == dict(
        suite="ba15",
        id="blind-40-000-0",
        voice=0,
        profile="near",
        pair=0,
        category="request",
        text=ba[0]["blind-40-000-0"]["text"],
        clips=1,
        shadow="",
        kind=1,
        start=8 * S,
        end=55 * S,
        abstain=None,
        identical=False,
    )
    assert first.original == ba[2]["blind-40-000-0", 0]
    assert absent.original is absent.a is absent.b is None
    assert absent.meta["abstain"] == "absent" and absent.meta["clips"] == 0
    assert absent.meta["shadow"] == "" and not absent.meta["identical"]
    assert absent.meta["start"] is absent.meta["end"] is absent.meta["kind"] is None
    partial = items[4]
    assert partial.meta["pair"] == 4 and partial.meta["abstain"] == "partial"
    assert partial.a is not None and partial.b is None
    rival = items[196]
    assert rival.meta["category"] == "rival" and rival.meta["clips"] == 2
    assert rival.meta["abstain"] == "partial" and rival.meta["start"] == 32 * S
    assert rival.original == ma[2]["blind-0-720-0", 0]
    assert rival.meta["shadow"] == rival.original["shadow"] and rival.meta["kind"] == 5
    assert seals["protocol"] == wt.PROTOCOL and b"shadow" not in encode(seals)


@pytest.mark.parametrize(
    "bank,profile,echo",
    [
        ("ba15", "near", 1760),
        ("ba15", "far", 1760),
        ("ba15", "overlap", 1760),
        ("ba15", "pause", 1760),
        ("ma1", "far", 2192),
        ("ma1", "brisk", 2192),
        ("ma1", "pause", 0),
        ("ma1", "normal", 0),
    ],
)
def test_exact_protected_span_tail_and_read_only_storage(
    monkeypatch, bank, profile, echo
):
    monkeypatch.setattr(wt.stage, "locked", lambda *_: WAV)
    case = _case(next(wt.ai.bank.grid())) | dict(suite=bank, profile=profile)
    left, right = (32 * S, 46 * S) if bank == "ba15" else (31 * S, 48 * S)
    limit = right + echo + 5120

    def item(a, b):
        cut = clip() | dict(start=a, end=b)
        return wt._item(ROOT, case, dict(clips=[cut], sha256=PIN), turbo(case, cut))

    for start, end, reason in [
        (left + 1, limit, "partial"),
        (left, right - 1, "partial"),
        (left, right, "short"),
        (left, limit - 1, "short"),
    ]:
        x = item(start, end)
        assert x.meta["abstain"] == reason and x.meta["identical"] is False
        assert len(x.a) == end - start and x.b is None
    for end in (limit, limit + 1):
        x = item(left, end)
        assert x.meta["abstain"] is None and x.meta["identical"] is False
        expected = DATA[left:end].astype("<f4") / np.float32(32768)
        assert x.a.tobytes() == expected.tobytes()
        assert x.b.tobytes() == expected[:-5120].tobytes() + bytes(5120 * 4)
        assert not np.shares_memory(x.a, x.b)
        for view in (x.a, x.b):
            assert view.shape == (end - left,) and view.dtype.str == "<f4"
            assert view.flags.c_contiguous and not view.flags.writeable
            with pytest.raises(ValueError):
                view.setflags(write=True)


def test_identical_only_for_an_eligible_already_silent_tail(monkeypatch):
    sample = DATA.copy()
    stop = 55 * S
    sample[stop - 5120 : stop] = 0
    sample[stop - 5121] = 1

    def check():
        data = to_wave(sample.tobytes())
        monkeypatch.setattr(wt.stage, "locked", lambda *_: data)
        case = _case(next(wt.ai.bank.grid())) | dict(sha256=sha(data))
        return wt._item(
            ROOT, case, dict(clips=[clip()], sha256=sha(data)), turbo(case, clip())
        )

    same = check()
    assert same.meta["identical"] is True and same.a.tobytes() == same.b.tobytes()
    sample[stop - 1] = -1
    last = check()
    assert last.meta["identical"] is False
    assert last.a[-1] == -1 / 32768 and last.b[-1] == 0


@pytest.mark.parametrize(
    "change,code",
    [
        ("permuted", "wt6_order"),
        ("path", "wt6_label"),
        ("slot", "wt6_slots"),
        ("wave", "ep_wav"),
        ("boolean", "wt6_geometry"),
        ("ordinal", "wt6_first"),
        ("shadow", "wrong_turbo_clip"),
        ("pair", "wt6_label"),
    ],
)
def test_reject_drift_before_trusting_a_delivery(frozen, monkeypatch, change, code):
    (cases, events, reads, _), _, seen = frozen
    key = next(iter(cases))
    if change == "permuted":
        cases[key] = cases.pop(key)
    elif change == "path":
        cases[key]["id"] = "../unexpected"
    elif change == "slot":
        del reads[key, 0]
    elif change == "wave":
        monkeypatch.setattr(wt.stage, "locked", lambda *_: WAV[:-1])
    elif change == "boolean":
        events[key]["clips"][0]["start"] = False
    elif change == "ordinal":
        reads[key, 0]["clip"] = False
    elif change == "shadow":
        reads[key, 0]["shadow"] = "drift"
    else:
        cases[key]["pair"] = False
    with pytest.raises(Invalid, match=code):
        wt.load(ROOT)
    assert not seen


@pytest.mark.parametrize(
    "change,error",
    [
        ("none", None),
        ("identity", "wt6_origin"),
        ("capture", "wt6_origin"),
        ("start", "ba15_intervals"),
        ("order", "ep_report"),
        ("reread", "wt6_parity"),
        ("score", "wt6_parity"),
        ("column", "ep_report"),
    ],
)
def test_actual_ba15_rebinding_from_two_synthetic_reports(monkeypatch, change, error):
    case = _case(next(wt.ai.bank.grid()))
    key = case["id"]
    cases = {key: case}
    events = {key: event(case, "ordinary", "current")}
    runs = {a: events for a in wt.ba.ARMS}
    capture = {"seals": {"manifest": PIN}}
    identity = dict(
        capture_sha256=sha(encode(capture)),
        seals=capture["seals"],
        intervals=wt.ba._intervals(cases, runs),
    )
    pins = wt.READS | dict(identity=sha(encode(identity)))
    if change == "identity":
        pins["identity"] = "0" * 64
    if change == "capture":
        capture["extra"] = True
    if change == "start":
        spec = events[key]["clips"][0]
        spec.update(start=spec["start"] + S, end=spec["end"] + S)

    def load(root, native, replay):
        assert (root, native, replay) == (
            ROOT,
            wt.acquisition.NATIVE,
            wt.acquisition._spec(pins["replay"]),
        )
        return cases, runs, capture

    seen = []

    def sealed(folder, pin):
        direction = ("forward", "reverse")[len(seen)]
        assert folder == ROOT / ("ba15-reads-" + direction) and pin == pins[direction]
        seen.append(direction)
        row = turbo(case, events[key]["clips"][0])
        backward = direction == "reverse"
        if backward:
            row["latency_ms"] += 1
            if change == "reread":
                row["reads"][1]["text"] = "changed"
            if change == "score":
                row["reads"][0]["avg_logprob"] = -0.2
        cols = {a: encode(row) for a in runs}
        stats = [5000, 52, 3]
        costs = dict(
            signals=1,
            unique_pairs=1,
            deliveries=3,
            load=dict(before=stats, ready=stats, load_ms=123),
            samples=[[k, stats, 100] for k in (0, 1)],
        )
        raw = wt.ba._proof(
            identity, "forward" if change == "order" else direction, cols, costs
        )
        if backward and change == "column":
            row["cpu_ms"] += 1
            cols = {a: encode(row) for a in runs}
        return cols, raw

    monkeypatch.setattr(wt, "READS", pins)
    monkeypatch.setattr(wt.ai, "load", load)
    monkeypatch.setattr(wt.ba, "_read", sealed)
    monkeypatch.setattr(wt.ep, "read", lambda *_: WAV)
    if error:
        with pytest.raises(Invalid, match=error):
            wt._ba15(ROOT)
    else:
        _, _, reads, seals = wt._ba15(ROOT)
        assert seen == ["forward", "reverse"]
        assert reads[key, 0]["latency_ms"] == 2 and seals["reads"] == pins
        assert seals["current"]["forward"] != seals["current"]["reverse"]


def test_ma1_uses_registered_fixture_and_binds_shadow_to_ordinal(monkeypatch):
    fixture = wt.ma._fixture()
    case = _case(next(wt.ma.ma1_reserve.grid()))
    key = case["id"]
    current = event(case, "ordinary", "current")
    other = event(case, "unpublished", "h90")
    rows = turbo(case, current["clips"][0])

    def frozen(root, spec):
        assert (root, spec) == (ROOT, fixture)
        return (
            {key: case},
            dict(cur=[current], h90=[other]),
            dict(cur=encode(rows), h90=b""),
        )

    monkeypatch.setattr(wt.tr, "_frozen", frozen)
    _, events, reads, seals = wt._ma1(ROOT)
    assert events[key] == current and reads[key, 0] == rows
    assert seals["reader"] == fixture.seal and seals["cur"] == sha(encode(rows))
    rows["shadow"] = "different"
    with pytest.raises(Invalid, match="ba9_shadow"):
        wt._ma1(ROOT)


def test_changed_protocol_blocks_even_the_first_read(monkeypatch):
    monkeypatch.setattr(wt, "PROTOCOL", "0" * 64)
    monkeypatch.setattr(
        wt.stage, "private", lambda *_a, **_k: pytest.fail("unexpected read")
    )
    with pytest.raises(Invalid, match="wt6_plan"):
        wt.load(ROOT)
