"""WN15-F validates the whole schedule before returning a result pin."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from experiment import Invalid
import literal_complement_collect as f
from test_delivery_replay import _without_wk475

BLOCKS = ["a=" + "a" * 64, "b=" + "b" * 64]
PINS = ["1" * 64, "2" * 64]
ROOT = Path("/synthetic")
ORIGINAL = (
    "25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
    "4c12e23e34d9df529500f5647890ede15c28d7eba60202154dad3b8262e0c5e0",
)
WK482 = (
    "acfe452c13a26be3bf432a80ad534a5fb9ac55145094bde2470482341320f772",
    "cb5b76e74d0afd380fdb8328d41a65944953301178282eece41ca7e9f42b5203",
)


def _sources(monkeypatch, leaf, closure):
    digest = f.exp.digest
    monkeypatch.setattr(
        f.exp, "digest", lambda p: leaf if p.name == "journey_run.py" else digest(p)
    )
    monkeypatch.setattr(f.inputs, "source", lambda: closure)


@pytest.fixture
def work(monkeypatch):
    calls = []
    bank = SimpleNamespace(forward=[None] * 142, seal="b" * 64)
    monkeypatch.setattr(
        f.reader.store,
        "private",
        lambda root, folder: calls.append(("root", root, folder)),
    )
    _sources(monkeypatch, *ORIGINAL)
    monkeypatch.setattr(f.reader, "source", lambda: f.READER)

    def load(root, specs):
        assert (root, specs) == (ROOT, BLOCKS)
        calls.append("open")
        return bank

    def record(root, got, i):
        assert root == ROOT and got is bank and type(i) is int
        calls.append(i)
        return PINS[i - 1]

    def check(root, got, pins, *, producer):
        assert root == ROOT and got is bank and pins == PINS and producer == f.READER
        calls.append("verify")
        return ([None, (0, 0)], [None, (2, 3)])

    def close(root, specs, got):
        assert root == ROOT and got is bank and specs == BLOCKS
        calls.append("close")

    monkeypatch.setattr(f.inputs, "load", load)
    monkeypatch.setattr(f.reader, "produce", record)
    monkeypatch.setattr(f.reader, "verified", check)
    monkeypatch.setattr(f.inputs, "recheck", close)
    monkeypatch.setattr(
        f.reader.store, "locked", lambda path, pin: calls.append((path.name, pin))
    )
    return calls, bank


def test_registered_sources_and_bindings(monkeypatch):
    assert f._frozen() == WK482[1]
    read = Path.read_bytes
    target = f.exp.LAB / "journey_run.py"
    counts = []

    def historical(path):
        raw = read(path)
        if path == target:
            counts.append(path)
            assert f.sha(raw) == WK482[0]
            raw = _without_wk475(raw)
            assert f.sha(raw) == ORIGINAL[0]
        return raw

    monkeypatch.setattr(Path, "read_bytes", historical)
    assert f.inputs.source() == ORIGINAL[1]
    assert counts == [target]


@pytest.mark.parametrize("missing", [None, "", 0, b""])
def test_recheck_requires_the_acquisition_source(work, missing):
    with pytest.raises(Invalid, match="^wn15f_version$"):
        f.recheck(ROOT, BLOCKS, work[1], missing)
    assert work[0] == []


@pytest.mark.parametrize("pair", [ORIGINAL, WK482])
def test_only_the_matching_closure_can_open(work, monkeypatch, pair):
    _sources(monkeypatch, *pair)
    assert f.collect(ROOT, BLOCKS, 1) == PINS[0]
    work[0].clear()
    other = WK482 if pair == ORIGINAL else ORIGINAL
    _sources(monkeypatch, pair[0], other[1])
    with pytest.raises(Invalid, match="^wn15f_version$"):
        f.collect(ROOT, BLOCKS, 1)
    assert "open" not in work[0]


@pytest.mark.parametrize("phase", ["load", "produce", "verified", "recheck"])
@pytest.mark.parametrize("before,after", [(ORIGINAL, WK482), (WK482, ORIGINAL)])
def test_registered_switch_never_returns_a_pin(work, monkeypatch, phase, before, after):
    _sources(monkeypatch, *before)
    owner = f.reader if phase in ("produce", "verified") else f.inputs
    run = getattr(owner, phase)

    def switch(*args, **kwargs):
        result = run(*args, **kwargs)
        _sources(monkeypatch, *after)
        return result

    monkeypatch.setattr(owner, phase, switch)
    with pytest.raises(Invalid, match="^wn15f_version$"):
        if phase == "verified":
            f.collect(ROOT, BLOCKS, verify=PINS)
        else:
            f.collect(ROOT, BLOCKS, 1)
    assert (
        work[0][-1]
        == {"load": "open", "produce": 1, "verified": "verify", "recheck": "close"}[
            phase
        ]
    )


def test_single_byte_change_in_real_closure_is_rejected(monkeypatch):
    read = Path.read_bytes
    target = f.exp.LAB / "journey_run.py"
    seen = []

    def mutated(path):
        raw = read(path)
        if path == target:
            seen.append(path)
            return raw + b"\n"
        return raw

    monkeypatch.setattr(Path, "read_bytes", mutated)
    with pytest.raises(Invalid, match="^wn15f_version$"):
        f._frozen()
    assert seen == [target]


@pytest.mark.parametrize("i", [1, 2])
def test_collection_rechecks_and_rereads(work, i):
    assert f.collect(ROOT, BLOCKS, i) == PINS[i - 1]
    assert work[0] == [
        ("root", ROOT, True),
        "open",
        i,
        "close",
        (f"wn15-reads142-{i}.json", PINS[i - 1]),
    ]


def test_both_orders_keep_vote_drift(work):
    raw = [work[1].seal, PINS]
    seal = f.collect(ROOT, BLOCKS, verify=PINS)
    assert seal == f.sha(f.encode([*raw, [[None, [0, 0]], [None, [2, 3]]]]))
    assert seal != f.sha(f.encode([*raw, [[None, [2, 3]], [None, [0, 0]]]]))
    assert work[0][2:] == [
        "verify",
        "close",
        ("wn15-reads142-1.json", PINS[0]),
        ("wn15-reads142-2.json", PINS[1]),
    ]


@pytest.mark.parametrize("i,pins", [(True, None), (0, None), (None, None), (1, PINS)])
def test_invalid_call_never_opens(work, i, pins):
    with pytest.raises(Invalid, match="wn15f_arguments"):
        f.collect(ROOT, BLOCKS, i, pins)
    assert not work[0]


@pytest.mark.parametrize("mod", [f.reader, f.inputs])
@pytest.mark.parametrize("early", [True, False])
def test_no_pin_for_version_drift(work, monkeypatch, mod, early):
    known = mod.source
    monkeypatch.setattr(
        mod, "source", lambda: "f" * 64 if early or "close" in work[0] else known()
    )
    with pytest.raises(Invalid, match="wn15f_version"):
        f.collect(ROOT, BLOCKS, 1)
    assert ("open" in work[0]) is not early


def test_schedule_mismatch_never_calls_reader(work):
    work[1].forward.pop()
    with pytest.raises(Invalid, match="wn15f_size"):
        f.collect(ROOT, BLOCKS, 1)
    assert 1 not in work[0]


@pytest.mark.parametrize("late", [False, True])
def test_no_pin_or_error_contents_on_revalidation_failure(
    work, monkeypatch, capsys, late
):
    def changed(*args):
        raise Invalid("sensitive fixture")

    if late:
        monkeypatch.setattr(f.reader.store, "locked", changed)
    else:
        monkeypatch.setattr(f.inputs, "recheck", changed)
    monkeypatch.setattr(f.os, "umask", lambda _: None)
    assert (
        f.main(
            [str(ROOT), "--block", BLOCKS[0], "--block", BLOCKS[1], "--verify", *PINS]
        )
        == 1
    )
    streams = capsys.readouterr()
    assert streams.out == "" and streams.err == "wn15f_invalid\n"
