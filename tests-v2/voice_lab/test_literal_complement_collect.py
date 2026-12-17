"""WN15-F validates the whole schedule before returning a result pin."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from experiment import Invalid
import literal_complement_collect as f

BLOCKS = ["a=" + "a" * 64, "b=" + "b" * 64]
PINS = ["1" * 64, "2" * 64]
ROOT = Path("/synthetic")


@pytest.fixture
def work(monkeypatch):
    calls = []
    bank = SimpleNamespace(forward=[None] * 142, seal="b" * 64)
    monkeypatch.setattr(
        f.reader.store,
        "private",
        lambda root, folder: calls.append(("root", root, folder)),
    )
    monkeypatch.setattr(f.inputs, "source", lambda: f.INPUTS)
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


def test_registered_sources_and_bindings():
    f._frozen()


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
