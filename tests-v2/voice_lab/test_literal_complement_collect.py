"""WN15-F validates the whole schedule before returning a result pin."""

from itertools import permutations, product
from types import SimpleNamespace
from typing import NamedTuple
from pathlib import Path

import pytest

from experiment import Invalid
import literal_complement_collect as f
from test_delivery_replay import _without_wk475

BLOCKS = ["a=" + "a" * 64, "b=" + "b" * 64]
PINS = ["1" * 64, "2" * 64]
ROOT = Path("/synthetic")


class _Version(NamedTuple):
    runner: str
    child: str
    source: str


ORIGINAL = _Version(
    "25bc106effe7fcaf2991d03947ac613107c9594d39746b564f7fbb4c145ad6fd",
    "811dd8780ddfd48038a369883f096c38cbe855b853e1380e661cf436504ce136",
    "4c12e23e34d9df529500f5647890ede15c28d7eba60202154dad3b8262e0c5e0",
)
WK482 = _Version(
    "acfe452c13a26be3bf432a80ad534a5fb9ac55145094bde2470482341320f772",
    "811dd8780ddfd48038a369883f096c38cbe855b853e1380e661cf436504ce136",
    "cb5b76e74d0afd380fdb8328d41a65944953301178282eece41ca7e9f42b5203",
)


IN614 = _Version(
    WK482.runner,
    "e896a07f1045d48e783f574e987fcef8f94714ef0e73e82163a54cdd30ea8554",
    "eb297666d2230f7f2e809f433d4763fed54199b1c0d6b9fc1877542d38d5facf",
)
VERSIONS = (ORIGINAL, WK482, IN614)
TRANSITIONS = tuple(permutations(VERSIONS, 2))


def _sources(monkeypatch, runner, child, closure):
    digest = f.exp.digest
    leaves = {"journey_run.py": runner, "journey_child.py": child}
    monkeypatch.setattr(
        f.exp, "digest", lambda p: leaves[p.name] if p.name in leaves else digest(p)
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


def _without_in614(raw):
    # Remove only the separate 4/24-wave launcher and its dispatch label.
    for addition, old in (
        (b'SWITCH = "journey::live_synthetic_switch"\n\n', b""),
        (
            b"""async def switch(binary, runtime, env, count):
    \"\"\"Only the IN614 pilot or a complete block, outside the FJ1 wire schema.\"\"\"
    require(type(count) is int and count in (4, 24), "fj_batch")
    return await _spawn(binary, runtime, env, count, SWITCH)


""",
            b"",
        ),
        (
            b'and test\n        in (src.TEST, src.MARGIN_TEST, "journey::live_synthetic_voice_design", SWITCH),',
            b'and test in (src.TEST, src.MARGIN_TEST, "journey::live_synthetic_voice_design"),',
        ),
    ):
        assert raw.count(addition) == 1
        raw = raw.replace(addition, old)
    return raw


def test_registered_sources_and_bindings(monkeypatch):
    assert f._frozen() == IN614.source
    read = Path.read_bytes
    runner = f.exp.LAB / "journey_run.py"
    child = f.exp.LAB / "journey_child.py"
    for expected in (WK482, ORIGINAL):
        counts = []

        def historical(path):
            raw = read(path)
            if path == child:
                counts.append(path)
                assert f.sha(raw) == IN614.child
                raw = _without_in614(raw)
                assert f.sha(raw) == expected.child
            if path == runner:
                counts.append(path)
                assert f.sha(raw) == IN614.runner
                if expected == ORIGINAL:
                    raw = _without_wk475(raw)
                assert f.sha(raw) == expected.runner
            return raw

        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_bytes", historical)
            assert f.inputs.source() == expected.source
        assert len(counts) == 2 and set(counts) == {child, runner}


@pytest.mark.parametrize("missing", [None, "", 0, b""])
def test_recheck_requires_the_acquisition_source(work, missing):
    with pytest.raises(Invalid, match="^wn15f_version$"):
        f.recheck(ROOT, BLOCKS, work[1], missing)
    assert work[0] == []


@pytest.mark.parametrize(
    "pair",
    [
        _Version(*pins)
        for pins in product(
            *[tuple(dict.fromkeys(column)) for column in zip(*VERSIONS, strict=True)]
        )
    ],
)
def test_only_the_matching_closure_can_open(work, monkeypatch, pair):
    _sources(monkeypatch, *pair)
    if pair in VERSIONS:
        assert f.collect(ROOT, BLOCKS, 1) == PINS[0]
    else:
        with pytest.raises(Invalid, match="^wn15f_version$"):
            f.collect(ROOT, BLOCKS, 1)
        assert "open" not in work[0]


@pytest.mark.parametrize("phase", ["load", "produce", "verified", "recheck"])
@pytest.mark.parametrize("before,after", TRANSITIONS)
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


@pytest.mark.parametrize("file", ["journey_run.py", "journey_child.py"])
def test_single_byte_change_in_real_closure_is_rejected(monkeypatch, file):
    read = Path.read_bytes
    target = f.exp.LAB / file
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
