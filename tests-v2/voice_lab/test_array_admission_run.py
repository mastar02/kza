"""AR369. Bind the exact synthetic evidence before publication and replay."""

from copy import deepcopy
import os

import pytest

import array_admission_run as d
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_effects import _Scene, _OFF


@pytest.fixture(scope="module")
def example():
    scene = _Scene()
    scene.put(1, (_OFF,))
    return scene.report()


def _files():
    return {k: b"{}\n" for k in d.FILES}


def _arguments(example):
    return (
        _files(),
        dict.fromkeys(d.FILES, "a" * 64),
        deepcopy(example),
        dict(driver="a" * 40),
        dict(delta={"quiet": 224}),
    )


def test_identical_inputs_and_outputs_remain_bound_to_the_schedule(example):
    args = _arguments(example)
    files = d._bind(*args)
    assert d.FILES == d.house.RECEIPTS
    doc = d.store.record(files[d.INDEX], "test")
    slots = doc["slots"]
    assert len(slots) == len({x["binding"] for x in slots.values()}) == 12
    assert doc["order"] == list(d.FILES[:6]) + list(d.FILES[6:][::-1])
    for pos, k in enumerate(doc["order"]):
        x = slots[k]
        assert x["binding"] == sha(
            encode([doc["target"], *args[-2:], pos, k, x["batch"], x["receipt"]])
        )
    assert d.store.record(files[d.REPORT], "test")["results"] == example
    assert not any(k.encode() in files[d.REPORT] for k in d.FILES)


@pytest.mark.parametrize(
    "change",
    [
        "veto",
        "missing",
        "impossible",
        "negative",
        "wrong_type",
        "extra",
        "sizes",
        "count",
        "blank",
        "order",
        "pin",
    ],
)
def test_bad_counter_or_binding_cannot_publish(example, change):
    data, inputs, result, src, ctx = _arguments(example)
    cell = result["base-winner"]
    counts = cell["groups"]["all"]
    if change == "veto":
        cell["veto"]["duplicate"] = 1
    elif change == "missing":
        result.pop("base-winner")
    elif change == "impossible":
        counts["hit_played"] = counts["hit"] + 1
    elif change == "negative":
        counts["wrong_plan"] = -1
    elif change == "wrong_type":
        counts["wrong_plan"] = False
    elif change == "extra":
        cell["groups"]["last"] = counts
    elif change == "sizes":
        cell["groups"]["off_here"]["n"] = 11
    elif change == "count":
        counts["published"] += 1
    elif change == "blank":
        data[d.FILES[0]] = b""
    elif change == "order":
        inputs[d.FILES[0]] = inputs.pop(d.FILES[0])
    else:
        inputs[d.FILES[0]] = "A" * 64
    with pytest.raises(Invalid):
        d._bind(data, inputs, result, src, ctx)


@pytest.fixture
def rig(tmp_path, monkeypatch, example):
    root = tmp_path.resolve()
    root.chmod(0o700)

    def target():
        return root / "never-run", (1, 2, 3, 4, 5)

    monkeypatch.setattr(d, "_snapshot", lambda r: 0)
    monkeypatch.setattr(d, "_source", lambda: dict(driver="a" * 40))
    monkeypatch.setattr(
        d.evidence, "load", lambda r, p: ((1, 2, 3, 4, 5), dict(delta={"quiet": 224}))
    )
    monkeypatch.setattr(d, "_check_grid", lambda *args: None)
    monkeypatch.setattr(d.simulator, "target", target)
    monkeypatch.setattr(d.effects, "report", lambda *args: deepcopy(example))
    calls = []

    def invoke(r, b, s, body):
        assert r == root and (b, s) == target()
        calls.append(body)
        return body + b"\n"

    monkeypatch.setattr(d.simulator, "execute", invoke)

    def evaluate(*arguments):
        execute, saved = arguments[-2:]
        if saved is None:
            saved = {k: execute(k.encode()) for k in d.SEQUENCE}
        else:
            assert execute is None and tuple(saved) == d.FILES
        return {k: saved[k] for k in d.FILES}, dict.fromkeys(d.FILES, "a" * 64), {}

    monkeypatch.setattr(d.house, "evaluate", evaluate)
    return root, calls


def test_replay_never_resolves_an_executable_or_overwrites(rig, monkeypatch):
    root, calls = rig
    seal = d.run(root)
    assert calls == [k.encode() for k in d.SEQUENCE]
    monkeypatch.setattr(d.simulator, "target", pytest.fail)
    monkeypatch.setattr(d.simulator, "execute", pytest.fail)
    with pytest.raises(Invalid, match="ar369_new"):
        d.run(root)
    assert d.run(root, verify=seal) == seal
    with pytest.raises(Invalid):
        d.run(root, verify="0" * 64)


@pytest.mark.parametrize(
    "change",
    ["exchange", "top", "missing", "extra", "mode", "link", "summary", "policy"],
)
def test_replay_rejects_mixed_archives_and_source_drift(rig, monkeypatch, change):
    root, _ = rig
    seal = d.run(root)
    out = root / d.FOLDER
    a, b = [out / k for k in d.FILES[:2]]
    if change == "exchange":
        first = a.read_bytes()
        a.write_bytes(b.read_bytes())
        b.write_bytes(first)
    elif change == "top":
        (out / d.INDEX).write_bytes(b"{}")
    elif change == "missing":
        a.unlink()
    elif change == "extra":
        (out / "surplus").touch(mode=0o600)
    elif change == "mode":
        a.chmod(0o640)
    elif change == "link":
        os.link(a, root / "extra")
    elif change == "summary":
        (out / d.REPORT).write_bytes(b"{}")
    else:
        monkeypatch.setattr(d, "_source", lambda: dict(driver="b" * 40))
    with pytest.raises(Invalid):
        d.run(root, verify=seal)


def test_abort_after_eleven_receipts_publishes_nothing(rig, monkeypatch):
    root, calls = rig
    invoke = d.simulator.execute

    def last(*args):
        raw = invoke(*args)
        if len(calls) == 12:
            raise Invalid("stopped")
        return raw

    monkeypatch.setattr(d.simulator, "execute", last)
    with pytest.raises(Invalid, match="stopped"):
        d.run(root)
    assert len(calls) == 12 and not list(root.iterdir())


def test_source_or_grid_change_before_store_blocks_publication(rig, monkeypatch):
    root, _ = rig
    seq = iter([0, 0, 1])
    monkeypatch.setattr(d, "_snapshot", lambda r: next(seq))
    with pytest.raises(Invalid, match="ar369_changed"):
        d.run(root)
    assert not list(root.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--acquire", "--acquire"],
        ["--acquire", "--verify", "a"],
        ["--verify", "x", "--verify", "y"],
        ["--ver", "x"],
    ],
)
def test_closed_modes_do_not_enter_driver(monkeypatch, capsys, args):
    monkeypatch.setattr(d, "run", pytest.fail)
    try:
        result = d.main(["do-not-disclose", *args])
    except SystemExit as exc:
        result = exc.code
    assert result == 2
    out, err = capsys.readouterr()
    assert not out and err and "do-not-disclose" not in err
