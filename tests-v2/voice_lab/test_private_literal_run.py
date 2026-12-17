"""WN10-R. Adversarial receipt tests without an inference runtime."""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import private_literal_run as w


@dataclass
class Reading:
    samples: int
    label: int
    band: int


@pytest.fixture
def tiny(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(w.data, "SIZE", 3)
    slots = []
    for i, part in enumerate(("ba15", "wn4v", "fj1")):
        clip = np.full(5120, i / 32768, dtype="<f4")
        slots.append((part, 2, w.data.prior.inputs.key(clip), clip))
    raw = [
        [[part, pos, pin, len(clip)], vote, t]
        for (part, pos, pin, clip), vote, t in zip(
            slots, [[2, 2], [1, 3], [0, 0]], [w.LIMIT_NS, 1000000, 2000000], strict=True
        )
    ]
    return SimpleNamespace(
        root=root, slots=slots, refs=[[2, 1], [1, 3], [4, 1]], raw=raw
    )


def report(tiny, i=1):
    return w._report({"test": "v1"}, tiny.slots, tiny.refs, tiny.raw, i, 15)


def test_two_orders_and_timing_separate_from_votes(tiny):
    a = report(tiny)
    assert a["cold_ns"] == w.LIMIT_NS and a["warm_expired"] == 0
    assert a["warm_ms"] == dict(n=2, p50=1.0, p95=2.0, p99=2.0)
    assert a["differences"] == dict(changed_1=1, changed_2=1, changed_3=0)
    assert a["needs_analysis"] and not a["independent_validation"]
    assert a["counts"]["old_1"] == 3 and a["counts"]["new_1"] == 2
    b = deepcopy(report(tiny, 2))
    assert b["cold_ns"] == 2000000 and b["warm_expired"] == 1
    assert w._check_pair([a, b]) == a["semantic_sha256"]
    tiny.raw[0][1] = [2, 1]
    assert not report(tiny)["needs_analysis"]
    assert report(tiny)["semantic_sha256"] != b["semantic_sha256"]


@pytest.mark.parametrize(
    "bad",
    [
        "replica",
        "identity",
        "semantic_sha256",
        "counts",
        "order",
        "drop",
        "prediction",
        "differences",
    ],
)
def test_disagreeing_processes(tiny, bad):
    a, b = report(tiny), deepcopy(report(tiny, 2))
    if bad == "order":
        b["rows"].reverse()
    elif bad == "drop":
        b["rows"].pop()
    elif bad == "prediction":
        b["rows"][0][1][0] = 4
    elif bad == "replica":
        a["replica"] = True
    else:
        b[bad] = None
    with pytest.raises(Invalid):
        w._check_pair([a, b])


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (),
        [1],
        [0, 1],
        [1, 0],
        [1, -1],
        [5, 1],
        [2, 4],
        [True, 3],
        [2, 3.0],
        [3, 2, 0],
    ],
)
def test_only_closed_votes(tiny, bad):
    tiny.raw[0][1] = bad
    with pytest.raises(Invalid):
        report(tiny)
    with pytest.raises(Invalid):
        w._label(bad)


@pytest.mark.parametrize("bad", [True, 0, -1, 2**53, 1.0, None])
def test_resources_and_clocks(tiny, bad):
    with pytest.raises(Invalid):
        w._report({}, tiny.slots, tiny.refs, tiny.raw, 1, bad)
    tiny.raw[0][2] = bad
    with pytest.raises(Invalid):
        report(tiny)


@pytest.mark.parametrize(
    "bad", ["drop", "order", "pos", "pin", "size", "type", "vote", "column"]
)
def test_bind_each_window(tiny, bad):
    row = tiny.raw[0]
    if bad == "drop":
        tiny.raw.pop()
    if bad == "order":
        tiny.raw.reverse()
    if bad == "pos":
        row[0][1] += 1
    if bad == "pin":
        row[0][2] = "e" * 64
    if bad == "size":
        row[0][-1] += 320
    if bad == "type":
        row[0][1] = 2.0
    if bad == "vote":
        tiny.refs[-1] = [0, 1]
    if bad == "column":
        row.append(3)
    with pytest.raises(Invalid):
        report(tiny)


def runner(tiny, monkeypatch):
    calls = []

    def vote(p):
        return [0.0, 0.01, 0.0, 0.0]

    def reader(n, values):
        return Reading(n, 2, 2)

    class Engine:
        def __init__(self, root):
            assert root == tiny.root / "assets" / "char"

        def evaluate(self, pcm, *, stop):
            assert not stop()
            calls.append(int(pcm[0] * 32768))
            return Reading(len(pcm), 2, 2)

    ml = SimpleNamespace(
        LiteralProbe=Engine, LiteralReading=Reading, _masses=vote, _reading=reader
    )
    monkeypatch.setattr(w.baseline, "masses", vote)
    monkeypatch.setattr(w, "_worker", lambda: (ml, dict(test=True)))
    monkeypatch.setattr(w, "_source", lambda: dict(review="x"))
    monkeypatch.setattr(w.exp, "source", lambda: dict(git="abc"))
    monkeypatch.setattr(
        w.data,
        "verified",
        lambda root, pin, i: (tiny.slots, [s[-1] for s in tiny.slots]),
    )
    monkeypatch.setattr(w.data.prior.front, "paths", lambda root: None)
    return ml, calls


def test_two_processes_publication_rebuild_no_inference(tiny, monkeypatch, capsys):
    ml, calls = runner(tiny, monkeypatch)
    opt = [str(tiny.root), "--inputs", "c" * 64]
    pins = []
    for n in (1, 2):
        assert w.main(opt + ["--replica", str(n)]) == 0
        pins.append(capsys.readouterr().out.strip())
        assert len(pins[-1]) == 64
        assert w.main(opt + ["--replica", str(n)]) == 2
        assert capsys.readouterr().err == "wn10_measure_failed\n"
    assert w.main(opt + ["--verify", *pins]) == 0
    assert len(capsys.readouterr().out.strip()) == 64
    assert w.main(opt + ["--verify", *pins[::-1]]) == 2
    assert capsys.readouterr().err == "wn10_measure_failed\n"
    assert calls == [0, 1, 2, 2, 1, 0]
    monkeypatch.setattr(w, "_source", lambda: dict(review="y"))
    assert w.main(opt + ["--verify", *pins]) == 2


@pytest.mark.parametrize(
    "bad", ["mass", "mutate", "label", "band", "count", "bool", "class"]
)
def test_reduction_matches_all_frozen_boundaries(tiny, monkeypatch, bad):
    ml, _ = runner(tiny, monkeypatch)
    if bad == "mass":
        ml._masses = lambda x: [0.0, 0.02, 0.0, 0.0]
    elif bad == "mutate":

        def change(x):
            x[0] = 7
            return w.baseline.masses(x)

        ml._masses = change
    else:
        ml._reading = lambda n, _: dict(
            label=Reading(n, 1, 2),
            band=Reading(n, 2, 1),
            count=Reading(n - 1, 2, 2),
            bool=Reading(True, 2, 2),
            **{"class": None},
        )[bad]
    with pytest.raises(Invalid):
        w._original(ml, tiny.slots[0], tiny.slots[0][-1])
