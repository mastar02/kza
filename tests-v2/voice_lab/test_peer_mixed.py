"""HF15 replay and cross-window accounting. Deterministic doubles only."""

from collections import Counter
from types import SimpleNamespace as Obj

import pytest

from experiment import Invalid
from hybrid_run import sha
import peer_mixed as m
from peer_phase_events import Check


def test_every_schedule_disjoint_and_causal_in_the_registered_grid():
    assert len(set(m.BANDS.values())) == len(m.BANDS) == 14
    for name, bands in m.BANDS.items():
        assert len(bands) == 100
        extras = m._plans(bands)
        if name in ("floor", "soft", "full", "interruption"):
            assert extras == dict(edge=(), joint=())
    assert m._plans(m.BANDS["alternate"]) == dict(
        edge=(25, 50, 75), joint=(25, 50, 75, 100)
    )
    assert m._plans(m.BANDS["isolated"])["edge"] == (51,)


def test_new_contact_in_already_positive_control():
    t = m._one(Obj(length=0, lookup=lambda _: Check(True)), 0, m.BANDS["isolated"])
    assert t["current_control_hit"] == t["edge_control_hit"] == 1
    assert t["edge_new_control_hit"] == 0 and t["edge_extra_outside_windows"] == 1
    row = m._summary(t)
    assert row["current"]["control_hit"] == 1 and row["edge"]["hit"] == 0


def test_positive_unscored_tail_is_outside():
    trial = Obj(length=1000, lookup=lambda _: Check(True))
    t = m._one(trial, m.ev.N - m.ev.TAIL, m.BANDS["alternate"])
    assert t["edge_tail_only"] == 1
    assert t["edge_extra_outside_windows"] == 2
    assert t["edge_hit"] == 1


def test_missing_result_never_negative():
    with pytest.raises(Invalid):
        m._one(Obj(length=0, lookup=lambda _: Check(None)), 0, m.BANDS["floor"])


@pytest.mark.parametrize(
    "name",
    [
        "current_unavailable",
        "joint_gained_incomplete",
        "edge_lost",
        "edge_later",
        "controls",
        "current_no_contact",
        "joint_mixed",
    ],
)
def test_corrupted_totals(name):
    t = m._one(Obj(length=5000, lookup=lambda _: Check(True)), 0, m.BANDS["soft"])
    assert m._summary(t)["events"] == 1
    t[name] += 1
    with pytest.raises(Invalid):
        m._summary(t)


def test_strata_are_not_additive():
    table = m._Table()
    t = Counter(m._one(Obj(length=1, lookup=lambda _: Check(True)), 0, m.BANDS["soft"]))
    table.add(t, bounds="whole", profile="near")
    table.add(t, bounds="whole")
    with pytest.raises(Invalid):
        table.report()


@pytest.mark.parametrize(
    "item,bounds,result",
    [
        (0, "whole", "requests"),
        (1, "whole", "requests"),
        (1, "left", "partial"),
        (56, "whole", "other"),
        (18, "right", "partial"),
        (-1, "control", "controls"),
    ],
)
def test_partitions(item, bounds, result):
    assert m._group(item, bounds) == result


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "hf15-local"
    calls = []

    def engine(model):
        calls.append(model)
        return "session", m.phase.ORT

    def measure(catalog, pool):
        assert pool.session == "session" or pool.prior == bytes(m.phase.STRIDE)
        pool.scores.extend(bytes(m.phase.STRIDE))
        return dict(cost={"peaks": sha(pool.scores)})

    monkeypatch.setattr(m.phase.hf, "_engine", engine)
    monkeypatch.setattr(m, "_measure", measure)
    monkeypatch.setattr(m, "_inputs", lambda _: ({"fit": False}, "stamp", "model"))
    monkeypatch.setattr(m.phase, "_catalog", lambda _: "corpus")
    monkeypatch.setattr(m, "_sources_unchanged", lambda *_: None)
    return root, out, calls


def test_replay_never_opens_an_engine(run):
    root, out, calls = run
    pin = m.run(root, out)
    assert m.run(root, out, pin) == pin and calls == ["model"]
    with pytest.raises(Invalid):
        m.run(root, out)
    assert calls == ["model"]


@pytest.mark.parametrize("part", [m.REPORT, m.PEAKS, "unknown"])
def test_reject_mixed_or_malformed(run, part):
    root, out, calls = run
    pin = m.run(root, out)
    (out / part).write_bytes(b"broken")
    with pytest.raises(Invalid):
        m.run(root, out, pin)
    assert calls == ["model"]


@pytest.mark.parametrize("kind", ["before", "after", "wav", "runtime", "interrupted"])
def test_never_publish_partial(run, kind, monkeypatch):
    root, out, calls = run
    if kind == "runtime":
        monkeypatch.setattr(m.phase.hf, "_engine", lambda _: ("other", "1.0"))
    elif kind == "wav":
        monkeypatch.setattr(
            m, "_sources_unchanged", lambda *_: m.require(False, "changed")
        )
    elif kind == "interrupted":

        def cut(*_):
            raise KeyboardInterrupt

        monkeypatch.setattr(m, "_measure", cut)
    else:
        steps = iter([({}, "stamp", "model"), ({}, "new", "model")])
        monkeypatch.setattr(m, "_inputs", lambda _: next(steps))
        if kind == "before":
            out = root / "wrong"
    assert m.main([str(root), str(out)]) == 1
    assert not out.exists()
    if kind == "before":
        assert not calls
