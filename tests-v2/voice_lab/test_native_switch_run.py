"""Replay WT277 on an artificial WT102 inventory with a sealed fake router."""

from copy import deepcopy
import logging
import os

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import native_switch_run as m
import test_cross_reader_run as fixture
import test_native_switch_score as samples
from transfer_router import key

training, observations, cases = samples.training, samples.observations, samples.cases
vd54, design, trial, lab, pair = (
    fixture.vd54,
    fixture.design,
    fixture.trial,
    fixture.lab,
    fixture.pair,
)
grid = samples.grid


@pytest.fixture
def synthetic(pair, monkeypatch):
    monkeypatch.setattr(m, "_source", lambda *_: pair.identity)
    pair.folder = pair.root / "wt277-native-vd54"
    pair.argv = (*pair.args, "vd54", m.cr.WT102)
    return pair


def test_empty_native_population_rechecks_all_exclusions_and_preserves_seal(
    synthetic, capsys
):
    t = synthetic
    pin = m.run(*t.argv)
    path = t.folder / m.cs.ft97.SUMMARY
    raw = path.read_bytes()
    report = m.cs.store.record(raw, "fixture")
    assert pin == sha(raw) and report["primary"]["comparison"] == m.cr.WT102
    assert report["native"]["texts"] == 0 and not report["room_scored"]
    assert report["plan"] == m.PLAN and report["panel"]["distinct_native"] == 0
    assert all(report[k] is v for k, v in m.score.FLAGS.items())
    for name, row in report["panel"]["reviews"].items():
        assert name in m.FT59 and row["subsets"]["request"]["n"] == 120
        assert row["subsets"]["all"]["failed"] == 4
        for arm in row["arms"].values():
            assert arm["veto"] == ["no_held_off_gain"]
    assert b"Nexa" not in raw and b"UNUSED" not in raw and b'"text":' not in raw
    assert not any(k.encode() in raw for k in t.pcm)
    with pytest.raises(Invalid, match="^wt277_exists$"):
        m.run(*t.argv)
    args = [*map(str, t.argv), "--verify", pin]
    assert m.main(args) == 0 and capsys.readouterr() == (pin + "\n", "")
    assert t.historical == list(t.specs) * 2
    assert len(t.rechecked) == 2
    assert m.main([*args, "--verify", pin]) == 1
    assert capsys.readouterr() == ("", "wt277_invalid\n")
    changed = encode(dict(report, physical_actions_measured=True))
    path.write_bytes(changed)
    with pytest.raises(Invalid, match="^wt277_verify$"):
        m.run(*t.argv, verify=sha(changed))
    assert path.read_bytes() == changed


@pytest.mark.parametrize(
    "which",
    [
        "comparison",
        "suite",
        "inventory",
        "primary",
        "source",
        "review",
        "panel",
        "reads",
    ],
)
def test_no_publication_after_single_failed_binding(synthetic, monkeypatch, which):
    t = synthetic
    if which == "comparison":
        t.argv = (*t.args, "vd54", "d" * 64)
    if which == "suite":
        t.argv = (*t.args, "vd86", m.cr.WT102)
    if which == "inventory":
        t.ordered = False
    if which == "source":
        source = iter([t.identity, None])
        monkeypatch.setattr(m, "_source", lambda *_: next(source))
    if which == "primary":
        monkeypatch.setattr(m.cs.prior, "run", lambda *_, **kw: "c" * 64)
    if which in ("panel", "reads", "review"):
        orig = m.score.report

        def change(*args):
            result = orig(*args)
            if which == "reads":
                args[-2]["q17"][0]["injected"] = None
            if which == "panel":
                result["production_authorized_by_report"] = True
            if which == "review":
                t.specs = ()
            return result

        monkeypatch.setattr(m.score, "report", change)
        if which == "review":

            def recheck(root, source, specs):
                if specs != t.specs:
                    raise Invalid("injected")

            monkeypatch.setattr(m.cr.alt, "_recheck", recheck)
    with pytest.raises(Invalid):
        m.run(*t.argv)
    assert not os.path.lexists(t.folder)


@pytest.mark.parametrize(
    "error", [ValueError("synthetic-canary"), Invalid("synthetic-canary")]
)
def test_api_suppresses_errors_raised_in_another_context(monkeypatch, error):
    def bad(*args):
        raise error

    monkeypatch.setattr(m, "_run", bad)
    try:
        raise OSError("caller's-canary")
    except OSError:
        with pytest.raises(Invalid, match="^wt277_invalid$") as err:
            m.run(None, None, None, None)
    assert err.value.__context__ is err.value.__cause__ is None
    assert err.value.__traceback__.tb_next.tb_next is None


def test_verify_plan_identity_and_dependency_locations(monkeypatch):
    stub = (((1, 2), dict(runner="synthetic")), ({}, {}), ())
    monkeypatch.setattr(m.cr, "_source", lambda *_: stub)
    identity = m._source(None, None)
    assert identity[0][1]["wt277"]["native_switch_run.py"] == m.cs.exp.digest(
        m.Path(m.__file__)
    )
    assert len(identity[0][1]["wt277"]) == 6
    monkeypatch.setattr(m.score, "rules", None)
    with pytest.raises(Invalid, match="^wt277_sources$"):
        m._source(None, None)


def test_only_native_readings_reach_scorer(grid, monkeypatch):
    _, slots, pcm, layout, tapes, receipts, _, readings, alternate = grid
    full = deepcopy(readings)
    k_extra = sha(b"unrelated")
    pcm[k_extra] = next(iter(pcm.values()))
    for name, (a, b) in full.items():
        a[k_extra] = dict(text="", status="empty", tokens=1 if name == "q17" else None)
        b.clear()
        b.update(reversed(a.items()))
    alternate[key("")] = samples.samples._receipt("")
    review = dict(readings=sha(encode(full)), proposals=sha(encode(alternate)))
    monkeypatch.setattr(m.cr, "_review", lambda *_: (full, alternate, review))
    monkeypatch.setattr(m.cr.alt, "_recheck", lambda *_: None)
    projected, selected, _, confirm = m._vd54(
        None, None, (None, (None,), None), (slots, pcm, layout), receipts
    )
    assert selected.keys() == {key(samples.rescue.OFF)}
    assert all(k_extra not in col for pair in projected.values() for col in pair)
    confirm()
    alternate.clear()
    with pytest.raises(Invalid, match="^wt277_ft56$"):
        confirm()


@pytest.mark.parametrize("missing", [True, False])
def test_ba1_rechecks_full_readers_and_never_routes_absences(
    grid, monkeypatch, missing
):
    reads = grid[-2]
    calls = []

    def feed(root, *args):
        assert args[-1] == m.FT59
        cols = deepcopy(reads)
        if missing:
            for pair in cols.values():
                for col in pair:
                    for k in col:
                        col[k] = None
        return cols, dict(attempt=len(calls))

    monkeypatch.setattr(m.peers, "load", feed)

    def inspect(root, binary, pin, actual):
        assert not missing and pin == m.cs.BINARY and actual == reads
        return grid[-1]

    monkeypatch.setattr(m.cr.score.router, "inspect", inspect)
    _, observed, _, recheck = m._ba1(None, None, grid[1:4])
    assert observed == ({} if missing else grid[-1])
    recheck()
    calls.append(1)
    with pytest.raises(Invalid, match="^wt277_ft59$"):
        recheck()


@pytest.mark.parametrize(
    "exception,rc", [(ValueError("synthetic-canary"), 1), (KeyboardInterrupt(), 130)]
)
def test_no_paths_or_exception_details_cli(monkeypatch, capsys, exception, rc):
    def error(**args):
        raise exception

    monkeypatch.setattr(m, "run", error)
    old = os.umask(0o027)
    level = logging.root.manager.disable
    try:
        assert m.main(["/private", "/binary", "ba1", "a" * 64]) == rc
        assert capsys.readouterr() == ("", "wt277_invalid\n" if rc == 1 else "")
        assert logging.root.manager.disable == level
    finally:
        seen = os.umask(old)
    assert seen == 0o027
