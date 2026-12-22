"""AR380. Bind the frozen clocks to one new report, then reproduce it."""

from copy import deepcopy
import json

import pytest

import array_meter_run as d
from experiment import Invalid
from hybrid_run import encode, sha


def panel(reserve, blocked):
    n, clear, two = (11200, 4512, 248) if reserve else (1392, 162, 14)
    obs = dict(
        n=n,
        clear=clear,
        two=two,
        incomplete_wave=0,
        margin_ms={"800": two},
        delays={"640": dict(strict_lost=0, strict=two)},
    )
    totals = dict.fromkeys(d.score._VETO, 0)
    totals.update(
        n=1400 if reserve else 696,
        vetoed=int(blocked),
        shift_source_gained=int(blocked),
    )
    return dict(
        chronologies=dict(all=dict(all=obs)),
        any_run=dict(all=dict(all=totals, off_here=dict(critical=3))),
        by_run=dict.fromkeys(range(8 if reserve else 2), {}),
        veto={"shift_source_gained": 1} if blocked else {},
    )


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    x = [1, 2, 3]
    y = [4, 5]
    proof = dict(positions=sha(encode(x + y)))
    monkeypatch.setattr(d, "POSITIONS", proof["positions"])
    monkeypatch.setattr(d, "PROOF", sha(encode(proof)))
    calls = []

    def measure(r):
        assert r == root
        calls.append(True)
        return x, y, proof

    monkeypatch.setattr(d.data, "measure", measure)
    monkeypatch.setattr(d, "_snapshot", lambda r: (1, 2))
    monkeypatch.setattr(d, "_source", lambda: dict(driver="a" * 40))
    monkeypatch.setattr(
        d.score, "report", lambda rows, reserve: panel(reserve, reserve)
    )
    return root, calls, proof


def test_reserve_veto_and_reconstruction_without_overwrite(run):
    root, calls, _ = run
    pin = d.run(root)
    saved = json.loads(d.stage.locked(root / d.FOLDER / d.FILE, pin))
    assert saved["veto"] and not saved["tune"]["veto"]
    assert saved["synthetic_only"] and not any(
        saved[k]
        for k in (
            "automatic_promotion",
            "physical_actions_measured",
            "real_time_measured",
            "production_authorized_by_report",
            "live_causality_proven",
            "independent_validation",
        )
    )
    with pytest.raises(Invalid, match="ar380_exists"):
        d.run(root)
    with pytest.raises(Invalid):
        d.run(root, "f" * 64)
    assert len(calls) == 1 and d.run(root, pin) == pin and len(calls) == 2


@pytest.mark.parametrize(
    "cause", ["code", "snapshot", "proof", "positions", "files", "veto", "oversize"]
)
def test_drift_cannot_become_another_successful_measurement(run, monkeypatch, cause):
    root, _, proof = run
    pin = d.run(root)
    folder = root / d.FOLDER
    original = (folder / d.FILE).read_bytes()
    if cause == "code":
        monkeypatch.setattr(d, "_source", lambda: dict(driver="b" * 40))
    if cause == "snapshot":
        reads = iter([0, 1])
        monkeypatch.setattr(d, "_snapshot", lambda r: next(reads))
    if cause == "proof":
        proof["other"] = True
    if cause == "positions":
        monkeypatch.setattr(d, "POSITIONS", "a" * 64)
    if cause == "files":
        (folder / "extra").touch()
    if cause == "veto":
        monkeypatch.setattr(
            d.score, "report", lambda rows, reserve: panel(reserve, False)
        )
    if cause == "oversize":
        monkeypatch.setattr(d.stage, "LIMIT", 64)
    with pytest.raises(Invalid):
        d.run(root, pin)
    assert (folder / d.FILE).read_bytes() == original


@pytest.mark.parametrize(
    "case",
    ["size", "hist", "critical", "mask", "veto", "union", "order", "change", "late"],
)
def test_aggregate_and_case_conservation(monkeypatch, case):
    p = panel(False, True)
    t = p["chronologies"]["all"]["all"]
    if case == "size":
        t["n"] -= 1
    if case == "hist":
        t["margin_ms"]["0"] = 1
    if case == "critical":
        p["any_run"]["all"]["off_here"]["critical"] = 2
    if case == "mask":
        t["two"] = True
    if case == "veto":
        p["veto"].clear()
    if case == "union":
        p["any_run"]["all"]["all"]["vetoed"] = 0
    if case == "order":
        p["by_run"].pop(1)
    if case == "late":
        t["delays"]["640"]["strict_lost"] = 1

    def report(rows, *, reserve):
        assert not reserve
        if case == "change":
            rows.reverse()
        return deepcopy(p)

    monkeypatch.setattr(d.score, "report", report)
    with pytest.raises(Invalid, match="ar380_(score|totals|union)"):
        d._summary([1, 2], False)


@pytest.mark.parametrize(
    "args", [["--acquire", "--acquire"], ["--verify", "x", "--verify", "x"]]
)
def test_exactly_one_mode(args, capsys, monkeypatch):
    monkeypatch.setattr(d, "run", pytest.fail)
    assert d.main([".", *args]) == 2
    assert capsys.readouterr().err == "AR380 experiment failed\n"
