"""AR380. Bind the frozen clocks to one new report, then reproduce it."""

from copy import deepcopy
import json

import pytest

import array_meter_run as d
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_meter_score import _clear, _rows


def _invented(reserve, blocked):
    """Keep the calibrated counts, but invent every clock and shift."""
    rows = _rows(reserve)
    clear, two = (4512, 248) if reserve else (162, 14)
    for i, row in enumerate(rows[:clear]):
        # Three different mixtures at indices 8..13, both chronologies.
        winner = int(not reserve and 8 <= i < 14)
        _clear(row, winner, 7 if i < two else 3, margin=800 + 40 * (i % 3))
    if blocked:
        # Two chronologies of one mixture, with the same new objection.
        start = 248 if reserve else 24
        for row in rows[start : start + 2]:
            row["clock"]["offsets"]["early1"] = 7
    return rows


@pytest.fixture(scope="module")
def grids():
    return _invented(False, False), _invented(True, True)


@pytest.fixture
def run(tmp_path, monkeypatch, grids):
    root = tmp_path.resolve()
    root.chmod(0o700)
    x, y = grids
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
    return root, calls, proof


def test_reserve_veto_and_reconstruction_without_overwrite(run):
    root, calls, _ = run
    pin = d.run(root)
    saved = json.loads(d.stage.locked(root / d.FOLDER / d.FILE, pin))
    assert saved["veto"] and not saved["tune"]["veto"]
    assert saved["reserve"]["veto"] == {"shift_source_gained": 1}
    assert saved["reserve"]["chronologies"]["all"]["all"]["vetoed"] == 2
    assert saved["reserve"]["any_run"]["all"]["all"]["vetoed"] == 1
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
    with pytest.raises(Invalid, match="^ac7_seal$"):
        d.run(root, "f" * 64)
    assert len(calls) == 1 and d.run(root, pin) == pin and len(calls) == 2


@pytest.mark.parametrize(
    "cause,reason",
    [
        ("code", "ar380_repeat"),
        ("snapshot", "ar380_change"),
        ("proof", "ar380_acquisition"),
        ("positions", "ar380_acquisition"),
        ("files", "ar380_files"),
        ("veto", "ar380_union"),
        ("oversize", "ea2_input"),
    ],
)
def test_drift_cannot_become_another_successful_measurement(
    run, monkeypatch, cause, reason
):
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
        (folder / "extra").touch(mode=0o600)
    if cause == "veto":
        original_report = d.score.report

        def clear_veto(rows, *, reserve):
            result = original_report(rows, reserve=reserve)
            result["veto"] = {}
            return result

        monkeypatch.setattr(d.score, "report", clear_veto)
    if cause == "oversize":
        monkeypatch.setattr(d.stage, "LIMIT", 64)
    with pytest.raises(Invalid, match="^" + reason + "$"):
        d.run(root, pin)
    assert (folder / d.FILE).read_bytes() == original


@pytest.mark.parametrize("cause,error", [("driver", "change"), ("offset", "support")])
def test_interrupted_acquisition_has_no_summary(run, monkeypatch, grids, cause, error):
    root, _, _ = run
    if cause == "driver":
        revisions = iter(("a" * 40, "b" * 40))
        monkeypatch.setattr(d, "_source", lambda: dict(driver=next(revisions)))
    else:
        x, y = deepcopy(grids)
        y[4511]["clock"]["offsets"]["early3"] = None
        proof = dict(positions=sha(encode(x + y)))
        monkeypatch.setattr(d, "POSITIONS", proof["positions"])
        monkeypatch.setattr(d, "PROOF", sha(encode(proof)))
        monkeypatch.setattr(d.data, "measure", lambda r: (x, y, proof))
    with pytest.raises(Invalid, match="^ar380_" + error + "$"):
        d.run(root)
    assert not (root / d.FOLDER).exists()


@pytest.fixture(scope="module")
def measured():
    rows = _invented(False, True)
    return rows, d.score.report(rows, reserve=False)


@pytest.mark.parametrize(
    "case,error",
    [
        ("size", "totals"),
        ("hist", "totals"),
        ("critical", "totals"),
        ("mask", "counts"),
        ("veto", "union"),
        ("union", "union"),
        ("order", "score"),
        ("change", "score"),
        ("late", "totals"),
        ("false_zero", "counts"),
        ("float", "counts"),
        ("negative", "counts"),
        ("hist_bool", "counts"),
        ("compensated", "totals"),
        ("by_run", "totals"),
        ("group", "totals"),
        ("missing", "support"),
        ("offset", "support"),
        ("trim", "support"),
        ("veto_multiplicity", "union"),
        ("mixed", "union"),
        ("reason", "union"),
        ("veto_type", "counts"),
    ],
)
def test_aggregate_and_case_conservation(monkeypatch, measured, case, error):
    original, pristine = measured
    rows, p = deepcopy(original), deepcopy(pristine)
    t = p["chronologies"]["all"]["all"]
    u = p["any_run"]["all"]["all"]
    hist = t["margin_ms"]
    if case == "size":
        t["n"] -= 1
    if case == "hist":
        hist["0"] += 1
    if case == "critical":
        p["any_run"]["all"]["off_here"]["critical"] = 2
    if case == "mask":
        t["incomplete_wave"] = False
    if case == "veto":
        p["veto"].clear()
    if case == "union":
        u["vetoed"] = 0
    if case == "order":
        p["by_run"]["2_forward"] = p["by_run"].pop("0_reverse")
    if case == "late":
        t["delays"]["640"]["strict_lost"] = 1
    if case == "false_zero":
        t["delays"]["640"]["strict_lost"] = False
    if case == "float":
        u["n"] = 696.0
    if case == "negative":
        hist["800"] += 1
        hist["0"] = -1
    if case == "hist_bool":
        hist["0"] = False
    if case == "compensated":
        hist["800"] -= 1
        hist["840"] += 1
    if case == "by_run":
        p["by_run"]["0_reverse"]["gain"]["all"]["two"] -= 1
    if case == "group":
        p["any_run"]["impact"]["request"]["clear_other"] -= 1
    if case == "missing":
        del p["by_run"]["0_reverse"]["clear"]["request"]["offsets"]["early2"]
    if case == "offset":
        t["offsets"]["early3"]["supported"] -= 1
    if case == "trim":
        p["any_run"]["all"]["off_here"]["offsets"]["late0"]["vs_trim_compared"] -= 1
    if case == "veto_multiplicity":
        u["vetoed"] = 2
    if case == "mixed":
        # Self-consistent empty headline, despite an actual new source vote.
        p["veto"] = {}
        u["vetoed"] = u["shift_source_gained"] = 0
    if case == "reason":
        p["veto"] = {"trim_source_gained": 1}
        u["trim_source_gained"] = 1
        u["shift_source_gained"] = 0
    if case == "veto_type":
        u["vetoed"] = True

    def report(items, *, reserve):
        assert not reserve and items is rows
        if case == "change":
            items.reverse()
        return p

    monkeypatch.setattr(d.score, "report", report)
    with pytest.raises(Invalid, match="^ar380_" + error + "$"):
        d._summary(rows, False)


@pytest.mark.parametrize(
    "reserve,i,key",
    [
        (False, 0, "late1"),
        (False, 8, "early0"),
        (False, 8, "trim"),
        (False, 161, "early3"),
        (True, 8, "late1"),
        (True, 16, "early2"),
        (True, 24, "trim"),
        (True, 4511, "early3"),
    ],
)
def test_an_unavailable_shift_is_not_a_measurement(grids, reserve, i, key):
    rows = deepcopy(grids[reserve])
    assert key in rows[i]["clock"]["offsets"]
    rows[i]["clock"]["offsets"][key] = None
    with pytest.raises(Invalid, match="^ar380_support$"):
        d._summary(rows, reserve)


def test_loss_with_support_is_a_reportable_veto_and_a_clean_reserve_is_not_a_failure(
    grids,
):
    rows = deepcopy(grids[0])
    rows[8]["clock"]["offsets"]["early0"] = 3
    report = d._summary(rows, False)
    assert report["veto"] == {"shift_critical_lost": 1}
    assert (
        report["chronologies"]["all"]["off_here"]["offsets"]["early0"]["critical_lost"]
        == 1
    )
    assert d._summary(_invented(True, False), True)["veto"] == {}


@pytest.mark.parametrize(
    "args", [["--acquire", "--acquire"], ["--verify", "x", "--verify", "x"]]
)
def test_exactly_one_mode(args, capsys, monkeypatch):
    monkeypatch.setattr(d, "run", pytest.fail)
    assert d.main([".", *args]) == 2
    assert capsys.readouterr().err == "AR380 experiment failed\n"
