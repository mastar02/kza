"""RV416. Synthetic proofs only, no native work or priority change."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import parallel_run as run
import priority_result as pr
from test_parallel_run import _trial


def _audit(target=19):
    return dict(caller_nice=13, target_nice=target, before=5, after=9, new=4)


def _result(i=1, target=19):
    bound, n, rows, clocks, cost = _trial(i)
    return run._receipt(pr.bind(bound, target), n, rows, clocks, cost)


@pytest.mark.parametrize(
    "audit",
    [
        None,
        {},
        dict(_audit(), pid=4),
        _audit(13),
        dict(_audit(), target_nice=19.0),
        dict(_audit(), caller_nice=19),
        dict(_audit(), before=True),
        dict(_audit(), before=0, after=4),
        dict(_audit(), new=0, after=5),
        dict(_audit(), new=5),
        dict(_audit(), after=10),
    ],
)
def test_binds_census_and_target(audit):
    with pytest.raises(Invalid, match="rv416_audit"):
        pr.augment(_result(), audit)


@pytest.mark.parametrize("value", [True, 13.0, 19.0, 12, 18, 20, "19"])
def test_target_guard_before_sampling(tmp_path, value):
    with pytest.raises(Invalid, match="rv394_arguments"):
        run._run(tmp_path, [None] * 4, "control", 1, [], value)


def test_native_overhang_and_undelivered_output_veto_even_at_22():
    bound, n, rows, times, cost = _trial()
    times[3]["ns"] += 1
    times[4] = None
    rows[3]["marks"] = rows[4]["marks"] = None
    obs = run._receipt(pr.bind(bound, 19), n, rows, times, cost)
    assert obs["report"]["veto"] == []
    added = pr.augment(obs, _audit())
    assert added["veto"] == ["late", "missing", "reference"]
    assert added["deadline"]["residual_ns"]["total"] == 1
    assert obs["report"]["veto"] == []


def test_cannot_audit_idle_reader():
    bound, n, rows, times, cost = _trial()
    for row in rows:
        row["marks"] = None
    obs = run._receipt(pr.bind(bound, 13), n, rows, [None] * 24, cost)
    with pytest.raises(Invalid, match="rv416_empty"):
        pr.augment(obs, _audit(13))


def _sessions(root, monkeypatch, *, medians=(501, 520, 499, 500), change=False):
    root.chmod(0o700)
    monkeypatch.setattr(run, "_offline", lambda: None)
    monkeypatch.setattr(run, "_identity", lambda *_: _trial()[0])

    def measure(_root, samples, i, nice):
        assert len(samples) == 24 and nice in (13, 19)
        _, _, rows, clocks, cost = _trial(i)
        for row in rows:
            row["B"]["ns"] = (
                row["A"]["ns"] + medians[(nice == 19) * 2 + i - 1] * 1_000_000
            )
        if change and nice == 19 and i == 2:
            rows[0]["marks"] = [2, 0, 1, 2]
        cost["wall_ns"] = sum(r[k]["ns"] for r in rows for k in "AB")
        return rows, clocks, cost, _audit(nice)

    monkeypatch.setattr(run, "_measure", measure)
    paths = [None] * 4
    pins = []
    for nice in (13, 19):
        (root / f"rv416-demo-{nice}").mkdir(mode=0o700)
        for i in (1, 2):
            pins.append(run.run(root, paths, "demo", i, [], target=nice))
    return (root, paths, "demo", pins)


@pytest.mark.parametrize(
    "medians,reasons,changes",
    [
        ((501, 520, 499, 500), [], [-2, -20]),
        ((501, 520, 501, 500), ["candidate_warm_delta", "no_reduction"], [0, -20]),
        ((550, 520, 501, 500), ["candidate_warm_delta"], [-49, -20]),
        ((492, 520, 499, 500), ["no_reduction"], [7, -20]),
    ],
)
def test_rebuild_paired_costs(tmp_path, monkeypatch, medians, reasons, changes):
    args = _sessions(tmp_path.resolve(), monkeypatch, medians=medians)
    result = pr.compare(*args)
    assert result["veto"] == reasons and result["synthetic_only"]
    assert not result["production_authorized_by_report"]
    assert result["change_ns"] == [v * 1_000_000 for v in changes]
    assert result["control"]["veto"] == ["warm_delta"]
    assert result["candidate"]["counts"]["same"] == 24
    assert result["control"]["common"] == result["candidate"]["common"]
    assert result["control"]["replicas"][0]["audit"] == _audit(13)
    assert result["candidate"]["replicas"][1]["audit"] == _audit(19)


def test_non_cost_drift_is_a_veto(tmp_path, monkeypatch):
    args = _sessions(tmp_path.resolve(), monkeypatch, change=True)
    result = pr.compare(*args)
    assert result["candidate"]["counts"]["changed"] == 1
    assert set(result["veto"]) == {
        "candidate_rv377",
        "candidate_replicas",
        "candidate_reference",
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(veto=["none"]),
        lambda d: d["audit"].update(target_nice=13),
        lambda d: d["deadline"].update(late=1),
        lambda d: d["identity"].pop("priority_plan"),
        lambda d: d["report"].update(veto=["warm_delta"]),
        lambda d: d.update(extra={}),
    ],
)
def test_rehashed_tampering_fails(tmp_path, monkeypatch, mutate):
    root, paths, series, pins = _sessions(tmp_path.resolve(), monkeypatch)
    report = root / "rv416-demo-19" / "pass-2.json"
    data = run.store.record(report.read_bytes(), "example")
    forged = deepcopy(data)
    mutate(forged)
    report.write_bytes(encode(forged))
    pins[-1] = sha(encode(forged))
    with pytest.raises(Invalid):
        pr.compare(root, paths, series, pins)


def test_seals_keep_directions_and_priorities_separate(tmp_path, monkeypatch):
    root, paths, series, pins = _sessions(tmp_path.resolve(), monkeypatch)
    a, b, c, d = pins
    for bad in ([b, a, c, d], [a, b, d, c], [c, d, a, b], [a, b, c], [a, b, a, b]):
        with pytest.raises(Invalid):
            pr.compare(root, paths, series, bad)
