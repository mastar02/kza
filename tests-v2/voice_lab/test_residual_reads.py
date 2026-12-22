"""LP288. A sealed native comparison must not infer on replay or hide controls."""

from pathlib import Path
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import residual_reads as trial
import test_edge_inventory as signals
import test_edge_reads as edge

study = edge.study
F = signals.F


def test_fixed_links(tmp_path):
    assert (
        trial.exp.digest(Path(trial.__file__).with_name("RESIDUAL_READS.md"))
        == trial.PLAN
    )
    assert trial.TARGETS[0] == trial.prior.TARGETS[1] != trial.TARGETS[1]
    specs = trial._specs(tmp_path)
    assert tuple(specs) == ("vd54", "ba1", "vd86")
    pins = []
    for s, rows in specs.items():
        code, _, control, _ = trial.prior.identities()[s]
        assert [p.name for p, _ in rows] == [
            f"lp157-b{code}x",
            f"lp157-b{code}p",
            f"lp157-c{code}p",
        ]
        assert rows[0][1] == control
        pins.extend(h for _, h in rows)
    assert len(set(pins)) == 9 and all(signals.lab.digest(h) for h in pins)


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setitem(signals.lab.ft97.COUNTS, "ba1", 3)
    suite, slots, left, right, pcm = signals._data("ba1", 52)
    for i, n in enumerate((48, 49)):
        for side in (left, right):
            side[i]["arms"][1]["clips"][0]["end"] = (3 + n) * F
        right[i]["arms"][1]["clips"][0]["start"] = (3 + n - 50) * F
    return (
        (suite, slots, left, right),
        dict(candidate_vs_current=[0, 1], historical_drift=[2]),
        pcm,
    )


def test_join_includes_controls_and_preserves_the_tail(pair):
    call, changes, pcm = pair
    rows, drift = trial._join(*call, changes, pcm)
    assert [i for i, *_ in rows] == [0, 1]
    assert drift == [2] and "request" in rows[0][2] and "control" in rows[1][2]
    for i, _, _, parts in rows:
        a, b = parts.values()
        assert b["start"] == (i + 1) * F and b["end"] == a["end"]
        assert b["end"] - b["start"] == 64000
        assert pcm[b["key"]][(2 - i) * F :].tobytes() == pcm[a["key"]].tobytes()


@pytest.mark.parametrize(
    "change,code",
    [
        (dict(candidate_vs_current=[0]), "population"),
        (dict(candidate_vs_current=[0, True]), "indices"),
        (dict(candidate_vs_current=[1, 0]), "indices"),
        (dict(historical_drift=[-1]), "indices"),
        (dict(historical_drift=[3]), "indices"),
        (dict(historical_drift=["2"]), "indices"),
        (dict(historical_drift=[0, 0]), "indices"),
        (dict(historical_drift=[0]), "drift"),
        (dict(historical_drift=None), "indices"),
    ],
)
def test_join_never_discards_or_casts_indices(pair, change, code):
    call, changes, pcm = pair
    with pytest.raises(Invalid, match="^lp288_" + code + "$"):
        trial._join(*call, {**changes, **change}, pcm)


@pytest.fixture
def local(study, monkeypatch):
    call, groups, pcm, calls, *_ = study
    monkeypatch.setattr(trial, "_source", trial.lp._source)
    monkeypatch.setattr(trial, "_inputs", lambda root: (groups, pcm, {"vd86": [1]}))
    grid = trial.inventory(*call)
    assert not calls
    return (*call, grid), calls, call[0] / "lp288-float32"


def test_replay_without_inference(local, monkeypatch):
    args, calls, out = local
    pin = trial.run(*args)
    assert calls == list(trial.lp.reader.SCHEDULE)
    report = json.loads((out / "summary.json").read_bytes())
    assert report["synthetic_only"] is True
    assert report["production_authorized_by_report"] is False
    assert report["physical_actions_measured"] is False
    assert report["inventory"]["historical_drift"] == {"vd86": [1]}
    assert report["contrasts"]["ba1"]["forward"]["wla2"]
    assert report["contrasts"]["vd54"]["reverse"]["base"] is None

    def forbidden(*a):
        pytest.fail("repeated inference")

    monkeypatch.setattr(trial.lp.cpu, "_read", forbidden)
    assert trial.run(*args, verify=pin) == pin
    with pytest.raises(Invalid, match="^lp288_exists$"):
        trial.run(*args)


@pytest.mark.parametrize("field", tuple(trial.lp.FLAGS))
def test_flags_are_inert_before_read(local, monkeypatch, field):
    args, calls, out = local
    monkeypatch.setitem(trial.lp.FLAGS, field, not trial.lp.FLAGS[field])
    with pytest.raises(Invalid, match="^lp288_scope$"):
        trial.run(*args)
    assert not calls and not out.exists()


def test_missing_grid_prevents_read(local):
    args, calls, out = local
    with pytest.raises(Invalid, match="^lp288_grid$"):
        trial.run(*args[:-1], "2" * 64)
    assert not calls and not out.exists()


@pytest.mark.parametrize("change", ["seals", "inventory", "veto_any", "experiment"])
def test_resigning_the_wrong_report_is_insufficient(local, change):
    args, calls, out = local
    trial.run(*args)
    f = out / "summary.json"
    data = json.loads(f.read_bytes())
    data[change] = False if change != "veto_any" else not data[change]
    raw = encode(data)
    f.write_bytes(raw)
    with pytest.raises(
        Invalid, match="^lp288_" + ("seals" if change == "seals" else "verify") + "$"
    ):
        trial.run(*args, verify=sha(raw))
    assert len(calls) == 6


def test_opaque_failure_even_for_open_exception(monkeypatch, capsys):
    def fail(*a):
        raise Invalid("path not for logs")

    monkeypatch.setattr(trial, "inventory", fail)
    assert trial.main(["/fake", "/fake/a", "float32", "--inventory"]) == 2
    assert capsys.readouterr() == ("", "lp288_invalid\n")
