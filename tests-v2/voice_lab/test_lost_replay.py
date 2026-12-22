"""WK314. Six inert columns and an audit, with adversarial receipt changes."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import lost_replay as lab
from test_ct2_outcome import _row


@pytest.fixture
def study(tmp_path, monkeypatch):
    import lost_overlap
    import lost_grid

    root = tmp_path.resolve()
    root.chmod(0o700)
    args = (root, Path("synthetic"), "1" * 64)
    pcm = {}
    for frames in (2, 3):
        x = np.zeros(1280 * frames, dtype="<f4")
        x.flags.writeable = False
        pcm[sha(x.tobytes())] = x
    entries = [dict(clip=k) for k in pcm]
    snapshot = [10]
    case = {"groups": {"all": {"uncovered": 2}}}
    calls = []

    def opened(r, p):
        assert r == root and p == args[-1]
        return dict(origin=dict(revision="test"), entries=entries), pcm, snapshot[0]

    def check(r, records, signals):
        assert (r, records) == (root, entries) and signals is pcm
        return case

    def measure(r, signals, key):
        calls.append(key)
        assert r == root and signals is pcm
        plan = list(pcm) if key[0] == "forward" else list(reversed(pcm))
        return dict(
            load_ns=99, rss_kib=1234, rows=[_row(k, pcm, "inventado") for k in plan]
        )

    def analyze(records, columns):
        assert records == entries and list(columns) == ["forward", "reverse"]
        for order, arm in lab.GRID:
            assert columns[order][arm] == dict.fromkeys(pcm, "inventado")
        return dict(
            n=len(records), synthetic_only=True, production_authorized_by_report=False
        )

    monkeypatch.setattr(lab.inventory, "opened", opened)
    monkeypatch.setattr(
        lab,
        "_source",
        lambda r, b: (
            1,
            dict(binaries={a: str(i) * 64 for i, a in enumerate(lab.ARMS)}),
        ),
    )
    monkeypatch.setattr(lost_overlap, "report", check)
    monkeypatch.setattr(lab, "_measure", measure)
    monkeypatch.setattr(lost_grid, "report", analyze)
    return args, calls, snapshot, case


def test_panel_without_reading_twice(study):
    args, calls, _, _ = study
    proof = lab.audit(*args)
    assert lab.audit(*args, proof) == proof
    with pytest.raises(Invalid, match="exists"):
        lab.audit(*args)
    receipts = []
    for key in lab.GRID:
        seal = lab.column(*args, proof, key)
        assert lab.column(*args, proof, key, seal) == seal
        receipts.append(seal)
    assert calls == list(lab.GRID)
    pin = lab.summary(*args, proof, receipts)
    path = lab._path(args[0], "report")
    data = path.read_bytes()
    report = json.loads(data)
    assert b"inventado" not in data and sha(data) == pin
    assert (
        report["production_authorized_by_report"]
        is report["functional_success_measured"]
        is False
    )
    assert report["columns"]["reverse-base"]["first"]["samples"] == 3840
    assert report["columns"]["forward-wla2"]["first"]["samples"] == 2560
    assert report["results"]["n"] == 2 and report["unique_intervals"] == 2
    assert lab.summary(*args, proof, receipts, pin) == pin
    forged = encode(dict(report, production_authorized_by_report=True))
    path.write_bytes(forged)
    with pytest.raises(Invalid, match="result"):
        lab.summary(*args, proof, receipts, sha(forged))
    assert calls == list(lab.GRID)


@pytest.mark.parametrize(
    "what", ["authorized", "order", "timing", "clock", "wrong_model", "before", "swap"]
)
def test_self_consistent_column_has_to_match_its_slot(study, what):
    args, calls, _, _ = study
    proof = lab.audit(*args)
    pins = [lab.column(*args, proof, key) for key in lab.GRID]
    p = lab._path(args[0], "forward-wla1")
    data = json.loads(p.read_bytes())
    if what == "authorized":
        data["production_authorized_by_report"] = True
    if what == "order":
        data["payload"]["rows"].reverse()
    if what == "timing":
        data["first"]["samples"] += 1280
    if what == "clock":
        data["payload"]["rows"][1]["wall_ns"] = 0
    if what == "wrong_model":
        data["model_sha256"] = "8" * 64
    if what == "before":
        data["overlap"] = "3" * 64
    if what == "swap":
        pins.reverse()
    else:
        p.write_bytes(encode(data))
        pins[1] = sha(encode(data))
    with pytest.raises(Invalid):
        lab.summary(*args, proof, pins)
    assert not lab._path(args[0], "report").exists()
    assert calls == list(lab.GRID)


@pytest.mark.parametrize("n", [0, -1, True, "1"])
def test_do_not_acquire_if_coverage_is_full_or_invalid(study, n):
    args, calls, _, case = study
    case["groups"]["all"]["uncovered"] = n
    proof = lab.audit(*args)
    with pytest.raises(Invalid, match="covered"):
        lab.column(*args, proof, lab.GRID[0])
    assert not calls


def test_source_drift_after_first_text(study, monkeypatch):
    args, calls, snapshot, _ = study
    proof = lab.audit(*args)
    old = lab._measure

    def changed(*a):
        snapshot[0] += 1
        return old(*a)

    monkeypatch.setattr(lab, "_measure", changed)
    with pytest.raises(Invalid, match="changed"):
        lab.column(*args, proof, lab.GRID[0])
    assert len(calls) == 1
    assert not lab._path(args[0], "forward-base").exists()


def test_cli_reports_only_pins(study, capsys):
    args, calls, _, _ = study
    path = list(map(str, args))
    assert lab.main(path + ["--coverage"]) == 0
    proof = capsys.readouterr().out.strip()
    assert lab.main(path + ["--column", "forward-base", "--overlap", proof]) == 0
    seal = capsys.readouterr().out.strip()
    assert lab.main(path + ["--report", *([seal] * 6), "--overlap", proof]) == 1
    assert capsys.readouterr() == ("", "wk314_read_invalid\n")
    assert len(calls) == 1
