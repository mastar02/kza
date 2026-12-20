"""RT101-U. No microphone, ML service, model or GPU."""

from copy import deepcopy
import json
import os
from unittest.mock import Mock

import pytest

import duration_budget as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_duration_inputs as bank_fixture
from test_duration_stats import _fixture

bank = bank_fixture.bank
NAME = lab.onset.SUMMARY
PIN = "1" * 64


def _protected(path, raw):
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha(raw)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    for key in lab.offline.OFFLINE_ENV:
        monkeypatch.setenv(key, "1")


@pytest.fixture()
def case(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    parent = root / "ft97-ba1"
    parent.mkdir(mode=0o700)
    token = _protected(parent / NAME, b"synthetic")
    lengths = [5120, 5119, 64000, 64001, 109440]
    info, data = _fixture(lengths)
    info["baseline"] = token
    rows, _ = lab.inputs._inventory("ba1", token, *bank_fixture._schedule(lengths))
    monkeypatch.setitem(lab.onset.COUNTS, "ba1", len(lengths))
    monkeypatch.setattr(lab.inputs, "load", lambda *args: (rows, deepcopy(info)))
    monkeypatch.setattr(lab, "_context", lambda d: ({"model": "v1"}, (7,)))
    worker = Mock(return_value=data)
    monkeypatch.setattr(lab.compute, "compute", worker)
    return (root, "ba1", token, 1), root / "rt101-ba1-1" / NAME, worker


def test_real_sealed_schedule_binds_first_published_windows(bank, monkeypatch):
    root, pin, _ = bank
    monkeypatch.setattr(lab, "_context", lambda d: ({"model": "v1"}, (7,)))
    calls = []

    def timed(directory, rows):
        calls.append([(i, x.size) for i, x in rows])
        catalog = lab.compute._catalog(rows)
        runs = {}
        for order in lab.compute.ORDERS:
            seq = catalog if order == "forward" else reversed(catalog)
            records = [
                dict(
                    position=i,
                    samples=n,
                    status="failed",
                    codes=None,
                    wall_ns=4,
                    cpu_ns=3,
                )
                for i, n, _ in seq
            ]
            runs[order] = lab.compute._result(
                dict(wall_ns=1, cpu_ns=1, peak_rss_kib=4), 4, records
            )
        return lab.compute._receipt(catalog, runs)

    monkeypatch.setattr(lab.compute, "compute", timed)
    args = (root, "vd86", pin, 2)
    seal = lab.run(*args)
    assert lab.run(*args, verify=seal) == seal
    assert calls == [[(0, 109440), (2, 19 * 1280), (508, 39 * 1280)]]
    d = json.loads((root / "rt101-vd86-2" / NAME).read_bytes())
    assert d["result"]["groups"]["all"]["paired"]["both_failed"] == 3
    assert d["result"]["scheduled"] == 1536
    assert d["result"]["excluded"]["too_long"] == 1


def test_reopen_has_no_inference_or_text(case, capsys):
    args, path, worker = case
    cmd = list(map(str, args))
    assert lab.main(cmd) == 0
    seal = sha(path.read_bytes())
    assert capsys.readouterr() == (seal + "\n", "")
    assert lab.main(cmd + ["--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    worker.assert_called_once()
    blob = path.read_bytes()
    d = json.loads(blob)
    assert d["synthetic_only"] is True
    assert not any(
        d[k]
        for k in (
            "production_authorized_by_report",
            "physical_actions_measured",
            "functional_success_measured",
            "rpc_measured",
            "independent_validation",
        )
    )
    assert d["result"]["groups"]["all"]["n"] == 4
    assert d["result"]["cumulative_samples"]["64000"]["n"] == 2
    assert str(args[0]).encode() not in blob
    assert b'"text"' not in blob and b'"pcm"' not in blob
    assert lab.store.private(path) and lab.store.private(path.parent, folder=True)
    with pytest.raises(Invalid, match="^rt101u_exists$"):
        lab.run(*args)
    worker.assert_called_once()


@pytest.mark.parametrize("bad", [None, True, 0, 3, 1.0, "1"])
def test_replica_is_an_integer(case, bad):
    args, _, worker = case
    with pytest.raises(Invalid, match="^rt101u_schedule$"):
        lab.run(*args[:-1], bad)
    worker.assert_not_called()


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(synthetic_only=False),
        lambda d: d.update(replica=2),
        lambda d: d.update(rpc_measured=True),
        lambda d: d.update(production_authorized_by_report=True),
        lambda d: d["inventory"].update(baseline=PIN),
        lambda d: d["identity"].update(model="v0"),
        lambda d: d["result"]["groups"]["all"].update(n=10),
        lambda d: d["observations"]["passes"]["forward"]["rows"][0].update(
            cpu_ns=123456
        ),
        lambda d: d.update(extra="field"),
    ],
)
def test_cannot_reseal_a_different_report(case, edit):
    args, path, worker = case
    lab.run(*args)
    d = json.loads(path.read_bytes())
    edit(d)
    seal = _protected(path, encode(d))
    with pytest.raises(Invalid, match="^rt101u_rebuild$"):
        lab.run(*args, verify=seal)
    worker.assert_called_once()


@pytest.mark.parametrize("field", ["identity", "stamp", "input", "parent", "replaced"])
def test_changes_during_measurement_do_not_publish(case, monkeypatch, field):
    args, path, worker = case

    def change(*a):
        if field == "identity":
            monkeypatch.setattr(lab, "_context", lambda d: ({"model": "v2"}, (7,)))
        if field == "stamp":
            monkeypatch.setattr(lab, "_context", lambda d: ({"model": "v1"}, (8,)))
        if field == "input":
            _, info = lab.inputs.load(*args[:3])
            info["groups"]["complete"] = []
            monkeypatch.setattr(lab.inputs, "load", lambda *a: (rows, info))
        if field == "parent":
            p = args[0] / "ft97-ba1" / NAME
            p.rename(args[0] / "before")
            _protected(p, b"synthetic")
        if field == "replaced":
            root = args[0]
            tmp = root / "new"
            tmp.mkdir(mode=0o700)
            (root / "ft97-ba1").rename(tmp / "ft97-ba1")
            # Keep the authenticated child, change only the parent directory.
            root.rename(root.with_name(root.name + "-moved"))
            (root.with_name(root.name + "-moved") / "new").rename(root)
        return worker.return_value

    rows, _ = lab.inputs.load(*args[:3])
    worker.side_effect = change
    with pytest.raises(Invalid, match="^rt101u_changed$"):
        lab.run(*args)
    assert not path.parent.exists()


@pytest.mark.parametrize(
    "field", ["baseline", "synthetic_only", "scheduled", "eligible", "inventory_sha256"]
)
def test_cannot_claim_synthetic_without_parent_binding(case, field, monkeypatch):
    args, path, worker = case
    rows, info = lab.inputs.load(*args[:3])
    info[field] = False
    monkeypatch.setattr(lab.inputs, "load", lambda *a: (rows, info))
    with pytest.raises(Invalid, match="^rt101u_inventory$"):
        lab.run(*args)
    worker.assert_not_called()
    assert not path.parent.exists()


def test_wrong_seal_and_ambiguous_options_cannot_launch_reader(case, capsys):
    args, path, worker = case
    for tail in (["--verify", PIN, "--verify", PIN], ["--verify", ""]):
        cmd = list(map(str, args)) + tail
        assert lab.main(cmd) == 1
        assert capsys.readouterr() == ("", "rt101u_invalid\n")
    with pytest.raises(Invalid, match="ac7_seal"):
        lab.run(*args[:2], PIN, 1)
    worker.assert_not_called()
    assert not path.parent.exists()


@pytest.mark.parametrize("change", ["contents", "extra", "size", "link", "mode"])
def test_identity_of_all_weights(tmp_path, monkeypatch, change):
    folder = tmp_path.resolve()
    folder.chmod(0o700)
    f = folder / "tokens.txt"
    token = _protected(f, b"ABC")
    model = _protected(folder / "test.int8.onnx", b"ABCD")
    monkeypatch.setattr(lab.spanish, "_MODELS", {"test": (4, model)})
    monkeypatch.setattr(lab.spanish, "_TOKENS", (3, token))
    assert lab._assets(folder)[0]["tokens.txt"] == dict(files=1, sha256=token)
    reason = "rt101u_assets"
    if change == "contents":
        _protected(f, b"CBA")
        reason = "rt101u_weights"
    if change == "extra":
        _protected(folder / "name", b"X")
    if change == "size":
        _protected(f, b"X")
    if change == "link":
        os.link(f, folder / "alias")
        reason = "ac7_private"
    if change == "mode":
        f.chmod(0o640)
        reason = "ac7_private"
    with pytest.raises(Invalid, match="^" + reason + "$"):
        lab._assets(folder)
