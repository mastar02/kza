"""RW286 synthetic CPU inventory and sealed replay. No model is opened."""

import json
from pathlib import Path

import numpy as np
import pytest

import decoder_budget as study
from experiment import Invalid, digest
from hybrid_run import encode, sha
from test_ct2_outcome import _row

cap = study.cap
reader = cap.edge.reader
fixture = cap.edge.fixture


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    pcm = {}
    for n in (5119, 5120, *range(6400, 32000, 1280), 64000, 64001):
        x = np.zeros(n, dtype="<f4")
        x.flags.writeable = False
        pcm[sha(x)] = x
    grid = dict(order=list(pcm))
    monkeypatch.setattr(cap.edge, "GRID", sha(encode(grid)))
    monkeypatch.setattr(cap.bank, "inventory", lambda _: ({}, pcm, grid))
    monkeypatch.setattr(cap.bank, "fingerprint", lambda g, p: dict(order=list(p)))
    monkeypatch.setattr(cap.bank, "snapshot", lambda _: 1)
    replay = cap.bank.replay
    files = {
        name: digest(replay.LAB / name)
        for name in (
            "sealed_replay.py",
            "sealed_effects.py",
            "sealed_frames.py",
            "sealed_wire.py",
        )
    }
    identity = dict(
        runner="a" * 40, reader=fixture.READER, plan=fixture.PLAN, binary=fixture.BINARY
    )

    def source(path, binary):
        assert path == root and binary == Path("router")
        return 1, identity

    monkeypatch.setattr(fixture, "_source", source)
    monkeypatch.setattr(
        replay,
        "_sources",
        lambda: dict(driver=identity["runner"], archive=fixture.READER, files=files),
    )
    hashes = dict(base=reader.export.STOCK["model.bin"], wla1="1" * 64, wla2="2" * 64)

    def scope(path, suite, baseline, exported):
        assert (path, suite, baseline, exported) == (
            root,
            "vd54",
            fixture.BASELINES["vd54"],
            fixture.EXPORTED,
        )
        return 1, dict(
            binaries=hashes.copy(),
            source=dict(checkout=fixture.READER, options=reader.reads._WORKER),
        )

    monkeypatch.setattr(reader, "_scope", scope)

    calls = []
    model = object()

    def load(path, compute, *, threads):
        calls.append((path, compute, threads))
        return model

    def read(engine, batch, order, compute):
        assert engine is model and compute == "int8_float32"
        assert list(batch) == grid["order"][1:-1]
        plan = list(batch) if order == "forward" else list(reversed(batch))
        rows = [_row(k, batch, "sintético") for k in plan]
        for i, row in enumerate(rows, 1):
            row.update(worker_ms=i, wall_ns=i * 1_000_000, cpu_ns=i * 2_000_000)
        return rows

    monkeypatch.setattr(cap.cpu.cpu, "open_model", load)
    monkeypatch.setattr(cap.cpu.cpu, "read", read)
    return root, calls, pcm, hashes, files


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("arm", ["base", "wla1", "wla2"])
def test_one_load_and_no_inference_on_verification(trial, arm, order):
    root, calls, pcm, hashes, _ = trial
    args = (root, Path("router"), arm, 4, order)
    pin = study.run(*args)
    path = root / f"rw286-{arm}-4-{order}" / "summary.json"
    raw = path.read_bytes()
    assert sha(raw) == pin
    report = json.loads(raw)
    assert report["schema"] == "nexa-synthetic-rw286-v1"
    assert all(report[k] is v for k, v in cap.FLAGS.items())
    assert report["model_sha256"] == hashes[arm]
    assert report["source"]["modules"]["decoder_budget.py"] == digest(
        Path(study.__file__)
    )
    assert report["source"]["engine"]["cpu_threads"] == report["threads"] == 4
    assert report["grid_sha256"] == sha(encode(report["inventory"]))
    keys = list(pcm)[1:-1]
    rows = report["payload"]["rows"]
    assert [r["key"] for r in rows] == (keys if order == "forward" else keys[::-1])
    assert report["first"]["samples"] == (5120 if order == "forward" else 64000)
    assert report["cold_ns"] == report["payload"]["load_ns"] + 1_000_000
    assert [report[key]["n"] for key in ("all", "first", "rest")] == [22, 1, 21]
    for key, values in (("all", [11, 21, 22, 22]), ("rest", [12, 21, 22, 22])):
        assert [report[key]["wall_ns"][q] for q in ("p50", "p95", "p99", "max")] == [
            n * 1_000_000 for n in values
        ]
        assert report[key]["milli_cores"] == 2000
    assert study.run(*args, pin) == pin
    with pytest.raises(Invalid, match="rw286_exists"):
        study.run(*args)
    directory = (
        root / "assets/models" / reader.nbest.MODEL
        if arm == "base"
        else root / reader.export.OUT / arm
    )
    assert calls == [(directory, "int8_float32", 4)]
    assert path.read_bytes() == raw


@pytest.mark.parametrize(
    ("what", "error"),
    [
        ("order", "wt102_row"),
        ("samples", "wt102_row"),
        ("missing", "wt102_count"),
        ("clock", "wt102_clock"),
        ("load", "cr195_clock"),
        ("cold", "rw286_receipt"),
        ("arm", "rw286_receipt"),
        ("threads", "rw286_receipt"),
        ("weights", "rw286_receipt"),
        ("authorization", "rw286_receipt"),
        ("p95", "rw286_receipt"),
    ],
)
def test_resealed_changes_rejected_without_loading(trial, what, error):
    root, calls, *_ = trial
    args = (root, Path("router"), "wla1", 4, "reverse")
    study.run(*args)
    path = root / "rw286-wla1-4-reverse/summary.json"
    report = json.loads(path.read_bytes())
    rows = report["payload"]["rows"]
    if what == "order":
        rows.reverse()
    elif what == "samples":
        rows[0]["samples"] -= 1
    elif what == "missing":
        rows.pop()
    elif what == "clock":
        rows[0]["wall_ns"] = 0
    elif what == "load":
        report["payload"]["load_ns"] = True
    elif what == "cold":
        report["cold_ns"] += 1
    elif what == "arm":
        report["arm"] = "wla2"
    elif what == "threads":
        report["threads"] = 1
    elif what == "weights":
        report["source"]["binaries"]["wla1"] = "3" * 64
    elif what == "authorization":
        report["production_authorized_by_report"] = True
    else:
        report["rest"]["wall_ns"]["p95"] += 1
    raw = encode(report)
    path.write_bytes(raw)
    with pytest.raises(Invalid, match=error):
        study.run(*args, sha(raw))
    assert len(calls) == 1 and path.read_bytes() == raw


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("module", "rw286_source"),
        ("matrix", "wt102_pcm"),
        ("writable", "wt102_pcm"),
        ("grid", "cp216_grid"),
        ("pin", "vd54d_pin"),
        ("threads", "rw286_args"),
        ("order", "rw286_args"),
        ("arm", "rw286_args"),
        ("gpu", "cr195_device"),
    ],
)
def test_reject_before_load(trial, change, error, monkeypatch):
    root, calls, pcm, _, files = trial
    key = list(pcm)[1]
    if change == "matrix":
        pcm[key] = pcm[key].reshape(2, -1)
    elif change == "writable":
        pcm[key].flags.writeable = True
    elif change == "module":
        files["sealed_replay.py"] = "0" * 64
    elif change == "grid":
        pcm.pop(key)
    elif change == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    args = dict(arm="base", threads=4, order="forward")
    args.update(
        {
            "threads": dict(threads=4.0),
            "order": dict(order="back"),
            "arm": dict(arm="other"),
            "pin": dict(verify="a" * 63),
        }.get(change, {})
    )
    with pytest.raises(Invalid, match=error):
        study.run(root, Path("router"), **args)
    assert not calls and not list(root.iterdir())


def test_weights_changed_during_read(trial, monkeypatch):
    root, _, _, hashes, _ = trial
    original = cap.cpu.cpu.read

    def changed(*args):
        hashes["wla1"] = "0" * 64
        return original(*args)

    monkeypatch.setattr(cap.cpu.cpu, "read", changed)
    with pytest.raises(Invalid, match="rw286_changed"):
        study.run(root, Path("router"), "wla1", 4, "forward")
    assert not list(root.iterdir())


def test_cli_only_pin_or_opaque_error(trial, capsys):
    root, calls, *_ = trial
    argv = [str(root), "router", "base", "4", "forward"]
    assert study.main(argv) == 0
    pin = sha((root / "rw286-base-4-forward/summary.json").read_bytes())
    assert capsys.readouterr() == (pin + "\n", "")
    assert study.main([*argv, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    for suffix in (["--verify", "0" * 64], ["--verify", pin, "--verify", pin]):
        assert study.main(argv + suffix) == 1
        assert capsys.readouterr() == ("", "rw286_invalid\n")
    assert len(calls) == 1


def test_grid_alone_cannot_relax_22_cut_requirement(trial, monkeypatch):
    root, calls, pcm, *_ = trial
    pcm.pop(list(pcm)[1])
    grid = dict(order=list(pcm))
    monkeypatch.setattr(cap.bank, "inventory", lambda _: ({}, pcm, grid))
    monkeypatch.setattr(cap.edge, "GRID", sha(encode(grid)))
    with pytest.raises(Invalid, match="cp216_filter"):
        study.run(root, Path("router"), "wla1", 4, "forward")
    assert not calls and not list(root.iterdir())


def test_replaced_identical_receipt_during_verification(trial, monkeypatch):
    root, calls, *_ = trial
    args = (root, Path("router"), "base", 4, "forward")
    pin = study.run(*args)
    path = root / "rw286-base-4-forward/summary.json"
    inventory = cap.bank.inventory

    def replace(path_root):
        replacement = root / "replacement"
        replacement.write_bytes(path.read_bytes())
        replacement.chmod(0o600)
        replacement.replace(path)
        return inventory(path_root)

    monkeypatch.setattr(cap.bank, "inventory", replace)
    with pytest.raises(Invalid, match="rw286_receipt"):
        study.run(*args, pin)
    assert sha(path.read_bytes()) == pin and len(calls) == 1
