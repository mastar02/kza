"""CP289. No network, private inputs, compiled runtime, weights or household."""

from pathlib import Path
import json

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import silent_budget as study
import test_decoder_budget as baseline

trial = baseline.trial
worker = study.worker
cap = study.cap


@pytest.fixture
def lab(trial, monkeypatch):
    root, loads, *_ = trial
    binary = Path("router")
    monkeypatch.setattr(study, "CONTROL", "a" * 40)

    def column(order):
        return study.ref.run(root, binary, "wla1", 4, order)

    args = root, binary, "wla1", column("forward"), column("reverse")
    assert len(loads) == 2
    calls = []

    def shortened(model, pcm, order, width):
        calls.append((width, order))
        return cap.cpu.cpu.read(model, pcm, order, "int8_float32")

    def sync(r, p, arm, width, order):
        return worker._measure(r, p, arm, width, order)

    monkeypatch.setattr(worker.encoder, "read", shortened)
    monkeypatch.setattr(worker, "acquire", sync)
    return args, calls, loads


def test_six_cold_runs_and_two_exact_controls(lab, monkeypatch):
    args, calls, loads = lab
    pin = study.run(*args)
    assert calls == list(study.SCHEDULE) and len(loads) == 8
    assert all(n == 4 and c == "int8_float32" for _, c, n in loads)
    raw = (args[0] / "cp289-wla1/summary.json").read_bytes()
    assert pin == sha(raw)
    r = json.loads(raw)
    assert r["controls"] == dict(zip(cap.ORDERS, args[-2:], strict=True))
    assert r["model_sha256"] == "1" * 64 and r["synthetic_only"] is True
    assert not r["production_authorized_by_report"] and not r["queue_cost_measured"]
    assert r["report"]["distinct_pcm"] == 22
    assert all(not c["veto"] for c in r["report"]["widths"].values())

    def stop(*a, **k):
        pytest.fail("verification reopened an engine")

    monkeypatch.setattr(worker, "acquire", stop)
    monkeypatch.setattr(cap.cpu.cpu, "open_model", stop)
    assert study.run(*args, verify=pin) == pin
    with pytest.raises(Invalid, match="cp289_exists"):
        study.run(*args)


@pytest.mark.parametrize(
    "variant",
    [
        "arm",
        "order",
        "duplicate",
        "hash",
        "producer",
        "protocol",
        "scope",
        "source",
        "weights",
    ],
)
def test_bad_control_or_scope_cannot_start_a_column(lab, monkeypatch, variant):
    values, calls, _ = lab
    args = list(values)
    if variant == "arm":
        args[2] = "other"
    elif variant == "order":
        args[-2:] = args[-2:][::-1]
    elif variant == "duplicate":
        args[-1] = args[-2]
    elif variant == "hash":
        args[-1] = "0" * 64
    elif variant == "producer":
        monkeypatch.setattr(study, "CONTROL", "b" * 40)
    elif variant == "protocol":
        monkeypatch.setattr(study, "PLAN", "b" * 64)
    elif variant == "scope":
        monkeypatch.setitem(cap.FLAGS, "production_authorized_by_report", True)
    elif variant == "source":
        monkeypatch.setattr(study, "CONTROL_MODULE", "1" * 64)
    else:
        path = args[0] / "rw286-wla1-4-reverse/summary.json"
        contents = json.loads(path.read_bytes())
        contents["model_sha256"] = "2" * 64
        raw = encode(contents)
        path.write_bytes(raw)
        args[-1] = sha(raw)
    with pytest.raises(Invalid):
        study.run(*args)
    assert not calls and not (args[0] / "cp289-wla1").exists()


@pytest.mark.parametrize(
    "kind", ["flags", "report", "missing", "time", "position", "model", "schedule"]
)
def test_cannot_relabel_a_resealed_run(lab, kind):
    args, calls, _ = lab
    study.run(*args)
    f = args[0] / "cp289-wla1/summary.json"
    r = json.loads(f.read_bytes())
    if kind == "flags":
        r["functional_success_measured"] = True
    elif kind == "report":
        r["report"]["widths"]["800"]["veto"] = True
    elif kind == "missing":
        r["columns"].pop("500-forward")
    elif kind == "time":
        r["columns"]["800-reverse"]["load_ns"] += 1
    elif kind == "position":
        r["columns"]["1500-forward"]["rows"].reverse()
    elif kind == "model":
        r["arm"] = "wla2"
    else:
        r["schedule"].reverse()
    raw = encode(r)
    f.write_bytes(raw)
    with pytest.raises(Invalid):
        study.run(*args, verify=sha(raw))
    assert len(calls) == 6


def test_interrupted_measurement_cannot_publish(lab, monkeypatch):
    args, calls, _ = lab
    measure = worker.acquire

    def interrupt(*values):
        if calls:
            raise Invalid("interrupted")
        return measure(*values)

    monkeypatch.setattr(worker, "acquire", interrupt)
    with pytest.raises(Invalid, match="^interrupted$"):
        study.run(*args)
    assert len(calls) == 1 and not (args[0] / "cp289-wla1").exists()


def test_recheck_detects_late_change_to_the_source(lab, monkeypatch):
    args, calls, _ = lab
    source = study._source

    def drift(*a):
        state, identity, pins = source(*a)
        return (bool(calls), state), identity, pins

    monkeypatch.setattr(study, "_source", drift)
    with pytest.raises(Invalid, match="cp289_changed"):
        study.run(*args)
    assert not (args[0] / "cp289-wla1").exists()


def test_cli_keeps_backend_details_private(lab, monkeypatch, capsys):
    args, _, _ = lab

    def crash(*a):
        raise ValueError("bad input")

    monkeypatch.setattr(worker, "acquire", crash)
    assert study.main([str(x) for x in args]) == 2
    assert capsys.readouterr() == ("", "cp289_invalid\n")
