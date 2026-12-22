"""Closed, synthetic CP216 timing receipts, using an inert model."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import read_capacity as study
from test_ct2_outcome import _row
import test_resume_cpu as engine

offline = engine.offline
package = engine.package


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    all_pcm = {}
    for n in (5119, 5120, *range(6180, 6200), 64000, 64001):
        x = np.zeros(n, dtype="<f4")
        x.flags.writeable = False
        all_pcm[sha(x.tobytes())] = x
    grid = {"order": list(all_pcm)}
    monkeypatch.setattr(study.edge, "GRID", sha(encode(grid)))
    monkeypatch.setattr(study.bank, "inventory", lambda _: ({}, all_pcm, grid))
    monkeypatch.setattr(study.bank, "fingerprint", lambda g, p: {"order": list(p)})
    events = []

    def source(path, binary, compute):
        assert path == root and binary == Path("router") and compute == study.COMPUTE
        return (1, dict(engine=dict(cpu_threads=1), modules={}))

    def load(path, precision, *, threads):
        assert precision == study.COMPUTE
        events.append((path, threads))
        return 42

    def read(model, pcm, order, precision):
        assert model == 42 and precision == study.COMPUTE
        assert list(pcm) == list(all_pcm)[1:-1]
        plan = list(pcm) if order == "forward" else list(reversed(pcm))
        rows = [_row(k, pcm, "Nexa, qué hora es") for k in plan]
        rows[0].update(cpu_ns=30, wall_ns=10)
        return rows

    monkeypatch.setattr(study.edge, "_source", source)
    monkeypatch.setattr(study.cpu.cpu, "open_model", load)
    monkeypatch.setattr(study.cpu.cpu, "read", read)
    return root, events, grid


@pytest.mark.parametrize("arm", study.ARMS)
@pytest.mark.parametrize("order", study.ORDERS)
@pytest.mark.parametrize("threads", study.THREADS)
def test_grid_path_and_model_free_replay(trial, arm, order, threads):
    root, events, _ = trial
    args = (root, Path("router"), arm, threads, order)
    pin = study.run(*args)
    expected = (
        root / "assets/models" / study.cpu.ct.nbest.MODEL
        if arm == "base"
        else root / study.cpu.ct.export.OUT / "wla2"
    )
    file = root / f"cp216-{arm}-{threads}-{order}" / "summary.json"
    raw = file.read_bytes()
    assert sha(raw) == pin
    result = json.loads(raw)
    assert result["source"]["engine"]["cpu_threads"] == threads
    assert (result["first"]["milli_cores"], result["rest"]["milli_cores"]) == (3000, 0)
    assert result["all"]["n"] == 22 and result["rest"]["n"] == 21
    assert result["all"]["wall_ns"]["p99"] == 10
    assert result["first"]["samples"] == (5120 if order == "forward" else 64000)
    assert (
        result["synthetic_only"] is True
        and result["production_authorized_by_report"] is False
    )
    assert (
        result["functional_success_measured"] is result["queue_cost_measured"] is False
    )
    assert study.run(*args, pin) == pin
    with pytest.raises(Invalid, match="cp216_exists"):
        study.run(*args)
    assert events == [(expected, threads)]


@pytest.mark.parametrize(
    "bad", ["source", "order", "authorization", "clock", "extra", "inventory"]
)
def test_resealed_data_or_drift_rejected(trial, bad):
    root, events, grid = trial
    args = (root, Path("router"), "wla2", 4, "reverse")
    study.run(*args)
    file = root / "cp216-wla2-4-reverse" / "summary.json"
    report = json.loads(file.read_bytes())
    if bad == "source":
        report["source"]["engine"]["cpu_threads"] = 2
    elif bad == "order":
        report["payload"]["rows"].reverse()
    elif bad == "authorization":
        report["production_authorized_by_report"] = True
    elif bad == "clock":
        report["payload"]["rows"][0]["cpu_ns"] = False
    elif bad == "extra":
        report["arbitrary"] = True
    else:
        grid["order"].reverse()
    raw = encode(report)
    file.write_bytes(raw)
    with pytest.raises(Invalid):
        study.run(*args, sha(raw))
    assert len(events) == 1


@pytest.mark.parametrize("threads", [0, -1, 3, 16, 1.0, None, "4", True])
def test_invalid_pools_do_not_open_models(trial, threads):
    root, events, _ = trial
    with pytest.raises(Invalid, match="cp216_args"):
        study.run(root, Path("router"), "base", threads, "forward")
    assert not events


@pytest.mark.parametrize("threads", [0, 1, 2, 3, 4, 8, 9, True, 2.0])
def test_model_constructor_receives_only_closed_thread_counts(
    offline, package, threads
):
    path, events, _ = package
    if type(threads) is int and threads in (1, 2, 4, 8):
        study.cpu.cpu.open_model(path, study.COMPUTE, threads=threads)
        assert len(events) == 1
        assert events[0][1]["cpu_threads"] == threads
        assert events[0][1]["num_workers"] == 1
        assert events[0][1]["device"] == "cpu"
        assert events[0][1]["local_files_only"] is True
    else:
        with pytest.raises(Invalid, match="cr195_threads"):
            study.cpu.cpu.open_model(path, study.COMPUTE, threads=threads)
        assert events == []


def test_failure_text_and_trace_do_not_escape(trial, monkeypatch, capsys):
    root, _, _ = trial

    def broken(*args):
        raise ValueError("synthetic decoder trace")

    monkeypatch.setattr(study, "_measure", broken)
    assert study.main([str(root), "router", "base", "2", "forward"]) == 1
    assert capsys.readouterr() == ("", "cp216_invalid\n")
    assert not list(root.iterdir())
