"""Run a synthetic three-model WT102-U comparison twice with an inert router."""

from copy import deepcopy
import os
from pathlib import Path

import pytest

import ct2_rescue_run as runner
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_report as previous
import test_ct2_rescue as design
import test_transfer_router as wire

trial, lab = previous.trial, previous.lab
cases, observations, training = design.cases, design.observations, design.training
prior = runner.prior
reader = runner.reader


@pytest.fixture
def comparison(trial, lab, cases, observations, training, monkeypatch):
    t = trial
    s, slots, pcm, layout, tapes, receipts, overlap = design._ba1(
        cases, observations, training, monkeypatch
    )
    lab.respond = lambda rows: wire._stdout([receipts[r["key"]] for r in rows])
    monkeypatch.setattr(runner, "BINARY", lab.pin)
    monkeypatch.setattr(prior, "BINARY", lab.pin)
    monkeypatch.setattr(runner, "READER", lab.head)
    monkeypatch.setattr(
        runner, "_source", lambda root, bin: ((0, 1), dict(runner=lab.head))
    )
    monkeypatch.setattr(reader, "_source", lambda: dict(checkout=lab.head))
    monkeypatch.setattr(
        reader.catalog, "load", lambda *args: (slots, pcm, layout, overlap)
    )
    exported = reader.export.run(t.root)
    previous_bytes = b"inert"
    baseline = sha(previous_bytes)
    reader.store.store_new(
        t.root, t.root / "ft97-ba1", {reader.ft97.SUMMARY: previous_bytes}
    )
    monkeypatch.setattr(runner, "EXPORTED", exported)
    monkeypatch.setitem(runner.BASELINES, s, baseline)
    t.lab = lab
    t.suite = s
    t.args = t.root, lab.binary, s
    t.path = t.root / "wt102-comparison-ba1" / reader.ft97.SUMMARY
    t.output = t.root / "cs166-rescue-ba1"
    t.pins = []

    def acquire(root, inventory, o, a):
        assert inventory is pcm
        return deepcopy(tapes[o][a]), dict(
            before=[6100, 54, 3],
            load_ns=10,
            samples=[[2100, 60, 70]] * (1 + (len(pcm) + 31) // 32),
            process_maxrss_kib=4096,
        )

    monkeypatch.setattr(reader, "_acquire", acquire)
    for o, a in reader.SCHEDULE:
        t.pins.append(reader.run(t.root, s, baseline, exported, o, a))
    monkeypatch.setattr(reader, "_acquire", lambda *args: pytest.fail())
    t.pin = prior.run(*t.args, baseline, exported, t.pins)
    t.calls = len(lab.calls)
    assert t.calls > 0
    return t


def test_does_not_reacquire_or_publish_any_individual_reading(comparison, capsys):
    t = comparison
    pin = runner.run(*t.args, t.pin)
    raw = (t.output / reader.ft97.SUMMARY).read_bytes()
    report = reader.store.record(raw, "test")
    assert sha(raw) == pin and len(t.lab.calls) == t.calls * 3
    assert (
        report["receipts"]
        == reader.store.record(t.path.read_bytes(), "test")["receipts"]
    )
    assert report["comparison"] == t.pin and report["room_scored"]
    assert (
        not report["physical_actions_measured"]
        and not report["functional_success_measured"]
    )
    assert not report["production_authorized_by_report"]
    assert report["panel"]["groups"]["off_literal"]["missed"] == 5
    assert b"Nexa" not in raw and design.CANARY.split()[0].encode() not in raw
    with pytest.raises(Invalid, match="cs166u_exists"):
        runner.run(*t.args, t.pin)
    args = [*map(str, t.args), t.pin, "--verify", pin]
    assert runner.main(args) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert len(t.lab.calls) == t.calls * 5
    assert runner.main([*args, "--verify", pin]) == 1
    assert capsys.readouterr() == ("", "cs166u_invalid\n")
    assert len(t.lab.calls) == t.calls * 5
    stamp = t.output / reader.ft97.SUMMARY
    stamp.write_bytes(encode(dict(report, production_authorized_by_report=True)))
    with pytest.raises(Invalid, match="cs166u_verify"):
        runner.run(*t.args, t.pin, verify=sha(stamp.read_bytes()))


@pytest.mark.parametrize(
    "fault",
    [
        "room",
        "slots",
        "order",
        "repeats",
        "binary",
        "receipt",
        "counts",
        "flag",
        "missing",
        "switch",
    ],
)
def test_deny_forged_comparison_even_under_a_new_external_pin(
    comparison, monkeypatch, fault
):
    t = comparison
    row = reader.store.record(t.path.read_bytes(), "test")
    if fault == "room":
        row["room_scored"] = False
    elif fault == "slots":
        row["slots"] += 1
    elif fault == "order":
        row["inputs"].reverse()
    elif fault == "repeats":
        row["inputs"][3]["tape"] = row["inputs"][2]["tape"]
    elif fault == "binary":
        row["binary"] = "7" * 64
    elif fault == "receipt":
        row["receipts"] = "d" * 64
    elif fault == "counts":
        row["paired"]["cohorts"]["all"] -= 1
    elif fault == "flag":
        row["independent_validation"] = 0
    elif fault == "missing":
        row["inputs"].pop()
    elif fault == "switch":
        row["inputs"][2]["tape"], row["inputs"][3]["tape"] = (
            row["inputs"][3]["tape"],
            row["inputs"][2]["tape"],
        )
    monkeypatch.setattr(runner.scoring, "report", lambda *a: pytest.fail())
    t.path.write_bytes(encode(row))
    with pytest.raises(Invalid):
        runner.run(*t.args, sha(t.path.read_bytes()))
    assert not t.output.exists()


@pytest.mark.parametrize(
    "fault", ["router", "drift", "receipt", "tape", "flag", "source", "layout"]
)
def test_never_publish_when_second_inspection_changes(comparison, monkeypatch, fault):
    t = comparison
    count = 0
    inspect = prior.link.inspect
    scoring = runner.scoring.report

    def observe(*args):
        nonlocal count
        count += 1
        evidence = inspect(*args)
        if count == 2 and fault == "router":
            evidence.pop(next(iter(evidence)))
        return evidence

    def score(*args):
        assert fault != "router"
        value = scoring(*args)
        _, _, _, layout, tapes, receipts, _ = args
        if fault == "drift":
            os.utime(t.path, ns=(0, 0))
        elif fault == "tape":
            tapes["forward"]["base"][0]["text"] = "changed"
        elif fault == "receipt":
            receipts.clear()
        elif fault == "flag":
            value["production_authorized_by_report"] = True
        elif fault == "source":
            monkeypatch.setattr(runner, "_source", lambda *a: ((), {}))
        elif fault == "layout":
            layout[0]["slot"] += 1
        return value

    monkeypatch.setattr(prior.link, "inspect", observe)
    monkeypatch.setattr(runner.scoring, "report", score)
    with pytest.raises(Invalid):
        runner.run(*t.args, t.pin)
    assert count == 2 and not t.output.exists()


@pytest.mark.parametrize("suite", ["bad", "BA1", "../vd54", "", False])
def test_unknown_suite_never_selects_a_path(suite):
    with pytest.raises(Invalid, match="cs166u_suite"):
        runner.run(Path("/unused"), Path("/unused"), suite, "a" * 64)
