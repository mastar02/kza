"""WT102-U. Joined synthetic catalog with a CPU-only export and inert FT58."""

from copy import deepcopy

import pytest

import ct2_report as report
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_export as images
import test_ct2_outcome as scores
import test_transfer_router as wire

trial, lab = images.trial, wire.lab
cases, observations, grid = scores.cases, scores.observations, scores.grid
reader = report.read


@pytest.fixture
def study(trial, lab, grid, monkeypatch):
    t = trial
    slots, pcm, layout, tapes, receipts = grid
    monkeypatch.setattr(report, "BINARY", lab.pin)
    lab.respond = lambda rows: wire._stdout([receipts[r["key"]] for r in rows])
    monkeypatch.setattr(reader, "_source", lambda: dict(checkout=lab.head))
    monkeypatch.setattr(
        reader.catalog, "load", lambda *a: (slots, pcm, layout, {"fixture": True})
    )
    t.exported = reader.export.run(t.root)
    t.baseline = sha(b"fixed")
    reader.store.store_new(
        t.root, t.root / "ft97-vd86", {reader.ft97.SUMMARY: b"fixed"}
    )
    t.suite = "vd86"
    t.args = (t.root, lab.binary, t.suite, t.baseline, t.exported)
    t.path = t.root / "wt102-comparison-vd86" / reader.ft97.SUMMARY
    t.files = []
    t.pins = []
    t.calls = lab.calls
    t.worker = lab

    def acquire(root, inventory, order, arm):
        assert inventory is pcm
        telemetry = dict(
            before=[6100, 54, 3],
            load_ns=10,
            samples=[[2100, 60, 70]] * (1 + (len(pcm) + 31) // 32),
            process_maxrss_kib=4096,
        )
        return deepcopy(tapes[order][arm]), telemetry

    monkeypatch.setattr(reader, "_acquire", acquire)
    for order, arm in reader.SCHEDULE:
        pin = reader.run(t.root, t.suite, t.baseline, t.exported, order, arm)
        t.pins.append(pin)
        t.files.append(
            reader.destination(t.root, t.suite, order, arm) / reader.ft97.SUMMARY
        )
    monkeypatch.setattr(reader, "_acquire", lambda *a: pytest.fail())
    return t


def test_six_receipts_replayed_twice_and_not_a_household_result(study, capsys):
    t = study
    seal = report.run(*t.args, t.pins)
    raw = t.path.read_bytes()
    assert len(raw) < reader.store.LIMIT and sha(raw) == seal
    result = reader.store.record(raw, "test")
    assert (
        result["synthetic_only"]
        and not result["room_scored"]
        and not result["eos_observed"]
    )
    assert (
        not result["functional_success_measured"]
        and not result["production_authorized_by_report"]
    )
    assert result["paired"]["cohorts"]["all"] == 1536
    assert result["costs"]["by_order_change"]["base"]["text"] >= 1
    assert [v["tape"] for v in result["inputs"]] == t.pins
    assert result["costs"]["n"] == result["unique"]
    assert "Nexa" not in raw.decode()
    calls = len(t.calls)
    assert calls > 0 and calls % 2 == 0
    with pytest.raises(Invalid, match="wt102u_exists"):
        report.run(*t.args, t.pins)
    assert report.main([*map(str, t.args), *t.pins, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    assert len(t.calls) == calls * 2
    t.path.write_bytes(encode(dict(result, room_scored=True)))
    with pytest.raises(Invalid, match="wt102u_recheck"):
        report.run(*t.args, t.pins, verify=sha(t.path.read_bytes()))


@pytest.mark.parametrize(
    "fault",
    "count repeated identical swap forged scores mode model pin binary outside receipt".split(),
)
def test_reject_missing_crossed_or_rewritten_inputs_before_routing(study, fault):
    t = study
    if fault == "count":
        t.pins.pop()
    elif fault == "repeated":
        t.pins[-1] = t.pins[0]
    elif fault == "identical":
        t.files[-1].write_bytes(t.files[0].read_bytes())
    elif fault == "swap":
        a, b = t.files[:2]
        x, y = a.read_bytes(), b.read_bytes()
        a.write_bytes(y)
        b.write_bytes(x)
        t.pins[:2] = t.pins[:2][::-1]
    elif fault == "forged":
        raw = t.files[-1].read_bytes()
        t.files[-1].write_bytes(raw + b" ")
        t.pins[-1] = sha(raw + b" ")
    elif fault == "scores":
        doc = reader.store.record(t.files[0].read_bytes(), "test")
        doc["rows"][0]["avg_logprob"] = 2.0
        t.files[0].write_bytes(encode(doc))
        t.pins[0] = sha(encode(doc))
    elif fault == "mode":
        t.files[-1].chmod(0o644)
    elif fault == "model":
        (t.out / "wla2" / "model.bin").write_bytes(b"test")
    elif fault == "pin":
        t.pins[1] = "X" * 64
    elif fault == "binary":
        t.worker.binary.write_bytes(b"changed")
    elif fault == "outside":
        t.args = (*t.args[:2], "../vd86", *t.args[3:])
    elif fault == "receipt":
        (t.root / "ft97-vd86" / reader.ft97.SUMMARY).write_bytes(b"other")
    with pytest.raises(Invalid, match="^wt102r_binding$" if fault == "swap" else None):
        report.run(*t.args, t.pins)
    assert not t.calls and not t.path.exists()


@pytest.mark.parametrize(
    "fault", ["tape", "replacement", "vram", "word", "receipt", "load"]
)
def test_drift_during_scoring_never_seals_partial_comparison(study, monkeypatch, fault):
    t = study
    inspect = report.link.inspect

    def change(*args):
        rows = inspect(*args)
        if fault == "tape":
            t.files[0].write_bytes(b"other")
        if fault == "replacement":
            f = t.files[0]
            tmp = f.with_suffix(".new")
            tmp.write_bytes(f.read_bytes())
            tmp.chmod(0o600)
            tmp.replace(f)
        return rows

    readback = report._tapes
    observe = report.observer.observe

    def bind(*args):
        stamp, rows, samples = readback(*args)
        telemetry = samples["forward"]["base"]
        if fault in ("vram", "load"):
            real = report.costs.report

            def touched(*a):
                if fault == "load":
                    telemetry["load_ns"] += 1
                else:
                    telemetry["samples"][-1][0] -= 1
                return real(*a)

            monkeypatch.setattr(report.costs, "report", touched)
        return stamp, rows, samples

    def after_observation(*args):
        cells = observe(*args)
        if fault == "receipt":
            args[-1].clear()
        if fault == "word":
            args[-2]["forward"]["base"][0]["text"] = "other"
        return cells

    monkeypatch.setattr(report, "_tapes", bind)
    monkeypatch.setattr(report.observer, "observe", after_observation)
    monkeypatch.setattr(report.link, "inspect", change)
    with pytest.raises(
        Invalid, match="^ac7_seal$" if fault == "tape" else "^wt102u_drift$"
    ):
        report.run(*t.args, t.pins)
    assert t.calls and not t.path.exists()


def test_bad_pin_cli_silent(study, capsys):
    t = study
    assert report.main([*map(str, t.args), *t.pins, "--verify", "private detail"]) == 1
    assert capsys.readouterr() == ("", "wt102u_invalid\n")
    assert not t.calls and not t.path.exists()


@pytest.mark.parametrize("field", list(reader.FLAGS))
def test_scope_must_use_real_booleans(study, monkeypatch, field):
    t = study
    monkeypatch.setitem(reader.FLAGS, field, int(reader.FLAGS[field]))
    with pytest.raises(Invalid, match="^wt102u_scope$"):
        report.run(*t.args, t.pins)
    assert not t.calls and not t.path.exists()


def test_pinned_router_and_tapes_cannot_come_from_different_checkouts(
    study, monkeypatch
):
    t = study
    target = report.link.route.router._target
    monkeypatch.setattr(
        report.link.route.router, "_target", lambda *a: ("c" * 40, target(*a)[1])
    )
    with pytest.raises(Invalid, match="^wt102u_target$"):
        report.run(*t.args, t.pins)
    assert not t.calls and not t.path.exists()
