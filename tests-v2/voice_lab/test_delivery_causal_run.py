"""FT75. Synthetic capsules and mismatched FT73 receipts, no devices."""

import pytest

import delivery_causal_run as r
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_reach_run as old
import test_delivery_causal_table as grid

matrix = grid.matrix
bank = grid.bank
inputs = grid.inputs
trial = grid.trial


@pytest.fixture
def lab(tmp_path, monkeypatch):
    h = old.lab.__wrapped__(tmp_path, monkeypatch)
    plan, stamp = r.previous._plan(*h.args[1:])
    plan["source"] = dict(plan["source"], git="c" * 40)
    prior = r.previous._files(plan, h.outcomes, h.total)
    h.before = h.root / r.previous.FOLDER
    r.stage.store_new(h.root, h.before, prior)
    h.receipt = sha(prior[r.INDEX])
    h.path = h.root / r.FOLDER
    h.args = (*h.args[:3], h.receipt, *h.args[3:])
    h.total.update(
        schema="nexa-synthetic-ft75-v1", prior_totals_sha256=sha(prior[r.TOTALS])
    )
    monkeypatch.setattr(r.inputs, "load", r.previous.inputs.load)
    monkeypatch.setattr(r.table, "report", r.previous.reach.report)
    return h


def _argv(h):
    return [str(k) for k in (*h.args[:-1], *h.seals.values())]


def test_new_plan_preserves_old_bytes_and_binds_new_code(lab, capsys):
    argv = _argv(lab)
    assert r.main(argv + ["--preflight"]) == 0
    plan = capsys.readouterr().out.strip()
    assert lab.seq == ["load"] and not lab.path.exists()
    assert r.main(argv + ["--plan", plan]) == 0
    key = capsys.readouterr().out.strip()
    ix = r.stage.record(r.stage.locked(lab.path / r.INDEX, key), "test")
    assert sha(encode(ix["plan"])) == plan
    assert len(ix["plan"]["causal_code"]) == 4
    assert ix["plan"]["prior"]["receipt"] == lab.receipt
    assert ix["plan"]["prior"]["git"] != ix["plan"]["source"]["git"]
    assert ix["routes"] == sha(encode(lab.outcomes))
    assert r.stage.locked(lab.path / r.TOTALS, ix["outputs"][r.TOTALS]) == encode(
        lab.total
    )
    assert r.main(argv + ["--verify", key]) == 0
    assert capsys.readouterr().out.strip() == key
    assert lab.seq == ["load"] + ["load", "inspect", "report"] * 2
    assert sha(r.stage.locked(lab.before / r.INDEX)) == lab.receipt
    with pytest.raises(Invalid):
        r.run(*lab.args, plan_pin=plan)
    with pytest.raises(Invalid):
        r.run(*lab.args, verify=plan)


@pytest.mark.parametrize(
    "key",
    [
        "ipa",
        "router",
        "reader",
        "order",
        "source",
        "code",
        "count",
        "path",
        "schema",
        "fields",
        "totals",
        "extra",
        "mode",
        "link",
        "wrong",
        "alias",
    ],
)
def test_missing_or_alien_history_rejected_before_loading(lab, key):
    p = lab.before / r.INDEX
    t = lab.before / r.TOTALS
    x = r.stage.record(p.read_bytes(), "test")
    ref = x["plan"]
    if key == "ipa":
        ref["ipa"] = "4" * 64
    elif key == "router":
        ref["router"] = "1" * 64
    elif key == "reader":
        ref["readers"][r.readers.NAMES[0]] = "7" * 64
    elif key == "order":
        ref["reader_order"].reverse()
    elif key == "source":
        ref["source"]["dirty"] = True
    elif key == "code":
        ref["code"].popitem()
    elif key == "count":
        x["route_count"] = True
    elif key == "path":
        x["outputs"]["other"] = sha(b"")
    elif key == "schema":
        ref["schema"] = lab.total["schema"]
    elif key == "fields":
        x["other"] = True
    elif key == "totals":
        t.write_bytes(b"")
    elif key == "extra":
        (lab.before / "another").touch()
    elif key == "mode":
        t.chmod(0o640)
    elif key == "link":
        outside = lab.root / "nested"
        t.rename(outside)
        t.symlink_to(outside)
    p.write_bytes(encode(x))
    key = (
        lab.ipa
        if key == "alias"
        else "0" * 64
        if key == "wrong"
        else sha(p.read_bytes())
    )
    with pytest.raises(Invalid):
        r.run(*lab.args[:3], key, *lab.args[4:], preflight=True)
    assert not lab.seq and not lab.path.exists()


@pytest.mark.parametrize(
    "key",
    [
        "plan",
        "count",
        "routes",
        "parity",
        "prior",
        "report",
        "inspect",
        "physical_actions_measured",
        "production_authorized_by_report",
        "independent_validation",
        "repeats_are_independent",
        "synthetic_only",
        "unit",
        "profile",
    ],
)
def test_no_partial_or_unrepeatable_result(lab, key, monkeypatch):
    plan = r.run(*lab.args, preflight=True)
    if key == "plan":
        plan = "4" * 64
    elif key == "count":
        lab.outcomes.clear()
    elif key == "routes":
        lab.outcomes["key"] = {}
    elif key == "parity":
        lab.total["prior_totals_sha256"] = sha(b"{}")
    elif key == "prior":
        original = r.table.report

        def mutate(*args):
            (lab.before / r.TOTALS).write_bytes(b"{}")
            return original(*args)

        monkeypatch.setattr(r.table, "report", mutate)
    elif key in ("inspect", "report"):
        lab.raise_on = key
    else:
        lab.total[key] = not lab.total[key]
    with pytest.raises(Invalid):
        r.run(*lab.args, plan_pin=plan)
    assert not lab.path.exists()
    if key == "plan":
        assert lab.seq == ["load"]


@pytest.mark.parametrize("file", [r.INDEX, r.TOTALS, "unexpected"])
def test_verify_requires_original_capsule(lab, file):
    receipt = r.run(*lab.args, plan_pin=r.run(*lab.args, preflight=True))
    (lab.path / file).write_bytes(b"{}")
    with pytest.raises(Invalid):
        r.run(*lab.args, verify=receipt)


def test_no_private_details_in_errors(lab, capsys):
    lab.raise_on = "load"
    assert r.main(_argv(lab) + ["--preflight"]) == 1
    assert capsys.readouterr() == ("", "ft75_invalid\n")


def test_fresh_full_table_reproduces_prior_and_keeps_the_fragment(
    lab, trial, monkeypatch
):
    # Bind the real two scoring modules to the same generated BA1 matrix,
    # keeping only the external reader files and the Rust process as doubles.
    monkeypatch.setattr(r.previous.reach, "report", _OLD_REPORT)
    monkeypatch.setattr(r.table, "report", _NEW_REPORT)
    data = grid._new(trial)
    columns = tuple(
        data[k]
        for k in ("cases", "baseline", "tape", "views", "clock", "tails", "readings")
    )
    monkeypatch.setattr(r.inputs, "load", lambda *_: columns)
    monkeypatch.setattr(r.router, "inspect", lambda *_: trial["outcomes"])
    prior = r.stage.record(
        r.stage.locked(lab.before / r.INDEX, lab.receipt), "original"
    )
    files = r.previous._files(prior["plan"], trial["outcomes"], _OLD_REPORT(**trial))
    for key, body in files.items():
        (lab.before / key).write_bytes(body)
    args = (*lab.args[:3], sha(files[r.INDEX]), *lab.args[4:])
    new = r.run(*args, plan_pin=r.run(*args, preflight=True))
    assert r.run(*args, verify=new) == new
    result = r.stage.record(r.stage.locked(lab.path / r.TOTALS), "new")
    assert result["prior_totals_sha256"] == sha(files[r.TOTALS])
    masks = result["groups"]["prohibition"]["gates"]["stable"]
    assert masks["immediate"]["both"] == 3 and masks["combined"]["both"] == 1


_OLD_REPORT = r.previous.reach.report
_NEW_REPORT = r.table.report


def test_interrupt_on_second_publish_leaves_no_partial_output(lab, monkeypatch):
    publish = r.stage.publish

    def interrupted(path, body):
        if path.name == r.TOTALS:
            raise KeyboardInterrupt
        publish(path, body)

    monkeypatch.setattr(r.stage, "publish", interrupted)
    with pytest.raises(KeyboardInterrupt):
        r.run(*lab.args, plan_pin=r.run(*lab.args, preflight=True))
    assert set(lab.root.iterdir()) == {lab.before}
