"""WK414 receipts must reconcile against the original, including all waits."""

from copy import deepcopy
import json

import pytest
from experiment import Invalid
import secondary_budget_run as r
import test_secondary_outcomes as rig

matrix = rig.matrix
campaign = rig.campaign


@pytest.fixture(scope="module")
def reports(campaign):
    return r.old.census.report(*campaign), r.budget.report(*campaign)


def test_complete_budget_is_consistent(reports):
    r._checks(*reports)
    assert len(r.encode(reports[1])) < r.store.LIMIT
    r._checks(json.loads(r.encode(reports[0])), reports[1])


@pytest.mark.parametrize(
    "bad",
    (
        "bool",
        "veto",
        "n",
        "denominator",
        "wait",
        "gains",
        "negative",
        "extra",
        "last",
        "balance",
        "both",
        "decreasing",
    ),
)
def test_invalid_receipt_cannot_be_accepted(reports, bad):
    old, report = reports
    values = deepcopy(report)
    arm = values["arms"]["wla1-nano"]
    all_rows = arm["groups"]["all"]
    zero = all_rows["wait_ms"]["0"]
    if bad == "bool":
        all_rows["stages"]["text_drift"] = False
    elif bad == "veto":
        arm["veto"]["extra"] = 1
    elif bad == "n":
        all_rows["n"] += 1
    elif bad == "denominator":
        arm["groups"]["controls"]["cancelled"] += 1
    elif bad == "wait":
        all_rows["wait_ms"].pop("1500")
    elif bad == "gains":
        all_rows["vs_parakeet"]["admitted"]["lost"] += 1
    elif bad == "negative":
        all_rows["stages"]["exact_gate"] = -1
    elif bad == "extra":
        all_rows["stages"]["new"] = 0
    elif bad == "last":
        all_rows["wait_ms"]["1800"] = zero
    elif bad == "balance":
        zero["timeout"] += 1
    elif bad == "both":
        zero["common_available"] += 1
    else:
        first = all_rows["wait_ms"]["0"]
        all_rows["wait_ms"]["0"] = all_rows["wait_ms"]["1800"]
        assert first["available"] > 0
    with pytest.raises(Invalid):
        r._checks(old, values)


def _mock(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    parent = root / r.old.FOLDER
    parent.mkdir(mode=0o700)
    r.store.publish(parent / "record", b"test")

    def load(folder, pin):
        assert folder == parent and pin == r.PIN
        return {"test": r.store.locked(folder / "record")}

    monkeypatch.setattr(r.old, "_stored", load)
    monkeypatch.setattr(r.old, "_snapshot", lambda root: {})
    monkeypatch.setattr(r, "_source", lambda: {"memory": 1})
    monkeypatch.setattr(r, "_rebuild", lambda *args: b"trial")
    return root


def test_write_once_and_rebuild(monkeypatch, tmp_path):
    root = _mock(monkeypatch, tmp_path)
    pin = r.run(root)
    assert pin == r.sha(b"trial")
    assert r.run(root, verify=pin) == pin
    with pytest.raises(Invalid, match="new"):
        r.run(root)
    with pytest.raises(Invalid, match="seal"):
        r.run(root, verify="0" * 64)
    monkeypatch.setattr(r, "_rebuild", lambda *args: b"drift")
    with pytest.raises(Invalid, match="replay"):
        r.run(root, verify=pin)
    r.store.publish(root / r.FOLDER / "extra", b"other")
    with pytest.raises(Invalid, match="files"):
        r.run(root, verify=pin)


def test_no_publication_after_original_receipt_replacement(monkeypatch, tmp_path):
    root = _mock(monkeypatch, tmp_path)

    def replace(*args):
        r.store.publish(root / r.old.FOLDER / "second", b"extra")
        return b"trial"

    monkeypatch.setattr(r, "_rebuild", replace)
    with pytest.raises(Invalid, match="changed"):
        r.run(root)
    assert not (root / r.FOLDER).exists()


def test_cli_no_model_mode_or_private_details(capsys):
    for args in [
        ["/cannot", "--verify", "x"],
        ["/cannot", "--wt", "/else"],
        ["/cannot", "--verify", "1" * 64, "--verify", "2" * 64],
    ]:
        assert r.main(args) == 2
        out = capsys.readouterr()
        assert not out.out and out.err == "WK414 measurement failed\n"
