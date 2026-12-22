"""Synthetic WK334 driver tests. The native process is never started here."""

from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import pytest

import delivery_lost_inputs as src
import delivery_lost_run as driver
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.mark.parametrize("version", [True, 60.0, "81", 0, 52, 82])
def test_target_is_a_fixed_synthetic_release(version):
    with pytest.raises(Invalid, match="^wk334_version$"):
        driver._identity(version)


def test_target_rechecks_pin_and_stamp(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    path = root / driver.BINARY
    path.parent.mkdir(parents=True)
    path.write_bytes(b"test file")
    path.chmod(0o700)
    monkeypatch.setitem(driver.TARGETS, 60, ("1" * 40, sha(path.read_bytes())))

    def git(wt, *args):
        assert wt == root
        if args[0] == "status":
            return ""
        return str(root) if args[-1] == "--show-toplevel" else "1" * 40

    monkeypatch.setattr(driver.echo, "git", git)
    assert driver._target(root, 60)[0] == path
    with pytest.raises(Invalid, match="^wk334_binary$"):
        driver._target(root, 81)
    path.write_bytes(b"different")
    with pytest.raises(Invalid, match="^wk334_binary$"):
        driver._target(root, 60)


@pytest.mark.parametrize("field", list(src.source.SCOPE))
@pytest.mark.parametrize("weaken", [False, True])
def test_source_flags_have_exact_identity(field, weaken):
    info = dict(
        **src.source.SCOPE, origin=dict(driver=src.DRIVER), plan=src.source.PLAN
    )
    src._guard(info)
    info[field] = int(info[field]) if weaken else not info[field]
    with pytest.raises(Invalid, match="^wk334_scope$"):
        src._guard(info)


def test_wrong_offset_cannot_borrow_identical_length_or_signatures(
    tmp_path, monkeypatch
):
    wave = np.arange(12, dtype="<f4")
    mono = wave[4:9]
    pin = sha(mono.tobytes())
    monkeypatch.setattr(src.hybrid_run, "sample", lambda *_: wave)
    case = dict(
        goal="f02",
        cohort="reference",
        request=True,
        action=True,
        id="tune-0-001-0",
        split="tune",
        sha256="f" * 64,
        text="Nexa, apagá la luz",
    )
    row = dict(
        key=case["id"],
        goal="f02",
        cohort="action",
        reference=case["text"],
        split="tune",
        wave=case["sha256"],
        origin="new",
        missed=True,
        eligible=True,
        outcome="timely",
        clip=pin,
        start=4,
        end=9,
    )

    def check(**updates):
        src._match(tmp_path, case, {**row, **updates}, {pin: mono})

    check()
    for offset in (-1, 1):
        with pytest.raises(Invalid, match="^wk334_slice$"):
            check(start=4 + offset, end=9 + offset)
    for change in [
        dict(wave="9" * 64),
        dict(key="other"),
        dict(outcome="late"),
        dict(eligible=1),
        dict(goal=None),
        dict(missed=False),
    ]:
        with pytest.raises(Invalid, match="^wk334_position$"):
            check(**change)


def test_slot_separates_equal_scripts_equal_receipts_and_targets():
    names = driver.lab.RECEIPTS
    files = dict.fromkeys(names, b"same")
    bodies = dict.fromkeys(names, sha(b"same"))

    def bind(version, receipts):
        return driver._binding(
            driver._identity(version), {"source": "test"}, bodies, receipts
        )

    ids = [cell["binding"] for v in driver.TARGETS for cell in bind(v, files).values()]
    assert len(ids) == len(set(ids)) == 32
    with pytest.raises(Invalid, match="^wk334_slots$"):
        bind(60, dict(reversed(files.items())))
    with pytest.raises(Invalid, match="^wk334_slots$"):
        bind(60, dict(list(files.items())[1:]))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(src, "snapshot", lambda _: 42)
    veto = dict.fromkeys(("wla1", "wla2"), {"lost_negation": 6})
    monkeypatch.setattr(src, "load", lambda _: (({}, [], {}, {}), veto))
    monkeypatch.setattr(driver, "_target", lambda *_: (Path("fictitious"), 123))
    monkeypatch.setattr(driver, "_source", lambda: dict(tree="a" * 40))
    live = []

    def echo(*_):
        live.append(1)
        return b"one"

    def evaluate(_cases, _entries, _pcm, _reads, execute, stored):
        assert (execute is None) is (stored is not None)
        files = {
            k: execute(b"test") if execute else stored[k] for k in driver.lab.RECEIPTS
        }
        return files, dict.fromkeys(files, sha(b"test")), {}

    report = {
        "groups": {
            k: dict(n=1)
            for k in ("all", "new", "cancelled", "references", "f02", "controls")
        }
    }
    monkeypatch.setattr(driver.lab, "evaluate", evaluate)
    monkeypatch.setattr(driver.echo, "execute", echo)
    monkeypatch.setattr(driver.score, "report", lambda *_: report)
    return root, live, report


def test_can_audit_without_execution_but_not_swap_or_overwrite(fake, monkeypatch):
    root, live, report = fake
    seal = driver.run(root, 60, wt=root)
    assert len(live) == 16

    def unavailable(*_):
        pytest.fail("replay cannot consult a live binary")

    monkeypatch.setattr(driver, "_target", unavailable)
    path = root / "wk334-house-60"
    saved = driver._stored(path, seal)
    for name in driver.INDEX, driver.TABLE:
        doc = driver.stage.record(saved[name], "test")
        assert all(doc[k] is v for k, v in driver.STATUS.items())
    assert driver.run(root, 60, verify=seal) == seal and len(live) == 16
    with pytest.raises(Invalid, match="^wk334_mode$"):
        driver.run(root, 60, wt=root, verify=seal)
    with pytest.raises(Invalid, match="^wk334_new$"):
        driver.run(root, 60, wt=root)
    os.rename(path, root / "wk334-house-81")
    with pytest.raises(Invalid, match="^wk334_replay$"):
        driver.run(root, 81, verify=seal)
    assert len(live) == 16


def test_per_row_hashes_alone_do_not_certify_a_summary(fake):
    root, _, _ = fake
    seal = driver.run(root, 81, wt=root)
    path = root / "wk334-house-81"
    data = driver._stored(path, seal)
    index = driver.stage.record(data[driver.INDEX], "test")
    table = driver.stage.record(data[driver.TABLE], "test")
    table["production_authorized_by_report"] = True
    changed = encode(table)
    index["outputs"][driver.TABLE] = sha(changed)
    (path / driver.TABLE).write_bytes(changed)
    (path / driver.INDEX).write_bytes(encode(index))
    with pytest.raises(Invalid, match="^wk334_replay$"):
        driver.run(root, 81, verify=sha(encode(index)))


@pytest.mark.parametrize("value", [True, -1, 0.5, "test", {}, []])
def test_non_count_rejected_before_commit(fake, value):
    root, _, report = fake
    panel = deepcopy(report["groups"]["new"])
    report["groups"]["new"] = dict(panel, n=value)
    with pytest.raises(Invalid, match="^wk334_report$"):
        driver.run(root, 60, wt=root)
    assert not (root / "wk334-house-60").exists()


def test_failed_cli_has_closed_output(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise Invalid("do not include input data")

    monkeypatch.setattr(driver, "run", fail)
    assert driver.main(["/tmp", "60", "--verify", "4" * 64]) == 2
    assert capsys.readouterr() == ("", "WK334 failed\n")
