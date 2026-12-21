"""A two-wave synthetic schedule with two different native intervals per slot."""

from pathlib import Path

import pytest

import edge_reads as driver
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_outcome as ct
import test_edge_inventory as native
from test_transfer_router import _row
from transfer_router import key


@pytest.fixture
def study(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    bank = driver.bank
    monkeypatch.setitem(bank.replay.ft97.COUNTS, "ba1", 2)
    suite, slots, left, right, pcm = native._data("ba1")
    text = "Nexa apaga la luz"
    slots[0][0].update(text=text, expected="off")
    slots[1][0].update(text="Otra palabra", goal=None, expected="none")
    for row in right:
        native._earlier(row)
    changed = dict(candidate_vs_current=[0, 1])
    monkeypatch.setattr(bank, "_inputs", lambda *a: (slots, left, right, changed))
    groups = dict.fromkeys(bank.BANKS, ())
    groups[suite] = bank._select(root, suite, pcm, {})
    grid = bank.fingerprint(groups, pcm)
    monkeypatch.setattr(driver, "GRID", sha(encode(grid)))
    monkeypatch.setattr(bank, "inventory", lambda _: (groups, pcm, grid))
    monkeypatch.setattr(
        driver, "_source", lambda *args: (1, dict(engine=dict(compute_type=args[-1])))
    )
    calls = []
    tapes = ct._tapes(pcm, text)
    receipt = {key(text): _row(key(text))}

    def read(where, waves, precision, order, arm):
        assert where == root and waves is pcm and precision == "float32"
        calls.append((order, arm))
        return dict(rows=tapes[order][arm], load_ns=15, rss_kib=32)

    def inspect(where, binary, pin, waves, reads):
        assert where == root and pin == driver.fixture.BINARY and waves is pcm
        assert binary == Path("router") and reads == tapes
        return receipt.copy()

    monkeypatch.setattr(driver.cpu, "_read", read)
    monkeypatch.setattr(driver.fixture.prior.link, "inspect", inspect)
    return (
        (root, Path("router"), "float32"),
        groups,
        pcm,
        calls,
        tapes,
        receipt,
        changed,
    )


def test_frozen_inventory_and_reader_order():
    assert native.lab.digest(driver.GRID)
    assert driver.reader.ARMS == driver.cpu.ARMS == ("base", "wla1", "wla2")
    assert (
        driver.reader.SCHEDULE
        == driver.cpu.SCHEDULE
        == (
            ("forward", "base"),
            ("forward", "wla1"),
            ("forward", "wla2"),
            ("reverse", "wla2"),
            ("reverse", "wla1"),
            ("reverse", "base"),
        )
    )


@pytest.mark.parametrize("fault", ("swap", "duplicate", "omit", "absent"))
def test_bind_views_to_native_inputs_even_if_grid_is_not_frozen(
    study, fault, monkeypatch
):
    args, groups, _, _, _, _, changes = study
    bank = driver.bank
    select = bank.selector.select

    def switched(*a):
        rows = select(*a)
        parts = rows[0][2]
        if fault == "swap":
            parts["current"], parts["candidate"] = parts["candidate"], parts["current"]
        elif fault == "duplicate":
            parts["candidate"] = parts["current"]
        else:
            changes.clear()
            if fault == "omit":
                return ()
        return rows

    monkeypatch.setattr(bank.selector, "select", switched)
    with pytest.raises(Invalid, match="lp200_arm|lp200_selection"):
        bank._select(args[0], "ba1", {}, {})


def test_mismatched_wave_rejected_even_with_both_keys_valid(study):
    _, groups, pcm, *_ = study
    part = groups["ba1"][0][3]["current"]
    part["key"] = groups["ba1"][0][3]["candidate"]["key"]
    with pytest.raises(Invalid, match="lp200_signal"):
        driver.bank.fingerprint(groups, pcm)


def test_summary_and_verified_replay_are_identical(study):
    args, groups, pcm, calls, *_ = study
    assert len(groups["ba1"]) == 2 and len(pcm) == 2
    seal = driver.run(*args)
    assert driver.run(*args, seal) == seal
    assert calls == list(driver.reader.SCHEDULE)
    raw = driver.reader.store.locked(args[0] / "lp200-float32" / "summary.json", seal)
    d = driver.reader.store.record(raw, "summary")
    # The final aggregate omits strings. The six replay columns intentionally
    # retain the synthetic outputs for scoring and sealed verification.
    assert b"nexa apaga" not in raw.lower() and b"otra palabra" not in raw.lower()
    assert d["synthetic_only"] and d["changed_native_starts_only"]
    assert (
        not d["physical_actions_measured"] and not d["production_authorized_by_report"]
    )
    assert not d["room_scored"] and not d["native_closure_observed"]
    assert not d["veto_any"] and not any(d["order_changes"].values())
    for order, arm in driver.reader.SCHEDULE:
        assert d["contrasts"]["vd54"][order][arm] is None
        pair = d["contrasts"]["ba1"][order][arm]
        assert pair["n"] == 2
        both = pair["groups"]["all"]
        assert both["current"]["partial"] == 2
        assert both["candidate"]["full"] == 2
        assert (
            both["current"]["control_proposal"]
            == both["candidate"]["control_proposal"]
            == 1
        )
    with pytest.raises(Invalid, match="lp200_exists"):
        driver.run(*args)


@pytest.mark.parametrize(
    "bad",
    [
        "membership",
        "overlap",
        "sequence",
        "hash",
        "stale",
        "source",
        "model",
        "receipt",
    ],
)
def test_reject_before_export(study, bad, monkeypatch):
    args, groups, pcm, calls, tapes, receipt, changes = study
    row = groups["ba1"][0]
    inputs = driver.bank
    if bad == "membership":
        changes["candidate_vs_current"] = [0]
    elif bad == "overlap":
        changes["historical_drift"] = [1]
    elif bad == "sequence":
        groups["ba1"] = groups["ba1"][::-1]
    elif bad == "hash":
        row[3]["candidate"]["key"] = row[3]["current"]["key"]
    elif bad == "stale":
        monkeypatch.setattr(driver, "GRID", "e" * 64)
    elif bad == "source":
        original = driver._source
        monkeypatch.setattr(
            driver, "_source", lambda *a: (len(calls) + 1, original(*a)[1])
        )
    elif bad == "model":
        tapes["reverse"]["wla1"][0]["key"] = "c" * 64
    else:
        receipt.clear()
    with pytest.raises(Invalid):
        if bad in ("membership", "overlap"):
            inputs._select(args[0], "ba1", {}, {})
        else:
            driver.run(*args)
    assert not (args[0] / "lp200-float32").exists()
    if bad in ("stale", "sequence", "hash", "membership", "overlap"):
        assert not calls
        assert not list(args[0].glob("lp200-float32-*"))


def test_panel_alone_can_veto_without_changed_order(study):
    args, _, _, _, tapes, receipt, _ = study
    # The two slots deliberately share both signals. Change only the longer
    # signal, for the same arm in both directions.
    text = "Nexa apaga la luz por favor"
    receipt[key(text)] = _row(key(text))
    for order, index in (("forward", 1), ("reverse", 0)):
        tapes[order]["wla2"][index]["text"] = text
    seal = driver.run(*args)
    raw = driver.reader.store.locked(args[0] / "lp200-float32" / "summary.json", seal)
    d = driver.reader.store.record(raw, "summary")
    assert not any(d["order_changes"].values())
    assert d["veto_any"] and d["veto"] == dict(base=False, wla1=False, wla2=True)


def test_reader_threads_rejected_before_loading_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    with pytest.raises(Invalid, match="lp200_threads"):
        driver._source(tmp_path, tmp_path / "router", "float32")


def test_cli_rebuild_and_verify_without_exposing_unknown_errors(
    study, capsys, monkeypatch
):
    args = list(map(str, study[0]))
    assert driver.main(args) == 0
    seal = capsys.readouterr().out.strip()
    assert native.lab.digest(seal)
    assert driver.main([*args, "--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    assert driver.main(args) == 2
    assert capsys.readouterr().err == "lp200_exists\n"
    assert driver.main([*args, "--verify", "a" * 64]) == 2
    assert capsys.readouterr().err == "lp200_invalid\n"
    with pytest.raises(SystemExit) as exc:
        driver.main([*args, "--verify", seal, "--prefix", seal])
    assert exc.value.code == 2


@pytest.mark.parametrize("bad", ("contrasts", "seals"))
def test_verify_rejects_even_a_rehashed_modified_report(study, bad):
    args = study[0]
    seal = driver.run(*args)
    path = args[0] / "lp200-float32" / "summary.json"
    raw = driver.reader.store.locked(path, seal)
    report = driver.reader.store.record(raw, "summary")
    report[bad] = {}
    damaged = encode(report)
    path.write_bytes(damaged)
    with pytest.raises(
        Invalid, match="lp200_seals" if bad == "seals" else "lp200_verify"
    ):
        driver.run(*args, verify=sha(damaged))


def test_scores_alone_can_block_equivalence(study):
    args, _, _, _, tapes, *_ = study
    tapes["reverse"]["base"][0]["avg_logprob"] = -0.75
    seal = driver.run(*args)
    raw = driver.reader.store.locked(args[0] / "lp200-float32" / "summary.json", seal)
    d = driver.reader.store.record(raw, "summary")
    assert d["order_changes"] == dict(base=1, wla1=0, wla2=0)
    assert d["veto_any"] and d["veto"] == dict(base=True, wla1=False, wla2=False)


def test_earlier_columns_cannot_be_reversed_or_reused_across_precision(
    study, monkeypatch
):
    args, _, _, calls, *_ = study
    original = driver.cpu._read

    def stop(*a):
        if len(calls) == 2:
            raise Invalid("stop")
        return original(*a)

    monkeypatch.setattr(driver.cpu, "_read", stop)
    with pytest.raises(Invalid, match="^stop$"):
        driver.run(*args)
    prefix = tuple(
        sha((args[0] / f"lp200-float32-{o}-{a}" / "summary.json").read_bytes())
        for o, a in calls
    )
    monkeypatch.setattr(driver.cpu, "_read", original)
    with pytest.raises(Invalid):
        driver.run(*args, prefix=prefix[::-1])
    with pytest.raises(Invalid):
        driver.run(*args, prefix=prefix, verify="a" * 64)
    with pytest.raises(Invalid):
        driver.run(*args[:2], "int8_float32", prefix=prefix)
    pin = driver.run(*args, prefix=prefix)
    assert driver.run(*args, pin) == pin
    assert calls == list(driver.reader.SCHEDULE)
