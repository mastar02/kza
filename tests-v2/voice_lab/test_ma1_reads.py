"""MA1-R. Real mixture, binding and replay on a paired slice. No speech engine."""

import json
import pytest

import ma1_reads as m
import test_speaker_reads as toy
import test_ma1_reserve as reserve
from hybrid_run import sha
from test_rearm_proof import compact
from experiment import Invalid


mini = reserve.mini


def repin(folder):
    data = b"".join(
        f"{sha((folder / name).read_bytes())}  {name}\n".encode()
        for name in sorted(m.FILES)
    )
    (folder / "output.pins").write_bytes(data)
    return folder.name, sha(data)


@pytest.fixture
def kit(mini, monkeypatch):
    root, bank = mini
    t = toy.setup(root, monkeypatch)
    pin = m.ma.freeze(root, bank)
    cases, inventory = m.ma.verify(root, bank, pin)
    monkeypatch.setattr(m, "MANIFEST", pin)
    monkeypatch.setattr(m, "PINS", inventory)
    t.bank = bank
    t.folder = root / "rc47ma1b1"
    t.folder.mkdir(mode=0o700)
    t.out = root / "ma1-rc47ma1r1"
    (t.folder / "inputs.sha").write_bytes(b"ma1-test-only\n")
    monkeypatch.setattr(m, "INPUTS", sha((t.folder / "inputs.sha").read_bytes()))
    with monkeypatch.context() as c:
        c.setattr(m.ks, "MANIFEST", pin)
        toy.capture(bank, t.folder, list(cases.values()))
    for p in list(t.folder.glob("*ks1*")):
        p.rename(p.with_name(p.name.replace("ks1", "ma1")))
    (t.folder / "commit").write_text(m.PRODUCER + "\n")
    t.binding = repin(t.folder)
    return t


def test_mac_bank_is_reconcilable_offline(kit, monkeypatch, capsys):
    t = kit
    assert m.main([str(t.root), str(t.out), "--capture", *t.binding]) == 0
    seal = capsys.readouterr().out.strip()
    assert sha((t.out / "report.json").read_bytes()) == seal and len(t.calls) == 6
    monkeypatch.setattr(m.ks, "_decode", toy.must_not_run)
    argv = [str(t.root), str(t.out), "--capture", *t.binding, "--seal"]
    assert m.main([*argv, seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    for wrong in ["", "not-a-pin", "f" * 64]:
        assert m.main([*argv, wrong]) == 2
        assert capsys.readouterr() == ("", "ma1_read_rejected\n")
    with pytest.raises(Invalid, match="^ma1_seal$"):
        m.load_verified(t.root, t.out, t.binding, None)
    cases, events, columns, report = m.load_verified(t.root, t.out, t.binding, seal)
    assert report["schema"] == "nexa-ma1-reads-v1" and report["split"] == "ma1"
    assert (
        report["production_authorized_by_report"] is False
        and report["synthetic_only"] is True
    )
    assert (
        report["capture"]["seal"] == t.binding[1]
        and report["capture"]["commit"] == m.PRODUCER
    )
    assert (
        report["signals"] == len(cases) == 8
        and report["deliveries"] == 5
        and report["unique_pairs"] == 3
    )
    assert report["bank_pins"] == m.PINS and report["manifest"] == m.MANIFEST
    assert report["files"] == {a: sha(c) for a, c in columns.items()}
    assert {row["profile"] for row in cases.values()} == set(m.ma.PROFILES)
    assert all([r["id"] for r in stream] == list(cases) for stream in events.values())
    (t.out / "cur.jsonl").write_bytes(columns["h90"])
    with pytest.raises(Invalid):
        m.load_verified(t.root, t.out, t.binding, seal)


@pytest.mark.parametrize(
    "fault",
    [
        "producer",
        "inputs",
        "seal",
        "inventory",
        "extra",
        "key",
        "wrong_reader",
        "other_bank",
    ],
)
def test_other_provenance_fails_before_reading(kit, monkeypatch, fault):
    t = kit
    if fault in {"producer", "inputs"}:
        (t.folder / ("commit" if fault == "producer" else "inputs.sha")).write_bytes(
            b"other\n"
        )
        t.binding = repin(t.folder)
    elif fault == "seal":
        t.binding = (t.folder.name, "f" * 64)
    elif fault == "inventory":
        monkeypatch.setattr(m, "PINS", "0" * 64)
    elif fault == "extra":
        (t.bank / "additional.wav").touch()
    elif fault == "key":
        path = t.folder / m.SCORES
        archive = json.loads(path.read_bytes())["bank"]
        archive["key"]["adapter"][0] = "f" * 64
        path.write_bytes(compact(dict(sha256=sha(compact(archive)), bank=archive)))
        t.binding = repin(t.folder)
    elif fault == "wrong_reader":
        t.out = t.root / "lq1-rc40lq1r1"
    else:
        t.binding = ("rc40ks2a2", t.binding[1])
    with pytest.raises(Invalid):
        m._run(t.root, t.out, t.binding, None)
    assert not t.out.exists() and not t.calls


@pytest.mark.parametrize(
    "fault", ["empty", "null", "list", "waves", "truncated", "inner_sum"]
)
def test_corrupt_cache_never_reaches_inference(kit, fault):
    path = kit.folder / m.SCORES
    body = json.loads(path.read_bytes())
    if fault == "waves":
        body["bank"]["waves"].pop()
    elif fault == "inner_sum":
        body["sha256"] = "9" * 64
    elif fault == "empty":
        body = {}
    else:
        body["bank"] = None if fault == "null" else []
    path.write_bytes(b"{" if fault == "truncated" else compact(body))
    with pytest.raises(Invalid, match="^ma1_archive$"):
        m._inputs(kit.root, repin(kit.folder))
    assert not kit.out.exists() and not kit.calls


@pytest.mark.parametrize(
    "problem,code,error",
    [
        (Invalid("private-canary"), 2, "ma1_read_rejected"),
        (OSError("private-canary"), 1, "ma1_read_failed"),
        (RuntimeError("private-canary"), 1, "ma1_read_failed"),
    ],
)
def test_cli_separates_rejection_and_internal_failure(
    kit, monkeypatch, capsys, problem, code, error
):
    def fail(*_):
        raise problem

    monkeypatch.setattr(m, "_bank", fail)
    assert m.main([str(kit.root), str(kit.out), "--capture", *kit.binding]) == code
    assert capsys.readouterr() == ("", error + "\n")
    assert not kit.out.exists() and not kit.calls
