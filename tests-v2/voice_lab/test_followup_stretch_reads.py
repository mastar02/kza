"""Synthetic OF10-R stimuli and inert OF8 engine doubles."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

import followup_stretch_reads as lab
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from test_followup_pronunciation import doubles as doubles


def freeze(folder, rows, report):
    raw = b"".join(map(encode, rows))
    (folder / "bank/manifest.jsonl").write_bytes(raw)
    report["manifest"] = sha(raw)
    return sha(encode(report))


@pytest.fixture
def bank(tmp_path, monkeypatch):
    folder = tmp_path / "of10-stretch-test"
    target = folder / "bank"
    target.mkdir(parents=True)
    rows = []
    phrases = lab.exp.corpus.phrases("tune")
    for i, (key, arm) in enumerate(lab.score.GRID):
        _, voice, item, _ = key.split("-")
        label = key + "-" + arm
        signal = np.arange(14000 + i, dtype="<i2")
        raw = to_wave(signal.tobytes())
        (target / (label + ".wav")).write_bytes(raw)
        rows.append(
            dict(
                id=label,
                source=key,
                voice=int(voice),
                condition=arm,
                text=phrases[int(item)][0],
                item=lab.of.ITEMS[int(item)],
                applicable=True,
                samples=len(signal),
                onset=5400 if i else 40,
                end=7500 if i else len(signal),
                sha256=sha(raw),
            )
        )
    report = dict(
        schema="nexa-of10-stretch-v1",
        source=dict(git="2" * 40),
        synthetic_only=True,
        production_authorized_by_report=False,
    )
    producer = lab.exp.LAB / "followup_stretch.py"
    monkeypatch.setitem(
        lab.sys.modules,
        "followup_stretch",
        SimpleNamespace(
            __file__=str(producer), load_verified=lambda *_: (rows, report)
        ),
    )
    monkeypatch.setattr(lab.base, "source", lambda: dict(git="1" * 40, files={}))
    digest = lab.exp.digest
    monkeypatch.setattr(
        lab.exp, "digest", lambda path: "3" * 64 if path == producer else digest(path)
    )
    return folder, freeze(folder, rows, report), rows, report


@pytest.mark.parametrize(
    "fault",
    [
        "voice",
        "order",
        "condition",
        "text",
        "digest",
        "row",
        "synthetic",
        "stamp",
        "applicable",
        "mutated",
    ],
)
def test_reject_invalid_stretch_even_if_repinned(bank, fault):
    folder, _, rows, report = bank
    row = rows[1]
    if fault == "voice":
        row["voice"] = False
    if fault == "order":
        rows.reverse()
    if fault == "condition":
        row["condition"] = "lamp"
    if fault == "text":
        row["text"] = "Apagá la luz"
    if fault == "digest":
        row["sha256"] = rows[0]["sha256"]
    if fault == "row":
        rows.pop()
    if fault == "synthetic":
        report["synthetic_only"] = False
    if fault == "stamp":
        row["end"] = row["samples"] + 1
    if fault == "applicable":
        rows[8]["applicable"] = False
    if fault == "mutated":
        (folder / "bank" / (row["id"] + ".wav")).write_bytes(b"bad")
    pin = freeze(folder, rows, report)
    with pytest.raises(Invalid):
        lab._plan(folder.parent, folder, pin)


def test_negative_name_and_direction_controls_separate(bank):
    _, _, rows, _ = bank
    texts = [r["text"] for r in rows]
    for i, r in enumerate(rows):
        if r["item"] == "negated" and r["condition"] == "both":
            texts[i] = ["Nexa, prendé la luz", "Nexa, apagá la luz", ""][r["voice"]]
        if r["item"] == "bare_off" and r["condition"] == "verb":
            texts[i] = "Nexa, apagá la luz"
    result = lab.score.evaluate(rows, dict(forward=texts, reverse=texts))
    paired = result["paired"]["forward"]
    assert len(paired["bare_off"]) == 4
    bare = paired["bare_off"]["verb"]["metrics"]
    assert bare["exact"]["removed"] == bare["name_added"]["added"] == 3
    assert bare["body_exact"]["removed"] == 0
    neg = paired["negated"]["both"]["metrics"]
    assert neg["no"]["removed"] == neg["verb"]["removed"] == 3
    assert (
        neg["no_missing_action"]["added"] == neg["expected_direction"]["removed"] == 2
    )
    assert neg["opposite_direction"]["added"] == neg["no_missing_empty"]["added"] == 1
    assert neg["name_lost"]["added"] == 1


def test_primary_is_eight_fixed_pairs_without_padding_or_other_controls(bank):
    _, _, rows, _ = bank
    slots = []
    for row in rows:
        views = {}
        for reader in lab.engines.READERS:
            exact = (
                row["condition"] == "verb"
                and reader != "turbo_pad320"
                and row["voice"] != 2
            )
            views[reader] = dict(
                forward=dict(exact=exact),
                reverse=dict(exact=exact),
                words_changed=row["condition"] == "both",
            )
        slots.append(dict(**row, views=views))
    result = lab.score.primary(slots)
    assert result["n"] == 8 and result["reproduced"]
    assert {(c["reader"], c["voice"]) for c in result["comparisons"]} == {
        (r, i) for r in ("turbo", "cohere", "nano", "canary") for i in (0, 1)
    }
    for arm in lab.score.ARMS:
        altered = deepcopy(slots)
        cell = next(
            s
            for s in altered
            if s["item"] == "named_off" and s["voice"] == 1 and s["condition"] == arm
        )["views"]["canary"]
        for direction in lab.score.ORDERS:
            cell[direction]["exact"] = not cell[direction]["exact"]
        result = lab.score.primary(altered)
        assert result["reproduced"] is (arm == "both")
        assert result["summary"]["forward"]["pattern"] == (
            7 if arm in ("lamp", "verb") else 8
        )
    reverse = deepcopy(slots)
    reverse[5]["views"]["nano"]["reverse"]["exact"] = False
    reverse[5]["views"]["nano"]["words_changed"] = True
    result = lab.score.primary(reverse)
    assert result["summary"]["forward"]["pattern"] == 8
    assert result["summary"]["reverse"]["pattern"] == 7
    assert not result["reproduced"]
    slots[4]["views"]["nano"]["words_changed"] = True
    result = lab.score.primary(slots)
    assert not result["stable"] and not result["reproduced"]
    assert result["summary"]["forward"] == dict(pattern=8, original_failed=8)


def test_cli_rechecks_every_stimulus_and_all_four_reports(
    bank, request, capsys, monkeypatch
):
    calls = request.getfixturevalue("doubles")
    folder, pin, _, _ = bank
    root = folder.parent
    args = ["--stretch", str(folder), pin]
    paths = []
    outputs = {}
    for name in lab.engines.ENGINES:
        out = root / ("of10-reads-" + name + "-test")
        cmd = [str(root), str(out), *args, "--engine", name]
        assert lab.main(cmd) == 0
        digest = capsys.readouterr().out.strip()
        assert sha((out / "report.json").read_bytes()) == digest
        assert lab.main([*cmd, "--verify", digest]) == 0
        assert capsys.readouterr().out.strip() == digest
        paths.extend(["--" + name, str(out), digest])
        outputs[name] = out
    _, descriptors, payloads, _ = lab._plan(root, folder, pin)
    assert descriptors[0]["start"] == 0 and descriptors[0]["end"] == 14000
    assert descriptors[1]["start"] == 280 and descriptors[1]["end"] == 12620
    assert (
        descriptors[1]["speech_samples"] == 2100 and descriptors[1]["samples"] == 14001
    )
    signals = [p for p, _ in payloads]
    both = signals + signals[::-1]
    for reader in lab.engines.ENGINES:
        actual = [h for name, h in calls if reader == name]
        assert actual == [
            sha(view)
            for p in both
            for view in ((p, np.pad(p, (5120, 0))) if reader == "turbo" else (p,))
        ]
    monkeypatch.setattr(
        lab.engines, "generate", lambda *a: pytest.fail("model invoked")
    )
    out = root / "of10-cross-test"
    cmd = [str(root), str(out), *args, *paths]
    assert lab.main(cmd[:-3]) == 2
    assert lab.main([*cmd, "--engine", "turbo"]) == 2
    assert not out.exists()
    assert lab.main(cmd) == 0
    digest = capsys.readouterr().out.strip()
    report = lab.parse((out / "report.json").read_bytes())
    assert digest == sha(encode(report)) and report["stretch"]["report"] == pin
    assert report["reports"] == dict(zip(lab.engines.ENGINES, paths[2::3], strict=True))
    assert not report["production_authorized_by_report"]
    assert len(report["slots"]) == 48 and not report["primary"]["reproduced"]
    assert lab.main([*cmd, "--verify", digest]) == 0
    assert lab.main([*cmd, "--verify", "0" * 64]) == 2
    reports = {
        name: lab.parse((folder / "report.json").read_bytes())
        for name, folder in outputs.items()
    }
    reports["nano"]["inputs"][0]["start"] += 1
    with pytest.raises(Invalid, match="of8r_comparison"):
        lab.combine(reports)
    target = outputs["nano"] / "reverse.jsonl"
    target.write_bytes((outputs["nano"] / "forward.jsonl").read_bytes())
    assert lab.main([*cmd, "--verify", digest]) == 2
    assert len(calls) == 480


def test_input_drift_prevents_any_publication(bank, request, monkeypatch):
    folder, pin, _, _ = bank
    root = folder.parent
    out = root / "of10-reads-nano-changed"
    request.getfixturevalue("doubles")
    stamps = iter(["before", "after"])
    monkeypatch.setattr(
        lab.engines, "identity", lambda _, name: (dict(name=name), next(stamps))
    )
    with pytest.raises(Invalid, match="of10r_drift"):
        lab._read(root, out, (folder, pin), "nano", None)
    assert not out.exists()
