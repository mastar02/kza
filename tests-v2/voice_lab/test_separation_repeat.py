"""Generated BA1 only, including both replicas and the disqualified original."""

from copy import deepcopy
import json
import os

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_repeat as lab
import test_separation_measure as fixture

ba1 = fixture.ba1
base = lab.base


def _reference(root, slots, baseline, mode, name):
    rows = deepcopy(baseline)
    i = 2
    for e in rows:
        t = float(2 + list(lab.CONTROLS).index(name))
        e["max_wake_ms"] = t
        e["trace"] = [[a, b, t] for a, b, _ in e["trace"]]
    if (mode != "all_pass" and name == "first") or mode == name:
        rows[i]["clips"] = []
        rows[i]["dropped"] = 1
    if mode == "trace" and name == "reverse":
        rows[5]["trace"][0][0] = rows[5]["peak"] = 0.11
    packs = [
        b"".join(
            encode(row)
            for row, (c, _, _) in zip(rows, slots, strict=True)
            if c["split"] == split
        )
        for split in lab.SPLITS
    ]
    return fixture._capture(root / lab.CONTROLS[name], lab.SPLITS, packs)


@pytest.fixture
def prepare(tmp_path, monkeypatch, ba1):
    root = tmp_path.resolve()
    slots, events, views, _, matrix = ba1
    monkeypatch.setattr(base.cross.inputs, "MATRIX", matrix)

    def make(mode="one_loss"):
        measured = {
            i: dict(deepcopy(r), id=base.cross.label(i)) for i, r in enumerate(events)
        }
        if mode == "same_wave":
            measured[2] = fixture.fixture.idle(
                dict(slots[2][0], id=base.cross.label(2))
            )
        pins = fixture._setup(root, monkeypatch, "ba1", slots, events, views, measured)
        for tag in lab.CONTROLS:
            pins.extend(_reference(root, slots, events, mode, tag))
        return root, "clean", fixture.A, fixture.B, pins

    return make


def test_supplement_keeps_the_failed_attempt_and_all_1204(prepare, capsys):
    args = prepare()
    root, arm, a, b, pins = args
    with pytest.raises(Invalid):
        base.verified(root, "ba1", arm, a, b, pins[:5])
    data = lab.verified(*args)
    assert not (root / "ss114-ba1-clean").exists()
    controls = data["controls"]
    assert controls["forward"] == controls["reverse"] == controls["reference"]
    first = controls["first"]
    assert first["changed_positions"] == first["lost_publications"] == [2]
    assert first["new_publications"] == []
    assert first["by_split"] == {"tune": 1, "holdout": 0, "guard": 0}
    assert first["dropped"] == 1 and first["clips"] == 0
    assert controls["reference"]["dropped"] == 0
    assert data["identical_wave_positions"] == 1204 == data["result"]["readable"]
    assert data["initial_trial_eligible"] is False and data["diagnostic_only"] is True
    assert (
        not data["historical_causes_attributed"]
        and not data["production_authorized_by_report"]
    )
    assert data["result"]["physical_actions_measured"] is False
    assert len(data["source"]["separation_repeat"]) == 64
    argv = [str(root), arm, a, b, *pins]
    mask = os.umask(0o027)
    try:
        assert lab.main(argv) == 0
        assert os.umask(0o027) == 0o027
        seal = capsys.readouterr().out.strip()
        raw = (root / "ss114-ba1-clean/summary.json").read_bytes()
        assert seal == sha(raw) and json.loads(raw) == data
        assert all(
            x not in raw for x in (b"sentinel", b"tune-", b"blind-", str(root).encode())
        )
        assert lab.main([*argv, "--verify", seal]) == 0
        assert capsys.readouterr().out == seal + "\n"
        assert lab.main([*argv, "--verify", seal, "--verify", seal]) != 0
        assert lab.main(argv) != 0
        assert lab.main([*argv, "--verify", "e" * 64]) != 0
        captured = capsys.readouterr()
        assert captured.out == "" and captured.err == "ss114_failed\n" * 3
        assert (root / "ss114-ba1-clean/summary.json").read_bytes() == raw
    finally:
        os.umask(mask)


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("forward", "ss114_unstable_control"),
        ("reverse", "ss114_unstable_control"),
        ("trace", "ss114_unstable_control"),
        ("all_pass", "ss114_initial_match"),
        ("same_wave", "ss98_unchanged"),
    ],
)
def test_unstable_controls_and_unchanged_input_fail_closed(prepare, mode, reason):
    args = prepare(mode)
    with pytest.raises(Invalid, match=reason):
        lab.evaluate(*args)
    assert not (args[0] / "ss114-ba1-clean").exists()


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "copy",
        "corrupt",
        "extra",
        "build",
        "wrong_pin",
        "swapped",
        "folder",
        "late_change",
    ],
)
def test_every_capture_contributes_to_repeatability(prepare, fault, monkeypatch):
    args = prepare()
    root, _, _, _, pins = args
    parent = root / lab.CONTROLS["reverse"]
    path = parent / "tune.jsonl"
    if fault == "short":
        pins.pop()
    if fault == "copy":
        pins[-3] = pins[5]
    if fault == "corrupt":
        path.write_bytes(b"secret")
    if fault == "extra":
        (parent / "unknown").touch()
    if fault == "build":
        (parent / "build").write_bytes(b"other")
    if fault == "wrong_pin":
        pins[3] = "d" * 64
    if fault == "swapped":
        pins[1], pins[0] = pins[0], pins[1]
    if fault == "folder":
        parent.chmod(0o750)
    if fault == "late_change":
        target = base._identity

        def change(*values):
            path.write_bytes(b"secret")
            return target(*values)

        monkeypatch.setattr(base, "_identity", change)
    with pytest.raises(Invalid):
        lab.evaluate(*args)
    assert not (root / "ss114-ba1-clean").exists()
