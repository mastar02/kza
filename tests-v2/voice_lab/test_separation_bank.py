"""SS98. Verify both generated inventories without loading a model or user audio."""

import json
import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import separation_bank as lab

SEAL = "7" * 64


@pytest.fixture()
def study(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    slots = []
    for i in range(4):
        if i == 2:
            slots.append(({}, None, {"status": "failed"}))
            continue
        units = np.zeros(1280, dtype="<i2")
        units[11 + i] = (i + 1) * 128
        x = units.astype("<f4") / 32768
        x.setflags(write=False)
        slots.append(
            ({}, x, {"samples": 1280, "sha256": sha(to_wave(units.tobytes()))})
        )
    calls = []

    def reader(x):
        assert not x.flags.writeable
        calls.append(int(x.max() * 32768))
        return np.stack([-x * 1000, np.roll(x, 33)])

    monkeypatch.setattr(lab.model, "load", lambda root, arm: reader)
    monkeypatch.setattr(lab, "_load", lambda *args: (slots, [None] * 4))
    monkeypatch.setattr(lab, "_stamps", lambda *args: 1)
    monkeypatch.setattr(lab, "_runtime", lambda: {"test": True})
    monkeypatch.setattr(
        lab, "_source", lambda: {"git": "5" * 40, "files": {"test.py": "6" * 64}}
    )
    monkeypatch.setattr(lab, "_capacity", lambda *args: None)
    monkeypatch.setitem(lab.SIZE, "vd86", 4)
    return (root, "vd86", "noisy", SEAL), calls


def test_both_directions_are_generated_and_never_double_the_case_count(study):
    args, calls = study
    pin = lab.run(*args)
    assert calls == [128, 256, 512, 512, 256, 128]
    slots, events, views, index = lab.verified(*args, pin)
    assert len(calls) == 6 and len(slots) == len(events) == len(views) == 4
    assert views[2] is None and index["rows"][2] is None
    assert not index["production_authorized_by_report"]
    for (_, x, _), z in zip(slots, views, strict=True):
        if z is not None:
            assert not z.flags.writeable and z.tobytes() == x.tobytes()
    folder = args[0] / "ss98-vd86-noisy"

    def ids(name):
        return [
            json.loads(x)["id"]
            for x in (folder / name / "manifest.jsonl").read_bytes().splitlines()
        ]

    assert (
        ids("forward")
        == ids("reverse")[::-1]
        == ["blind-ss98-0000", "blind-ss98-0001", "blind-ss98-0003"]
    )
    assert lab.run(*args, verify=pin) == pin
    assert len(calls) == 6
    with pytest.raises(Invalid):
        lab.run(*args)
    with pytest.raises(Invalid):
        lab.verified(*args, "3" * 64)


@pytest.mark.parametrize(
    "bad",
    [
        "mode",
        "drift",
        "trailing",
        "partial",
        "missing",
        "symlink",
        "added",
        "nested",
        "order",
        "changed",
    ],
)
def test_input_and_output_drift_is_fatal(study, monkeypatch, bad):
    args, _ = study
    pin = lab.run(*args)
    folder = args[0] / "ss98-vd86-noisy"
    wav = folder / "reverse" / "blind-ss98-0001.wav"
    if bad == "mode":
        wav.chmod(0o644)
    if bad == "drift":
        wav.write_bytes(wav.read_bytes()[:-2] + b"!!")
    if bad == "trailing":
        wav.write_bytes(wav.read_bytes() + b"!")
    if bad == "partial":
        wav.write_bytes(wav.read_bytes()[:12])
    if bad == "missing":
        wav.unlink()
    if bad == "symlink":
        wav.unlink()
        wav.symlink_to(folder / "forward" / wav.name)
    if bad == "added":
        (folder / "extra").touch(mode=0o600)
    if bad == "nested":
        (wav.parent / lab.INDEX).touch(mode=0o600)
    if bad == "order":
        (wav.parent / "manifest.jsonl").write_bytes(
            (folder / "forward" / "manifest.jsonl").read_bytes()
        )
    if bad == "changed":
        n = iter(range(100))
        monkeypatch.setattr(lab, "_stamps", lambda *args: next(n))
    with pytest.raises(Invalid):
        lab.verified(*args, pin)


def test_reverse_drift_or_mutation_never_publishes_partial_results(study, monkeypatch):
    args, _ = study

    def bad(x):
        return np.stack((np.roll(x, 13), x))

    load = lab.model.load
    state = iter([load(None, None), bad])
    monkeypatch.setattr(lab.model, "load", lambda *args: next(state))
    with pytest.raises(Invalid, match="ss98_nonrepeatable"):
        lab.run(*args)
    assert not list(args[0].iterdir())


@pytest.mark.parametrize("arg", ["../bad", "noisier", None, 2, True])
def test_modes_closed_before_disk(study, arg):
    args, calls = study
    with pytest.raises(Invalid):
        lab.run(args[0], "vd86", arg, SEAL)
    with pytest.raises(Invalid):
        lab.run(args[0], arg, "noisy", SEAL)
    assert not calls


def test_checks_candidate_and_baseline_even_with_a_new_pin(study):
    args, _ = study
    lab.run(*args)
    path = args[0] / "ss98-vd86-noisy" / "index.json"
    for field, val in [
        ("arm", "clean"),
        ("baseline", "0" * 64),
        ("synthetic_only", False),
    ]:
        data = encode(dict(json.loads(path.read_bytes()), **{field: val}))
        path.write_bytes(data)
        with pytest.raises(Invalid):
            lab.verified(*args, sha(data))


def test_single_channel_mismatch_exits_after_one_signal(study, monkeypatch):
    args, calls = study
    root = args[0]
    with pytest.raises(Invalid, match="ss98_single"):
        lab.run(root, "vd86", "enhance", SEAL)
    assert calls == [128] and not list(root.iterdir())
    monkeypatch.setattr(lab.model, "load", lambda root, arm: lambda x: x[None, :])
    pin = lab.run(root, "vd86", "enhance", SEAL)
    _, _, _, index = lab.verified(root, "vd86", "enhance", SEAL, pin)
    assert index["counts"] == {"selected": 3}


@pytest.mark.parametrize(
    "top, second, status",
    [
        (0.64999999, 0.2, "weak"),
        (0.65, 0.2, "selected"),
        (0.7, 0.65000001, "tie"),
        (0.7, 0.64999999, "selected"),
    ],
)
def test_no_rounded_rescoring(top, second, status):
    d = dict(
        best_hex=top.hex(),
        next_hex=second.hex(),
        best_ppm=round(top * 1e6),
        next_ppm=round(second * 1e6),
        limited=False,
        flipped=False,
    )
    for attempt in ("selected", "weak", "tie"):
        proposal = dict(d, status=attempt, choice=0 if attempt == "selected" else None)
        if attempt == status:
            lab._decision("noisy", proposal)
        else:
            with pytest.raises(Invalid):
                lab._decision("noisy", proposal)


@pytest.mark.parametrize(
    "bad", [True, None, "nan", "-0x0.0p+0", "0x1p+999999", "0x1.0000000000000p+0", "0"]
)
def test_unusable_score(bad):
    with pytest.raises(Invalid):
        lab._score(bad, 0)
