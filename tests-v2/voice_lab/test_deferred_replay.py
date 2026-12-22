"""HF359 synthetic S16. No external inventory, inference, audio service or wall clock."""

from dataclasses import replace
import json
import math
import numpy as np
import pytest

import deferred_replay as lab
from experiment import Invalid
from test_deferred_crossing import _scene
from test_wake_onset_gate import event

orig = lab.original


def _fixture(control=False, *, handoff=False):
    ticks = _scene(30, 31, 32, 33)
    if handoff:
        ticks[35] = replace(ticks[35], primary=lab.gate.f32(0.8))
    data = event(ticks)
    if handoff:
        data.update(detected=2, dropped=1, no_speech=1)
    case = dict(
        request=not control,
        split="holdout",
        cohort="control" if control else "reference",
        goal=None if control else "f02",
    )
    samples = np.repeat(
        np.array([math.isqrt(t.energy // 1280) for t in ticks], dtype="<i2"), 1280
    )
    digest = lab.sha(orig.to_wave(samples.tobytes()))
    data["sha256"] = digest
    meta = dict(samples=len(samples), profile="far", sha256=digest)
    vad = dict(id=data["id"], sha256=digest, activity=[[t.vad, t.rms] for t in ticks])
    return (case, samples.astype("<f4") / np.float32(32768), meta), data, vad


@pytest.fixture
def batch(monkeypatch):
    rows = [_fixture(), _fixture(control=True), _fixture(handoff=True)]
    slots, events, acts = map(list, zip(*rows, strict=True))
    monkeypatch.setitem(orig.COUNTS, "ba1", 3)
    base = orig._report("ba1", slots, events, acts)
    return slots, events, acts, base


def test_waves_and_crossings_are_different_populations(batch):
    groups = lab._aggregate("ba1", *batch)
    assert groups["all"]["slots"] == 3 and groups["all"]["eligible"] == 2
    assert groups["all"]["handoff_pattern"] == groups["request"]["handoff_pattern"] == 1
    assert groups["control"]["handoff_pattern"] == 0
    assert (
        groups["split/holdout/f02"]
        == groups["profile/far/off_literal"]
        == groups["request"]
    )
    for key in ("request", "control"):
        group = groups[key]
        assert group["crossings"] == 4 and group["candidates"] == 1
        assert group["at_fire"]["waves"]["isolated"] == 1
        assert group["during_wait"]["waves"]["isolated"] == 1
        assert group["during_wait"]["frames"]["isolated"] == 2


@pytest.mark.parametrize(
    "name", ["guard", "dropped", "no_speech", "incomplete", "detected", "selected"]
)
def test_ineligible_waves_never_add_waits(batch, name):
    slots, events, acts, _ = batch
    events[0][name] = 1
    original = orig._report("ba1", slots, events, acts)
    group = lab._aggregate("ba1", slots, events, acts, original)["request"]
    assert group["slots"] == 2 and group["eligible"] == 0
    assert group["at_fire"]["waves"]["absorbed"] == 0


@pytest.mark.parametrize(
    "name", ["detected", "dropped", "no_speech", "selected", "clips"]
)
def test_handoff_is_only_a_count_screen(name):
    _, ev, _ = _fixture(handoff=True)
    assert lab._screen("both", ev)
    assert not lab._screen("primary_only", ev)
    ev[name] = [{}] if name == "clips" else ev[name] + 1
    assert not lab._screen("both", ev)
    assert not lab._screen("unavailable", None)


@pytest.mark.parametrize(
    "bad",
    [
        "slots",
        "eligible",
        "candidates",
        "high_frames",
        "power",
        "missing",
        "partition",
        "source",
    ],
)
def test_rejects_mixed_evidence(batch, bad, monkeypatch):
    slots, events, acts, base = batch
    if bad == "missing":
        acts.pop()
    elif bad == "power":
        acts[0]["activity"][0][1] = 0.0
    elif bad in ("partition", "source"):
        real = lab.probe.inspect

        def changed(*args):
            result = real(*args)
            if bad == "partition":
                result["at_fire"]["valid"] += 1
            else:
                result["acoustic_pass"] += 1
            return result

        monkeypatch.setattr(lab.probe, "inspect", changed)
    else:
        base["groups"]["request"][bad] += 1
    with pytest.raises(Invalid):
        lab._aggregate("ba1", slots, events, acts, base)


def test_synthetic_receipt_is_immutable_and_binds_whole_parent(
    tmp_path, batch, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    report = dict(batch[3], suite="ba1", synthetic_only=True)
    body = lab.encode(report)
    pin = lab.sha(body)
    lab.store.store_new(root, root / "ft97-ba1", {orig.SUMMARY: body})
    monkeypatch.setitem(lab.INPUTS, "ba1", ["a" * 64, ["b" * 64], pin])

    def verified(path, suite, *args):
        assert path == root and suite == "ba1" and list(args) == lab.INPUTS["ba1"]
        return (*batch[:3], report)

    monkeypatch.setattr(orig, "verified", verified)
    result = lab.run(root, "ba1")
    assert lab.run(root, "ba1", result) == result
    file = root / "hf359-ba1" / orig.SUMMARY
    data = json.loads(file.read_bytes())
    assert data["synthetic_only"] and not data["production_authorized_by_report"]
    assert data["ft97"] == pin and data["primary"] == "at_fire"
    assert not {"pcm", "trace", "activity", "id"} & data.keys()
    with pytest.raises(Invalid):
        lab.run(root, "ba1")
    with pytest.raises(Invalid):
        lab.run(root, "ba1", "d" * 64)
    report["suite"] = "vd54"
    with pytest.raises(Invalid):
        lab.run(root, "ba1", result)
    assert lab.sha(file.read_bytes()) == result


def test_repeat_flags_fail_privately(tmp_path, capsys):
    assert (
        lab.main([str(tmp_path), "ba1", "--verify", "canary", "--verify", "canary"])
        == 2
    )
    output = capsys.readouterr()
    assert not output.out and output.err == "HF359 measurement failed\n"
