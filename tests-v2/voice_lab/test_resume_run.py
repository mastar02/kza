"""Synthetic slot alignment and closed-evidence checks for CR192."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import resume_run as run

F = run.voice.FRAME


def record():
    pcm = np.zeros(16 * F, dtype="<f4")
    case = dict(cohort="reference", goal="f02", split="design", request=True)
    meta = dict(onset=0, end=7 * F, profile="near", sha256="a" * 64, samples=16 * F)
    event = dict(id="0", frames=16, clips=[], sha256=meta["sha256"])
    activity = dict(
        id="0", sha256=meta["sha256"], activity=[[0.9, 0]] * 2 + [[0.0, 0]] * 14
    )
    return (case, pcm, meta), event, activity


def test_unpublished_is_distinct_from_an_unavailable_wave(monkeypatch):
    slot, event, activity = record()
    monkeypatch.setitem(run.ft97.COUNTS, "vd54", 2)
    data = run.single(
        "vd54", [slot, (slot[0], None, None)], [event, None], [activity, None]
    )
    groups = data["groups"]
    assert groups["request"]["pause"]["unavailable"] == 1
    assert groups["off_literal"]["retain"]["closed_whole"] == 1
    assert groups["absent/off_literal"]["pause/retain"]["gained"] == 1
    assert "absent/profile/far/request" not in groups
    assert groups["split/design/request"]["pause"]["early"] == 1


def missing():
    case = dict(cohort="control", goal=None, split="evaluation", request=False)
    marks = dict(
        slot=0,
        status="native_unavailable",
        profile="overlap",
        samples=None,
        onset=None,
        end=None,
        active_onset=None,
        active_end=None,
        sha256=None,
        pcm_sha256=None,
    )
    return case, None, marks


def test_vd86_failed_synthesis_keeps_profile_without_fabricating_an_opportunity(
    monkeypatch,
):
    monkeypatch.setitem(run.ft97.COUNTS, "vd86", 1)
    slot = missing()
    for reason in ("native_unavailable", "background_unavailable", "vd86_no_overlap"):
        slot[2]["status"] = reason
        groups = run.single("vd86", [slot], [None], [None])["groups"]
        assert groups["control"]["pause"] == dict(unavailable=1)
        assert groups["profile/overlap/control"]["resume"] == dict(unavailable=1)
        assert "absent/control" not in groups


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "ok"),
        ("status", "unknown"),
        ("slot", 1),
        ("slot", False),
        ("samples", 1280),
        ("sha256", "a" * 64),
        ("onset", 0),
        ("active_end", 0),
        ("pcm_sha256", False),
    ],
)
def test_vd86_rejects_inconsistent_hole(monkeypatch, field, value):
    monkeypatch.setitem(run.ft97.COUNTS, "vd86", 1)
    slot = missing()
    slot[2][field] = value
    with pytest.raises(Invalid, match="^cr192_hole$"):
        run.single("vd86", [slot], [None], [None])


@pytest.mark.parametrize("fault", ["count", "link", "event", "sample", "sha", "hole"])
def test_slot_or_event_mismatch(monkeypatch, fault):
    slot, event, activity = record()
    monkeypatch.setitem(run.ft97.COUNTS, "vd54", 1)
    if fault == "count":
        activity["activity"].pop()
    if fault == "link":
        activity["id"] = "2"
    if fault == "event":
        event["clips"] = None
    if fault == "sample":
        slot[2]["samples"] += 1
    if fault == "sha":
        event["sha256"] = "b" * 64
    if fault == "hole":
        slot = (slot[0], None, None)
    with pytest.raises(Invalid):
        run.single("vd54", [slot], [event], [activity])


def test_replay_binds_previous_run_and_current_sources(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    original = (1, dict(source="independent"))
    monkeypatch.setattr(run, "_source", lambda root: original)
    monkeypatch.setattr(run.ft97, "COUNTS", dict(vd54=1))
    monkeypatch.setattr(run, "_inventory", lambda *args: tuple([x] for x in record()))
    pin = run.run(root, "vd54")
    assert run.run(root, "vd54", pin) == pin
    body = run.store.locked(root / "cr192-vd54" / run.FILE, pin)
    report = run.store.record(body, "check")
    assert encode(report) == body and sha(body) == pin
    assert report["synthetic_only"] and not report["independent_validation"]
    assert (
        not report["functional_success_measured"]
        and not report["production_authorized_by_report"]
    )
    assert not report["physical_actions_measured"]
    fake = iter([original, (2, original[1])])
    monkeypatch.setattr(run, "_source", lambda root: next(fake))
    with pytest.raises(Invalid, match="^cr192_drift$"):
        run.run(root, "vd54", pin)
    monkeypatch.setattr(run, "_source", lambda root: (1, {}))
    with pytest.raises(Invalid, match="^cr192_changed$"):
        run.run(root, "vd54", pin)
    assert run.store.locked(root / "cr192-vd54" / run.FILE, pin) == body


def test_errors_are_closed(monkeypatch, capsys):
    monkeypatch.setattr(
        run, "run", lambda *a: (_ for _ in ()).throw(OSError("private"))
    )
    assert run.main(["/unused", "ba1"]) == 1
    assert capsys.readouterr().err == "cr192_failure\n"
