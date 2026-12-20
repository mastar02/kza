"""CV162. Synthetic source binding, first clip and repeatability."""

from copy import deepcopy

import pytest

import causal_overlay as cv
from experiment import Invalid
from hybrid_run import encode, sha


def _example():
    # The first native end falls halfway into the fourth frame. The second clip
    # covers more of the island but must never influence the selection.
    first = dict(start=1280, end=7 * 640, kind=1, leading_speech_cut=True)
    second = dict(start=0, end=13 * 1280, kind=5)
    arm = dict(enabled=True, published=2, clips=[first, second])
    row = dict(frames=16, arms=[None, arm])
    activity = dict(activity=[(0.5, 0.25)] * 2 + [(0.0, 0.125)] * 14)
    return [row, None], [activity, None]


def test_uses_scores_and_first_edges_only_without_modifying_any_input(monkeypatch):
    rows, activities = _example()
    old = deepcopy((rows, activities))
    attach = cv.observer.attach

    def observe(scores, clip):
        assert scores == [0.5] * 2 + [0.0] * 14
        assert clip == {"start": 1280, "end": 7 * 640}
        answer = attach(scores, clip)
        clip.clear()
        scores.clear()
        return answer

    monkeypatch.setattr(cv.observer, "attach", observe)
    assert cv._decide(rows, activities) == [
        dict(start=0, end=7680, observed=20480, closed=True, route="attached"),
        None,
    ]
    assert (rows, activities) == old


def test_missing_publication_stays_in_shadow():
    rows, activities = _example()
    rows[0]["arms"][1].update(clips=[], published=0)
    assert cv._decide(rows, activities)[0]["route"] == "shadow"


@pytest.mark.parametrize(
    "fault", ["length", "reverse", "count", "score", "frames", "hole"]
)
def test_a_last_invalid_frame_or_hole_invalidates_the_batch(fault):
    rows, activities = _example()
    arm = rows[0]["arms"][1]
    if fault == "length":
        activities.pop()
    if fault == "reverse":
        arm["enabled"] = False
    if fault == "count":
        arm["published"] = 3
    if fault == "score":
        activities[0]["activity"][-1] = (float("nan"), 0.0)
    if fault == "frames":
        rows[0]["frames"] += 1
    if fault == "hole":
        activities[1] = activities[0]
    with pytest.raises((Invalid, ValueError)):
        cv._decide(rows, activities)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    tmp_path.chmod(0o700)
    # Exercise the actual atomic publication and reader on synthetic bytes.
    marker = {"groups": {"all": {"count": 3}}}
    monkeypatch.setattr(cv, "report", lambda root, suite: encode(marker))
    pin = cv.run(tmp_path, "ba1")
    assert pin == sha(encode(marker))
    return tmp_path, marker, pin


def test_recompute_and_never_overwrite(archive):
    root, marker, pin = archive
    assert cv.run(root, "ba1", pin) == pin
    with pytest.raises(Invalid):
        cv.run(root, "ba1")
    marker["groups"]["all"]["count"] += 1
    with pytest.raises(Invalid):
        cv.run(root, "ba1", pin)
    assert sha((root / "cv162-ba1" / "summary.json").read_bytes()) == pin


@pytest.mark.parametrize(
    "fault", ["extra", "delete", "modify", "changed_pin", "symlink", "mode"]
)
def test_reject_altered_results(archive, fault):
    root, _, pin = archive
    f = root / "cv162-ba1" / "summary.json"
    if fault == "extra":
        (f.parent / "other").write_bytes(b"")
    if fault == "delete":
        f.unlink()
    if fault == "modify":
        f.write_bytes(b"{}")
    if fault == "changed_pin":
        pin = "d" * 64
    if fault == "mode":
        f.chmod(0o644)
    if fault == "symlink":
        f.rename(root / "moved")
        f.symlink_to(root / "moved")
    with pytest.raises(Invalid):
        cv.run(root, "ba1", pin)


def test_invalid_suite_is_never_resolved(monkeypatch, tmp_path):
    monkeypatch.setattr(cv, "report", lambda *_: pytest.fail("read"))
    with pytest.raises(Invalid):
        cv.run(tmp_path, "../unexpected")


def test_never_emit_diagnostics_from_a_failed_input(tmp_path, capsys, monkeypatch):
    def fail(*_args, **_kw):
        raise Invalid("synthetic-marker")

    monkeypatch.setattr(cv, "report", fail)
    assert cv.main([str(tmp_path), "ba1"]) == 1
    assert capsys.readouterr() == ("", "CV162: no verified result\n")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "target",
        "pin",
        "driver",
        "archive",
        "capture",
        "root",
        "frames",
        "holes",
        "generation",
    ],
)
def test_report_binds_original_source_and_rejects_late_changes(
    tmp_path, monkeypatch, fault
):
    # Stand in for the already-tested FT97 inventory and LP157 wire reader.
    # This fixture only exercises their join and final validation.
    root = tmp_path.resolve() / "lab"
    root.mkdir()
    root.chmod(0o700)
    suite = "ba1"
    r = cv.replay
    folder, pin = cv.BANKS[suite]
    feeds = root / folder
    archive = root / "ft97-ba1"
    for q in (feeds, archive):
        q.mkdir(mode=0o700)
    rows, activities = _example()
    slots, events = [1, None], [2, None]
    wire = b"frozen"
    before = {"driver": "b" * 40, "files": {"module": "a" * 64}}
    stamp = [before]
    monkeypatch.setattr(cv, "_identity", lambda: (stamp[-1], {}))
    monkeypatch.setattr(
        r.frames, "verified", lambda *_: (slots, events, activities, None)
    )
    monkeypatch.setattr(r.frames, "_holes", lambda _: (0,) if fault == "holes" else ())
    monkeypatch.setattr(r.frames, "blocks", lambda *_: [wire])
    monkeypatch.setitem(
        r.frames._STREAMS,
        suite,
        (len(wire), sha(wire if fault != "frames" else b"wrong")),
    )
    monkeypatch.setattr(r.wire, "layout", lambda b: [b])

    def read(feed, seal, base, plan):
        assert feed == feeds and plan == [wire] and seal == pin
        assert base["source"] == dict(before, driver=cv.CAPTURE)
        assert base["ft97"] == r.PINS[suite] and base["stream_sha256"] == sha(wire)
        if fault == "pin":
            raise Invalid("lp157_receipt")
        if fault == "driver":
            raise Invalid("lp157_mismatch")
        git, digest = cv.TARGET
        return (
            {"git": git, "sha256": digest if fault != "target" else "0" * 64},
            rows,
            r.ft97.bank._snapshot(feed),
        )

    monkeypatch.setattr(r, "_read", read)

    def evaluate(key, population, batch, decisions):
        assert key == suite and population is slots and batch is rows
        assert decisions[1] is None and decisions[0]["route"] == "attached"
        if fault in ("archive", "capture"):
            folder = archive if fault == "archive" else feeds
            marker = folder / "changed"
            marker.touch(mode=0o600)
        if fault == "root":
            root.rename(root.with_name(root.name + "-moved"))
            root.mkdir(mode=0o700)
        if fault == "generation":
            stamp.append(dict(before, driver="c" * 40))
        return {"all": {"population": {"scheduled": 2}}}

    monkeypatch.setattr(cv.join, "evaluate", evaluate)
    if fault is not None:
        with pytest.raises(Invalid):
            cv.run(root, suite)
        assert not (root / "cv162-ba1").exists()
        return
    raw = cv.report(root, suite)
    assert raw == cv.report(root, suite)
    result = r.store.record(raw, "bad")
    assert result["sources"] == before
    assert result["native_target"]["git"] == cv.TARGET[0]
    assert result["capture"] == pin
    assert result["groups"]["all"]["population"]["scheduled"] == 2
    assert not result["production_authorized_by_report"]
    assert not result["recognition_measured"]
    assert not result["physical_actions_measured"]
    assert not result["independent_validation"]
    assert result["synthetic_only"]
