"""Independent generated clocks for QD10-S. No model or stored input."""

import copy

import pytest

import quiet_trigger_score as score
from experiment import Invalid

F = score.geometry.FRAME
VAD = score.replay.SILENT_VAD
RMS = score.replay.SILENT_RMS
GATE = score.replay.GATE


def observation(mask=True):
    frames = [(0.0, RMS)] * 54
    frames[27] = (VAD, 0.0)
    trace = [
        [GATE if i in (24, 25, 26, 27, 52, 53) else 0.0, 0.0, 10.0] for i in range(54)
    ]
    if not mask:
        frames = [(VAD, 0.0)] * 54
    clip = dict(
        start=24 * F,
        end=25 * F,
        leading_speech_cut=False,
        command_tail="quiet",
        score=GATE,
    )
    event = dict.fromkeys(score.geometry.NATIVE, 0)
    event.update(trace=trace, clips=[clip], detected=1, selected=1, peak=GATE)
    a, b = event, copy.deepcopy(event)
    b["trace"][0][2] = 11.0
    case = dict(id="a", sha256="0" * 64, onset=24 * F, end=25 * F)
    witness = dict(
        schema="nexa-synthetic-quiet-trigger-v1",
        index=0,
        id="a",
        sha256=case["sha256"],
        frames=54,
        low26=3 if mask else 0,
        raw=6,
        masked=3 if mask else 0,
        valid=3 if mask else 6,
    )
    return case, a, b, frames, witness


def test_current_included_after_exactly_26_frames_and_clocks_excluded():
    for flag in (False, True):
        case, a, b, frames, w = observation(flag)
        assert score.check_row(0, case, a, b, frames, w) == w
        raw, valid = score.recount(0, "a", "0" * 64, a["trace"], frames)
        assert raw == w
        assert list(valid) == ([24, 27, 52] if flag else [24, 25, 26, 27, 52, 53])


@pytest.mark.parametrize("pair", [(0.0, 0.0041), (VAD, 0.0), (1.0, RMS)])
def test_high_frame_splits_runs(pair):
    case, a, b, frames, w = observation()
    frames[12] = pair
    raw, valid = score.recount(0, "a", "0" * 64, a["trace"], frames)
    assert list(valid) == [24, 25, 26, 27, 52] and raw["low26"] == 1
    with pytest.raises(Invalid, match="counter"):
        score.check_row(0, case, a, b, frames, w)


@pytest.mark.parametrize(
    "key",
    [
        "index",
        "id",
        "sha256",
        "schema",
        "frames",
        "low26",
        "raw",
        "masked",
        "valid",
        "extra",
    ],
)
def test_side_is_canonical(key):
    args = observation()
    args[-1][key] = False
    with pytest.raises(Invalid, match="counter"):
        score.check_row(0, *args)


@pytest.mark.parametrize("idx", [0, 1])
def test_both_columns_frozen(idx):
    args = observation()
    args[2]["trace"][20][idx] = 0.5
    with pytest.raises(Invalid, match="trace"):
        score.check_row(0, *args)


def test_cannot_justify_clip_with_suppressed_crossing():
    args = observation()
    args[2]["clips"][0].update(start=25 * F, end=26 * F + F // 2)
    with pytest.raises(Invalid, match="trigger"):
        score.check_row(0, *args)
    args[2]["clips"][0]["score"] = None
    with pytest.raises(Invalid, match="trigger"):
        score.check_row(0, *args)
    args[2]["clips"][0]["score"] = GATE
    args[2]["clips"][0].update(end=27 * F + F // 2)
    assert score.check_row(0, *args) == args[-1]
    args[2]["detected"] = 4
    with pytest.raises(Invalid, match="balance"):
        score.check_row(0, *args)


@pytest.mark.parametrize("key", [*score.geometry.NATIVE, "clips"])
def test_untouched_wave_has_identical_decision(key):
    args = observation(False)
    if key == "clips":
        args[2][key][0]["end"] += F // 2
    else:
        args[2][key] += 1
    with pytest.raises(Invalid, match="unaffected"):
        score.check_row(0, *args)


def test_first_complete_and_first_ready_are_different():
    c, a, b, _, w = observation()
    b["clips"][0]["leading_speech_cut"] = True
    d = score.tally(c, w, a, b)
    assert (d["a_first_full"], d["b_first_full"], d["less_first_ready"]) == (1, 1, 1)
    b["clips"][0]["start"] += F // 2
    d = score.tally(c, w, a, b)
    assert d["less_first_full"] == 1 and d["more_unmarked_late"] == 0
    b["clips"][0]["leading_speech_cut"] = False
    assert score.tally(c, w, a, b)["more_unmarked_late"] == 1


def test_preflight_rejects_no_rows_and_mixed_commits(tmp_path):
    with pytest.raises(Invalid, match="arms"):
        score.summarize({}, {"a": {}, "b": {}}, {}, {})
    with pytest.raises(Invalid, match="build"):
        score.frozen(
            tmp_path,
            [("a", "r1", "1" * 40, "0" * 64), ("b", "r2", "2" * 40, "0" * 64)],
            "1" * 64,
        )


def grid(mask=True):
    cases, events, activity, side = {}, {"a": {}, "b": {}}, {}, {}
    for arm in ("tone", "shift", "floor"):
        for j in range(204):
            index = len(cases)
            key = f"example-{index}"
            c, a, b, frames, w = observation(mask)
            group = "request" if j < 100 else "control" if j < 200 else "empty"
            cases[key] = dict(
                c, id=key, group=group, expected="off" if j < 20 else "none", arm=arm
            )
            activity[key] = {"activity": frames}
            side[key] = dict(w, id=key, index=index)
            if mask and arm == "tone":
                a["no_speech"] = 1
            events["a"][key], events["b"][key] = a, b
    return cases, events, activity, side


def test_total_clocks_positions_vetoes_and_subgroups(monkeypatch):
    cases, events, activity, side = grid()
    with pytest.raises(Invalid, match="contrast"):
        score.summarize(cases, events, activity, side)
    monkeypatch.setattr(score, "CLOCK", 54 * 612)
    with pytest.raises(Invalid, match="contrast"):
        score.summarize(*grid(False))
    report = score.summarize(cases, events, activity, side)
    assert not report["capture_vetoes"]
    assert report["groups"]["tone/local_off"]["less_no_speech"] == 20
    events["b"]["example-0"]["clips"] = []
    events["b"]["example-100"]["clips"] *= 2
    assert score.summarize(cases, events, activity, side)["capture_vetoes"] == [
        "tone/control/more_deliveries",
        "tone/control/more_multiple",
        "tone/local_off/less_first_full",
        "tone/request/less_first_full",
    ]
    cases["example-1"]["expected"] = "on"
    with pytest.raises(Invalid, match="count"):
        score.summarize(cases, events, activity, side)


def test_baseline_cannot_claim_extra_detections():
    args = observation()
    args[1].update(detected=5, guard=2)
    with pytest.raises(Invalid, match="balance"):
        score.check_row(0, *args)


def test_pinned_sidecar_publication_and_offline_verification(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    out = root / "qd10s-example.json"
    b = root / "rc45qd10r2"
    b.mkdir()
    directory = root / "rc45qd10r1"
    directory.mkdir()
    data = b"{}\n"
    side = b / "capture.jsonl.qd10.jsonl"
    side.write_bytes(data)
    (directory / "activity.jsonl").write_bytes(data)
    pin = score.sha(data)
    arms = [("a", directory.name, "a" * 40, pin), ("b", b.name, "a" * 40, pin)]
    # Bind real source files while exercising only the IO envelope.
    monkeypatch.setattr(score.exp, "source", lambda: {"git": "a" * 40, "dirty": False})
    monkeypatch.setattr(
        score.reads, "inventory", lambda root, rows: {"b": {"label": b.name}}
    )
    monkeypatch.setattr(
        score.reads, "load", lambda root, inventory: ({}, {}, directory / "waves", {})
    )
    monkeypatch.setattr(score.reads, "ACTIVITY", pin)
    monkeypatch.setattr(score.replay, "indexed", lambda raw, cases: {})
    monkeypatch.setattr(score, "summarize", lambda *args: {"total": {"cases": 0}})
    digest = score.run(root, out, arms, pin)
    assert (
        digest == score.sha(out.read_bytes()) == score.run(root, out, arms, pin, digest)
    )
    with pytest.raises(Invalid, match="exists"):
        score.run(root, out, arms, pin)
    side.write_bytes(b"mutated")
    with pytest.raises(Invalid, match="side"):
        score.run(root, out, arms, pin, digest)
    out.write_bytes(b"other")
    with pytest.raises(Invalid, match="pin"):
        score.run(root, out, arms, pin, digest)
