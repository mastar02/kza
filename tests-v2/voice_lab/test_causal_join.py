"""CV162-B uses only synthetic intervals, marks and LP157 records."""

from copy import deepcopy
import json

import numpy as np
import pytest

import causal_join as join
from causal_voice import intervals
from experiment import Invalid
import sealed_wire as wire

F = wire.FRAME
N = 96
PCM = np.frombuffer(bytes(N * F * 4), dtype="<f4")
CASE = dict(request=True, split="design", cohort="reference", goal="f02", text="canary")
MARKS = dict(samples=PCM.size, onset=3 * F + 200, end=20 * F + 100, profile="near")


def _clip(start=5 * F, end=16 * F + F // 2, kind=1, cut=False):
    return dict(
        start=start,
        end=end,
        kind=kind,
        leading_speech_cut=cut,
        matches=1,
        score=0.5,
        rms=0.125,
        solo=True,
        ambiguous=False,
        parent=None,
    )


def _arm(enabled, clips):
    n = len(clips)
    return dict(
        enabled=enabled,
        clips=clips,
        replies=[],
        published=n,
        selected=n,
        detected=n,
        dropped=0,
        guard=0,
        incomplete=0,
        no_speech=0,
        followups=0,
    )


def _row(i, clips):
    # Deliberately give the disabled arm full coverage even with no enabled clip.
    row = dict(
        i=i,
        frames=N,
        bytes_sha256="b" * 64,
        arms=[_arm(False, [_clip(0, 40 * F)]), _arm(True, clips)],
    )
    return wire.validate(row, wire.Record(i, N, "b" * 64), "ab")


def _decision(route="attached", start=1, end=21):
    closed = route not in ("none", "open")
    return dict(
        route=route,
        closed=closed,
        start=start * F if route != "none" else None,
        end=end * F if route != "none" else None,
        observed=(end + 10 * closed) * F if route != "none" else None,
    )


def _grid(monkeypatch, *pairs):
    monkeypatch.setitem(join.ft97.COUNTS, "vd86", len(pairs))
    return (
        [(dict(CASE), PCM, dict(MARKS)) for _ in pairs],
        [_row(i, clips) for i, (clips, _) in enumerate(pairs)],
        [d for _, d in pairs],
    )


@pytest.mark.parametrize("kind,cut", [(1, False), (5, True)])
def test_half_frame_wait_at_limit_retains_veto_and_exact_geometry(
    monkeypatch, kind, cut
):
    d = _decision()
    assert intervals(
        [0] * 7 + [1] * 10 + [0] * 14, lead=6, quiet_frames=14, keep=4
    ) == ((d["start"], d["end"], True),)
    args = _grid(monkeypatch, ([_clip(kind=kind, cut=cut)], d))
    frozen = deepcopy(args[1:])
    c = join.evaluate("vd86", *args)["all"]
    assert args[1:] == frozen
    assert c["routes"]["attached"] == 1
    for k in ("native", "joined"):
        assert c[k]["veto"] == cut and c[k]["published"] == 1
        assert (c[k]["primary"], c[k]["secondary"]) == (kind == 1, kind == 5)
    before, after = c["native"], c["joined"]
    assert before["samples"] == 11 * F + F // 2
    assert before["late"] == before["early_end"] == 1
    assert before["incomplete_no_cut"] == int(not cut)
    assert after["samples"] == 20 * F
    assert after["complete"] == after["onset_covered"] == 1
    assert after["complete_no_cut"] == int(not cut)
    delta = c["change"]
    assert delta["estimated_wait_samples"] == 14 * F and delta["waited"] == 1
    assert delta["added_start_samples"] == 4 * F
    assert delta["added_end_samples"] == 4 * F + F // 2
    assert delta["added_samples"] == after["samples"] - before["samples"]
    assert delta["restored_start_samples"] == 2 * F - 200
    assert delta["restored_end_samples"] == 3 * F + F // 2 + 100
    assert (
        delta["restored_samples"]
        == after["covered_samples"] - before["covered_samples"]
    )
    assert delta["outside_marks_samples"] == 3 * F + 100
    assert delta["gained_onset"] == delta["gained_end"] == delta["gained_complete"] == 1
    assert delta["gained_complete_no_cut"] == int(not cut)
    assert delta["gained_complete_veto"] == int(cut)


@pytest.mark.parametrize(
    "clip,d",
    [
        (_clip(), _decision("none")),
        (_clip(), _decision("open", 1, 81)),
        (_clip(), _decision("open", 70, N)),
        (_clip(), _decision("late", 1, 22)),
        (_clip(end=16 * F), _decision("late")),
        (_clip(), _decision("late", 16, 28)),  # half a frame overlaps
        (_clip(start=6 * F), _decision("disjoint", 0, 6)),
        (
            _clip(end=7 * F),
            _decision("disjoint", 7, 26),
        ),  # touch takes precedence over late
    ],
)
def test_no_attachment_preserves_entire_first_column(monkeypatch, clip, d):
    c = join.evaluate("vd86", *_grid(monkeypatch, ([clip], d)))["all"]
    assert c["routes"][d["route"]] == sum(c["routes"].values()) == 1
    assert c["native"] == c["joined"] and c["native"]["published"] == 1
    assert not any(c["change"].values()) and not any(c["shadow"].values())


def test_partial_recovery_and_wait_without_extra_samples(monkeypatch):
    args = _grid(
        monkeypatch,
        ([_clip()], _decision(start=4, end=17)),
        ([_clip(0, 21 * F)], _decision()),
        ([_clip(0, 40 * F)], _decision()),
    )
    c = join.evaluate("vd86", *args)["all"]
    d = c["change"]
    assert c["routes"]["attached"] == 3 and d["changed"] == 1
    assert d["waited"] == 2 and d["estimated_wait_samples"] == 20 * F
    assert d["restored_start_cases"] == d["restored_end_cases"] == 1
    assert d["added_samples"] == d["restored_samples"] == F + F // 2
    assert d["gained_onset"] == d["gained_end"] == d["gained_complete"] == 0
    assert c["joined"]["incomplete_no_cut"] == 1


@pytest.mark.parametrize("onset,end", [(0, F), (21 * F, N * F)])
def test_added_context_outside_marks_cannot_earn_coverage(monkeypatch, onset, end):
    args = _grid(monkeypatch, ([_clip()], _decision()))
    args[0][0][2].update(onset=onset, end=end)
    c = join.evaluate("vd86", *args)["all"]
    delta = c["change"]
    assert c["native"]["disjoint"] == c["joined"]["disjoint"] == 1
    assert delta["restored_samples"] == delta["gained_complete"] == 0
    assert delta["outside_marks_samples"] == delta["added_samples"] > 0


def test_first_enabled_clip_only_not_best_or_last(monkeypatch):
    args = _grid(monkeypatch, ([_clip(), _clip(0, 40 * F)], _decision()))
    a = join.evaluate("vd86", *args)
    assert a["all"]["population"]["multiple_publications"] == 1
    assert a["all"]["change"]["gained_complete"] == 1
    clips = args[1][0]["arms"][1]["clips"]
    clips[1] = _clip(0, 30 * F, kind=5, cut=True)
    assert join.evaluate("vd86", *args) == a
    clips.reverse()
    b = join.evaluate("vd86", *args)["all"]
    assert b["native"]["complete"] == b["joined"]["veto"] == 1
    assert b["change"]["gained_complete"] == 0


def test_shadow_is_separate_even_for_complete_reference_and_control(monkeypatch):
    args = _grid(
        monkeypatch,
        ([], _decision("shadow")),
        ([], _decision("none")),
        ([], _decision("shadow")),
        ([], _decision("open", 1, 81)),
    )
    args[0][2][0].update(request=False, cohort="control", split="evaluation")
    args[0][2][2].update(profile="music")
    args[0][3][0].update(cohort="variant")
    g = join.evaluate("vd86", *args)
    assert g["all"]["population"]["no_native"] == 4
    assert g["all"]["routes"]["shadow"] == g["all"]["shadow"]["complete"] == 2
    assert g["off_literal"]["shadow"]["complete"] == 1
    assert g["off_variant"]["routes"]["open"] == 1
    assert g["profile/music/control"] == g["split/evaluation/control"] == g["control"]
    assert g["control"]["shadow"]["closed"] == 1
    for k in ("change", "native", "joined"):
        assert not any(g["all"][k].values())
    assert "canary" not in json.dumps(g)
    assert all(
        type(n) is int and n >= 0
        for cell in g.values()
        for table in cell.values()
        for n in table.values()
    )


@pytest.mark.parametrize(
    "suite,n,holes",
    [
        ("ba1", 1204, set()),
        ("vd54", 240, {90, 91, 144, 145}),
        ("vd86", 1536, {*range(160, 164), *range(504, 508)}),
    ],
)
def test_real_slot_counts_keep_holes_in_denominator(suite, n, holes):
    slots, rows, decisions = [], [], []
    for i in range(n):
        marks = dict(MARKS, profile="far" if i % 2 else "near")
        if i in holes:
            slots.append(
                (CASE, None, None if suite == "vd54" else {"profile": marks["profile"]})
            )
            rows.append(None)
            decisions.append(None)
        else:
            slots.append((CASE, PCM, marks))
            rows.append(_row(i, []))
            decisions.append(_decision("none"))
    g = join.evaluate(suite, slots, rows, decisions)
    assert g["all"]["population"] == dict(
        scheduled=n,
        observed=n - len(holes),
        unavailable=len(holes),
        no_native=n - len(holes),
        multiple_publications=0,
    )
    assert g["all"]["routes"]["none"] == n - len(holes)
    assert g["profile/far/all"]["population"]["unavailable"] == len(holes) // 2


@pytest.mark.parametrize(
    "edit",
    [
        {"route": "late"},
        {"route": "shadow"},
        {"route": "none"},
        {"route": "disjoint"},
        {"route": "attached", "extra": 1},
        {"closed": 1},
        {"observed": 30 * F},
        {"start": True},
        {"start": F - 1},
        {"end": None},
        {"end": 80 * F, "observed": 90 * F},
        _decision("open", 1, 80),
        _decision("open", 1, 97),
        _decision("attached", 1, 12),
        dict(_decision("none"), closed=True),
    ],
)
def test_last_decision_cannot_be_invalid_or_consume_an_extra_frame(monkeypatch, edit):
    args = _grid(monkeypatch, ([_clip()], _decision()), ([_clip()], _decision()))
    args[2][-1].update(edit)
    with pytest.raises(Invalid):
        join.evaluate("vd86", *args)


@pytest.mark.parametrize(
    "fault",
    [
        "length",
        "row",
        "decision",
        "slot",
        "hole_row",
        "hole_decision",
        "index",
        "frames",
        "marks",
        "arm",
        "count",
        "group",
    ],
)
def test_binding_and_last_position_fail_closed(monkeypatch, fault):
    slots, rows, decisions = _grid(
        monkeypatch, ([_clip()], _decision()), ([_clip()], _decision())
    )
    c, _, m = slots[-1]
    r = rows[-1]
    a = r["arms"][1]
    if fault == "length":
        decisions.pop()
    elif fault == "row":
        rows[-1] = None
    elif fault == "decision":
        decisions[-1] = None
    elif fault == "slot":
        slots[-1] = None
    elif fault.startswith("hole"):
        slots[-1] = (c, None, m)
        if fault == "hole_row":
            decisions[-1] = None
        else:
            rows[-1] = None
    elif fault == "index":
        rows.reverse()
    elif fault == "frames":
        r["frames"] -= 1
    elif fault == "marks":
        m["end"] = PCM.size + 1
    elif fault == "arm":
        r["arms"].reverse()
    elif fault == "count":
        a["published"] = 0
    elif fault == "group":
        c["request"] = False
    with pytest.raises(Invalid):
        join.evaluate("vd86", slots, rows, decisions)


@pytest.mark.parametrize(
    "edit",
    [
        {"kind": 3},
        {"kind": True},
        {"leading_speech_cut": 0},
        {"start": F // 2},
        {"end": 9 * F + 1},
        {"end": 5 * F},
        {"end": PCM.size + F},
    ],
)
def test_refuse_malformed_first_clip_even_if_second_is_valid(monkeypatch, edit):
    args = _grid(monkeypatch, ([_clip(), _clip()], _decision()))
    args[1][0]["arms"][1]["clips"][0].update(edit)
    with pytest.raises(Invalid):
        join.evaluate("vd86", *args)
