"""HX859. Invented terminal events with the GP789 schema and BA1 labels."""

from copy import deepcopy
from itertools import product
import json

import pytest

from experiment import Invalid
import guard_takeover as gt
import temporal_endpoint_score as study
from test_boundary_trace import _event, _manifest
import test_guard_takeover as fake

F = fake.F
OFF = fake.ID
VARIANT = "holdout-0-001-0"
ROOM = "tune-0-007-0"
QUERY = "tune-0-012-0"
UNNAMED = "guard-0-024-0"
NEGATED = "guard-0-000-0"
CANCEL = "holdout-0-024-0"


def _rows(*keys):
    cases = {}
    for k in keys:
        label = {OFF: "off", VARIANT: "off", ROOM: "room_off", QUERY: "time"}.get(
            k, "none"
        )
        c = fake._case(k, control=label == "none", named=k != UNNAMED)
        cases[k] = dict(
            c,
            expected=label,
            action=label in ("off", "room_off"),
            onset=7 * F,
            end=47 * F,
        )
    events = fake._version(cases)["cooldown"]
    return cases, events, deepcopy(events), dict.fromkeys(cases, 40)


def _publish(event, *clips):
    event.update(
        clips=deepcopy(list(clips)), detected=len(clips), selected=len(clips), dropped=0
    )


def _assert_panel(panel):
    n = panel["n"]
    assert sum(panel[k] for k in ("both", "lost", "gained", "neither")) == n
    assert panel["base"]["published"] == panel["both"] + panel["lost"]
    assert panel["trial"]["published"] == panel["both"] + panel["gained"]
    for side in ("base", "trial"):
        counts = panel[side]
        assert counts["published"] + counts["unpublished"] == n
        assert (
            sum(counts[k] for k in ("no_detection", "detected_only", "selected_only"))
            == counts["unpublished"]
        )
        assert (
            counts["full"] <= min(counts["onset"], counts["end"]) <= counts["published"]
        )
    for k in ("detected", "selected"):
        assert panel[k + "_gained"] <= panel[k + "_increased"] <= n
        assert panel[k + "_lost"] <= panel[k + "_decreased"] <= n
    assert all(0 < v <= n for v in panel["veto"].values())


def test_first_publication_partition_and_independent_losses():
    rows = _rows(OFF, VARIANT, ROOM, QUERY)
    cases, base, trial, pulses = rows
    _publish(trial[OFF], fake._clip())
    _publish(base[VARIANT], fake._clip())
    trial[ROOM].update(detected=1, selected=1, dropped=1)
    pulses[QUERY] = None
    saved = deepcopy(rows)
    result = study.report(*rows)
    assert rows == saved
    assert [
        result[k]["n"] for k in ("all", "requests", "actions", "off", "f02", "controls")
    ] == [4, 4, 3, 3, 2, 0]
    assert result["f02"]["gained_full"] == result["f02"]["gained_full_uncut"] == 1
    assert result["f02"]["lost"] == result["f02"]["full_lost"] == 1
    assert result["all"]["trial"]["selected_only"] == 1
    assert result["all"]["selected_gained"] == 2
    assert result["all"]["selected_lost"] == 1
    assert result["all"]["veto"] == dict(
        lost_clip=1, detected_decreased=1, selected_decreased=1
    )
    for panel in result.values():
        assert panel["n"] == panel["with_pulse"]["n"] + panel["without_pulse"]["n"]
        assert panel["pulsed"] == panel["with_pulse"]["n"]
        assert panel["without_pulse"]["changed"] == 0
        for view in (panel, panel["with_pulse"], panel["without_pulse"]):
            _assert_panel(view)
    raw = json.dumps(result)
    assert not any(k in raw for k in (*cases, fake._clip()["shadow"]))
    assert result == json.loads(raw)


def test_unnamed_pulse_first_detection_selection_and_control_publication_are_separate():
    rows = _rows(UNNAMED, NEGATED, CANCEL)
    _, base, trial, pulses = rows
    assert study.report(*rows)["all"]["veto"] == {"unnamed_pulse": 1}
    trial[UNNAMED].update(detected=1, no_speech=1)
    out = study.report(*rows)
    assert out["unnamed"] == out["unaddressed"]
    assert out["unnamed"]["veto"] == dict(unnamed_pulse=1, unnamed_detection=1)
    assert (
        out["unnamed"]["trial"]["detected_only"]
        == out["unnamed"]["trial"]["no_speech"]
        == 1
    )
    trial[UNNAMED].update(no_speech=0, selected=1, dropped=1)
    _publish(trial[NEGATED], fake._clip())
    _publish(base[CANCEL], fake._clip())
    _publish(trial[CANCEL], fake._clip() | dict(shadow="invented change"))
    out = study.report(*rows)
    assert out["controls"]["veto"] == dict(
        unnamed_pulse=1,
        unnamed_detection=1,
        unnamed_selection=1,
        control_publication=2,
        displaced=1,
        lost_clip=1,
    )
    assert out["named_controls"]["n"] == 2
    assert out["prohibition"]["gained"] == out["withdrawal"]["substituted"] == 1
    assert out["controls"]["gained_full"] == 1 and out["requests"]["gained_full"] == 0
    assert out["f02"]["n"] == 0 and out["f02"]["veto"] == {}
    pulses[UNNAMED] = None
    with pytest.raises(Invalid, match="hx859_parity"):
        study.report(*rows)


@pytest.mark.parametrize(
    "before,after,detection,selection",
    [
        ((1, 1), (2, 1), 1, 0),
        ((2, 1), (2, 2), 0, 1),
        ((1, 1), (2, 2), 1, 1),
        ((0, 0), (2, 2), 1, 1),
        ((1, 0), (2, 1), 1, 1),
    ],
)
def test_increases_count_waves_and_only_veto_unnamed_without_publication(
    before, after, detection, selection
):
    rows = _rows(UNNAMED, NEGATED, OFF)
    for arm, (detected, selected) in zip(rows[1:3], (before, after), strict=True):
        for event in arm.values():
            event.update(
                detected=detected,
                selected=selected,
                dropped=selected,
                no_speech=detected - selected,
            )
    result = study.report(*rows)
    reasons = {"unnamed_pulse": 1}
    if detection:
        reasons["unnamed_detection"] = 1
    if selection:
        reasons["unnamed_selection"] = 1
    assert result["all"]["veto"] == result["unnamed"]["veto"] == reasons
    assert result["requests"]["veto"] == result["named_controls"]["veto"] == {}
    for group in ("all", "requests", "controls", "unnamed", "named_controls"):
        panel = result[group]
        assert panel["neither"] == panel["n"]
        for i, (k, increase) in enumerate(
            (("detected", detection), ("selected", selection))
        ):
            assert panel[k + "_increased"] == increase * panel["n"]
            assert panel["with_pulse"][k + "_increased"] == panel[k + "_increased"]
            assert panel["without_pulse"][k + "_increased"] == 0
            assert panel[k + "_gained"] == (before[i] == 0 < after[i]) * panel["n"]


_FULL = dict(full=True, late=False, early_end=False, disjoint=False)


@pytest.mark.parametrize(
    "span",
    [
        None,
        [],
        {},
        dict(full=True, disjoint=False),
        dict(_FULL, extra=False),
        dict(_FULL, full=1),
        dict(_FULL, late=0),
        dict(_FULL, early_end=None),
        dict(_FULL, disjoint=0.0),
        dict(_FULL, full=False),
        dict(_FULL, late=True),
        dict(_FULL, early_end=True),
        dict(_FULL, disjoint=True),
    ],
)
def test_coverage_requires_the_first_clips_exact_geometric_flags(monkeypatch, span):
    rows = _rows(OFF)
    _publish(rows[2][OFF], fake._clip())
    monkeypatch.setattr(study, "_coverage", lambda *_: span)
    with pytest.raises(Invalid, match="^hx859_coverage$"):
        study.report(*rows)


def test_internal_errors_are_not_misreported_as_bad_input(monkeypatch):
    rows = _rows(OFF)

    def broken(*_):
        raise KeyError("synthetic fault")

    monkeypatch.setattr(study, "_coverage", broken)
    assert study.report(*rows)["all"]["neither"] == 1
    _publish(rows[1][OFF], fake._clip())
    with pytest.raises(KeyError, match="synthetic fault"):
        study.report(*rows)


@pytest.mark.parametrize(
    "start,end,onset,finish,full,disjoint",
    [
        (7 * F, 47 * F, 1, 1, 1, 0),
        (7 * F, 47 * F - F // 2, 1, 0, 0, 0),
        (8 * F, 47 * F, 0, 1, 0, 0),
        (8 * F, 46 * F, 0, 0, 0, 0),
        (0, 7 * F, 0, 0, 0, 1),
        (47 * F, 65 * F, 0, 0, 0, 1),
    ],
)
def test_half_open_edges_use_only_first_clip(start, end, onset, finish, full, disjoint):
    rows = _rows(OFF)
    _publish(
        rows[2][OFF],
        fake._clip() | dict(start=start, end=end, leading_speech_cut=True),
        fake._clip(),
    )
    p = study.report(*rows)["f02"]
    assert tuple(p["trial"][k] for k in ("onset", "end", "full", "disjoint")) == (
        onset,
        finish,
        full,
        disjoint,
    )
    assert p["gained_full"] == full and p["gained_full_uncut"] == 0
    assert p["trial"]["cut"] == p["trial"]["multiple"] == p["duplicate"] == 1
    assert p["added_clips"] == p["trial"]["publications"] == 2
    assert p["veto"] == {"duplicate": 1}


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("AB", "BA", dict(reordered=1, displaced=1, first_changed=1)),
        ("A", "AB", dict(duplicate=1, competitor=1, added_clips=1)),
        (
            "A",
            "BA",
            dict(
                duplicate=1, competitor=1, added_clips=1, first_changed=1, displaced=1
            ),
        ),
        (
            "AB",
            "AC",
            dict(
                duplicate=1,
                competitor=1,
                substituted=1,
                added_clips=1,
                lost_clips=1,
                displaced=1,
            ),
        ),
        ("A", "AA", dict(duplicate=1, competitor=1, added_clips=1)),
        ("AA", "A", dict(lost_clips=1)),
        ("AB", "AB", {}),
    ],
)
def test_competition_counts_every_ordinal_and_copy(old, new, expected):
    rows = _rows(OFF)
    clips = {k: fake._clip() | dict(start=i * F) for i, k in enumerate("ABC")}
    for arm, seq in zip(rows[1:3], (old, new), strict=True):
        _publish(arm[OFF], *(clips[k] for k in seq))
    p = study.report(*rows)["all"]
    assert p["gained_full"] == p["lost"] == 0
    assert p["clip_changed"] == int(old != new)
    fields = (
        "duplicate",
        "competitor",
        "reordered",
        "substituted",
        "added_clips",
        "lost_clips",
        "displaced",
        "first_changed",
    )
    assert {k: p[k] for k in fields if p[k]} == expected
    assert bool(p["veto"]) == (old != new)
    if old == "A" and new == "AB":
        assert p["veto"] == dict(competitor=1, duplicate=1)
    if old == "AA":
        assert p["selected_lost"] == p["detected_lost"] == 0
        assert p["veto"] == dict(
            lost_clip=1, selected_decreased=1, detected_decreased=1
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("shadow", "different synthetic output"),
        ("kind", 1),
        ("solo", False),
        ("leading_speech_cut", True),
        ("command_tail", "unknown"),
        ("rms", 0.125),
        ("score", 0.9),
        ("end", 49 * F),
    ],
)
def test_each_stable_field_survives_when_counts_are_equal(field, value):
    rows = _rows(OFF)
    _publish(rows[1][OFF], fake._clip())
    _publish(rows[2][OFF], fake._clip() | {field: value})
    p = study.report(*rows)["all"]
    assert (
        p["substituted"] == p["displaced"] == p["lost_clips"] == p["added_clips"] == 1
    )
    assert p["veto"] == dict(displaced=1, lost_clip=1)
    rows[3][OFF] = None
    with pytest.raises(Invalid, match="hx859_parity"):
        study.report(*rows)


def test_gp789_sealed_synthetic_fixture_ignores_only_incidental_timings(
    tmp_path, monkeypatch
):
    cases, run = gt.load(*fake._inputs(tmp_path, monkeypatch))
    base, trial = run["strict"], deepcopy(run["strict"])
    trial[OFF]["clips"][0]["shadow_ms"] += 1
    trial[OFF]["max_wake_ms"] = trial[OFF]["trace"][0][2] = 17.0
    pulses = {OFF: None}
    p = study.report(cases, base, trial, pulses)["requests"]
    assert p["changed"] == 0 and not p["veto"]
    assert p["without_pulse"]["both"] == 1
    trial[OFF]["guard"] = 0
    with pytest.raises(Invalid, match="hx859_parity"):
        study.report(cases, base, trial, pulses)


def test_drop_and_incomplete_counts_cannot_be_repaired_by_later_gains():
    for detected, selected in product((0, 1), repeat=2):
        rows = _rows(OFF, VARIANT)
        for side, key in ((rows[1], OFF), (rows[2], VARIANT)):
            side[key].update(
                detected=detected,
                selected=selected * detected,
                dropped=selected * detected,
                incomplete=(1 - selected) * detected,
            )
        p = study.report(*rows)["f02"]
        assert p["base"] == p["trial"]
        assert p["detected_gained"] == p["detected_lost"] == detected
        assert p["selected_gained"] == p["selected_lost"] == selected * detected
        assert p["trial"]["incomplete"] == (1 - selected) * detected
        assert p["gained_full"] == 0 and p["neither"] == 2
        assert bool(p["veto"]) == bool(detected)


@pytest.mark.parametrize("tick", [0, -1, True, False, 1.0, "1", fake.N + 1])
def test_pulse_must_be_an_actual_frame(tick):
    rows = _rows(OFF)
    rows[3][OFF] = tick
    with pytest.raises(Invalid, match="hx859_pulse"):
        study.report(*rows)


@pytest.mark.parametrize(
    "bad,reason",
    [
        ("empty", "hx859_inventory"),
        ("missing", "hx859_inventory"),
        ("order", "hx859_inventory"),
        ("id", "hx859_identity"),
        ("sha", "bad_capture"),
        ("onset", "hx859_marks"),
        ("end", "hx859_marks"),
        ("request", "hx859_role"),
        ("action", "hx859_role"),
        ("named", "hx859_role"),
        ("goal", "hx859_role"),
        ("count", "bad_capture"),
        ("clip", "bad_clip"),
        ("trace", "hx859_identity"),
        ("missing_frames", "hx859_input"),
        ("missing_expected", "hx859_input"),
    ],
)
def test_reject_misaligned_or_ill_typed_inputs(bad, reason):
    rows = _rows(OFF, VARIANT)
    cases, _, trial, pulses = rows
    if bad == "empty":
        for d in rows:
            d.clear()
    elif bad == "missing":
        pulses.pop(VARIANT)
    elif bad == "order":
        trial[OFF] = trial.pop(OFF)
    elif bad == "id":
        trial[VARIANT]["id"] = OFF
    elif bad == "sha":
        trial[VARIANT]["sha256"] = "e" * 64
    elif bad in ("request", "action", "named"):
        cases[VARIANT][bad] = 1
    elif bad == "goal":
        cases[VARIANT][bad] = "f01"
    elif bad == "onset":
        cases[VARIANT][bad] = False
    elif bad == "end":
        cases[VARIANT][bad] = cases[VARIANT]["onset"]
    elif bad == "count":
        trial[VARIANT]["selected"] = False
    elif bad == "clip":
        _publish(trial[VARIANT], fake._clip() | dict(end=True))
    elif bad == "missing_frames":
        trial[VARIANT].pop("frames")
    elif bad == "missing_expected":
        cases[VARIANT].pop("expected")
    else:
        trial[VARIANT]["trace"][1][0] = 0.1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*rows)


def test_complete_synthetic_population_and_first_last_ticks():
    cases = {
        c["id"]: c for split in ("tune", "holdout", "guard") for c in _manifest(split)
    }
    events = {k: _event(c) for k, c in cases.items()}
    pulses = dict.fromkeys(cases)
    pulses[OFF] = 1
    pulses[VARIANT] = events[VARIANT]["frames"]
    result = study.report(cases, events, events, pulses)
    sizes = {
        "all": 1204,
        "requests": 222,
        "actions": sum(c["action"] for c in cases.values()),
        "off": 48,
        "f02": 28,
        "controls": 982,
        "unnamed": 602,
        "named_controls": 380,
        "unaddressed": 602,
        "prohibition": 88,
        "withdrawal": 32,
        "other_request": 124,
        "mention": 60,
        "deferred": 12,
        "invalid_or_ambiguous": 64,
    }
    assert {k: p["n"] for k, p in result.items()} == sizes
    assert result["f02"]["pulsed"] == 2
    assert not result["all"]["veto"]
    for panel in result.values():
        _assert_panel(panel)
        assert (
            panel["base"]["primary_crossed"]
            == panel["trial"]["secondary_crossed"]
            == panel["n"]
        )
        assert panel["changed"] == panel["gained_full"] == 0

    def counts(tree):
        if type(tree) is dict:
            for value in tree.values():
                counts(value)
        else:
            assert type(tree) is int and tree >= 0

    counts(result)
