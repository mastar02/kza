"""WT129-C. Fabricated VD86 signals and traces, without an inference engine."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import fresh_wake_misses as lab
from hybrid_run import encode, sha
from test_dual_phase_events import F, cross
import test_fresh_detection as fixture
from test_onset_evidence import _activity, _case, _ticks

sparse = fixture.lab


def _primary(event, score, *indices):
    for index in indices:
        event["trace"][index] = [score, *event["trace"][index][1:]]
    event["peak"] = score


@pytest.fixture(scope="module")
def panel(sparse):
    grid, native = sparse
    slots = [(case, x, m) for case, m, x in grid]
    events = deepcopy([native.get(i) for i in range(len(grid))])
    activity = [
        None if event is None else _activity(x, event["id"], m["sha256"])
        for (_, x, m), event in zip(slots, events, strict=True)
    ]
    cross(events[12], 1)
    events[12].update(detected=2, selected=1, dropped=1, incomplete=1, guard=3)
    # Four profiles of one control. Include repeated peaks, early and late
    # crossings, a detection with no publication and a secondary delivery.
    _primary(events[640], 0.20, 28, 29)
    _primary(events[641], 0.30, 67, 73)
    cross(events[641], 5, tick=41)
    cross(events[642], 1)
    cross(events[642], 5)
    events[642].update(detected=1, selected=1, dropped=1)
    _primary(events[643], float(np.nextafter(np.float32(0.4), np.float32(0))), 32)
    return slots, events, activity


@pytest.fixture(scope="module")
def result(panel):
    return lab.report(*panel)


def test_complete_population_and_furthest_stage(result):
    assert result["slots"] == 1536 and result["readable"] == 25
    g = result["groups"]
    assert g["all"]["stages"] == dict(
        unavailable=1511,
        no_crossing=14,
        crossing_no_detection=2,
        detected_no_publication=3,
        published=6,
    )
    # The first publication can be primary even when the tape also shows
    # a later secondary publication. Multiple detections never add slots.
    assert g["all"]["first_kind"] == dict(primary=4, secondary=2)
    assert g["all"]["by_crossing"]["both"]["published"] == 1
    assert g["all"]["by_crossing"]["both"]["detected_no_publication"] == 1
    assert g["all"]["unpublished_flags"] == dict(
        selected=2,
        guard=1,
        dropped=2,
        no_speech=1,
        incomplete=1,
        ft97_eligible=2,
        ft97_opportunity=0,
    )
    for key, count in {
        "requests": 768,
        "controls": 768,
        "split/evaluation": 1024,
        "split/design": 512,
        "off_literal": 24,
        "off_local_variant": 96,
        "goal/f02": 120,
        "off_room": 96,
        "evaluation/off_literal": 16,
        "design/off_literal": 8,
        "evaluation/far/off_literal": 4,
        "profile/near/controls": 192,
        "profile/far/requests": 192,
        "family/television": 48,
    }.items():
        assert g[key]["slots"] == count
    for group in g.values():
        s = group["stages"]
        assert sum(s.values()) == group["slots"] == s["unavailable"] + group["readable"]
        assert group["unpublished_readable"] + s["published"] == group["readable"]
        assert s["published"] == sum(group["first_kind"].values())
        for stage, n in s.items():
            if stage != "unavailable":
                assert n == sum(row[stage] for row in group["by_crossing"].values())
        for path in ("primary", "secondary"):
            assert group["readable_signals"][path]["peak"]["n"] == group["readable"]
            assert (
                group["unpublished_signals"][path]["peak"]["n"]
                == group["unpublished_readable"]
            )
        grid = group["primary_sensitivity"]
        current = grid["p40"]["crossed"]
        assert current == sum(
            sum(group["by_crossing"][k].values()) for k in ("both", "primary_only")
        )
        assert grid["p20"]["crossed"] >= grid["p30"]["crossed"] >= current
        for cell in grid.values():
            assert cell["crossed"] == current + cell["additional"]
            assert (
                cell["additional"]
                == cell["additional_published"] + cell["additional_unpublished"]
            )
            assert (
                cell["additional"]
                == cell["additional_neither"] + cell["additional_secondary_only"]
            )


def test_primary_grid_keeps_secondary_publication_separate(result):
    g = result["groups"]
    assert result["primary_grid"] == {
        "p20": 0.20000000298023224,
        "p30": 0.30000001192092896,
        "p40": 0.4000000059604645,
    }
    assert result["secondary_threshold"] == 0.550000011920929
    grid = g["controls"]["primary_sensitivity"]
    assert grid["p20"] == dict(
        crossed=4,
        additional=3,
        additional_published=1,
        additional_unpublished=2,
        additional_neither=1,
        additional_secondary_only=2,
    )
    assert grid["p30"] == dict(
        crossed=3,
        additional=2,
        additional_published=1,
        additional_unpublished=1,
        additional_neither=0,
        additional_secondary_only=2,
    )
    assert grid["p40"]["crossed"] == 1 and grid["p40"]["additional"] == 0
    assert g["requests"]["primary_sensitivity"]["p20"]["additional"] == 0
    assert (
        g["controls"]["readable_signals"]["secondary"]["first_cross_time"][
            "from_onset_ms"
        ]["n"]
        == 3
    )
    assert g["controls"]["stages"]["published"] == 1


def test_signed_frame_end_offsets_and_no_fabricated_zero_time(panel, result):
    g = result["groups"]
    slot = panel[0][640][2]
    early = g["evaluation/near/controls"]["unpublished_signals"]["primary"]
    assert early["peak"]["n"] == 3 and early["peak"]["max"] == 0.20000000298023224
    time = early["peak_time"]
    assert time["before_active"] == 1 and time["after_active"] == 0
    assert time["from_onset_ms"]["n"] == 1
    assert time["from_onset_ms"]["p50"] == (29 * F - slot["onset"]) // 16 < 0
    assert time["from_active_onset_ms"]["p95"] == (29 * F - slot["active_onset"]) // 16
    assert early["first_cross_time"]["from_onset_ms"] == dict(
        n=0, min=None, max=None, p50=None, p95=None, p99=None
    )
    late = g["evaluation/far/controls"]["unpublished_signals"]["primary"]
    assert late["peak_time"]["after_active"] == 1
    assert late["peak_time"]["from_onset_ms"]["max"] == (68 * F - slot["onset"]) // 16
    assert (
        g["evaluation/music/controls"]["readable_signals"]["primary"]["peak"]["max"]
        < 0.4
    )


def test_no_slots_available_keeps_all_positions():
    empty = [(c, x, m) for c, m, x in fixture._slots({})]
    report = lab.report(empty, [None] * 1536, [None] * 1536)
    for g in report["groups"].values():
        assert g["slots"] == g["stages"]["unavailable"]
        assert g["readable"] == g["unpublished_readable"] == 0
        assert g["unpublished_signals"]["primary"]["peak"]["max"] is None


def test_output_is_bounded_synthetic_and_clock_independent(panel, result, capsys):
    slots, events, activities = panel
    before = sha(encode((events, activities)))
    blob = encode(result)
    assert len(blob) < 2**20 and b"synthetic-sentinel" not in blob
    assert b"blind-vd86" not in blob and b"vd86-v" not in blob
    assert all(c["text"].encode() not in blob for c, _, _ in slots)
    assert result["synthetic_only"] is True
    for k in (
        "physical_actions_measured",
        "functional_success_measured",
        "independent_validation",
        "production_authorized_by_report",
    ):
        assert result[k] is False
    changed = deepcopy(events)
    changed[4]["trace"][0] = [0.0, 0.0, 2.0]
    changed[4]["max_wake_ms"] = 2.0
    changed[4]["clips"][1]["shadow_ms"] += 1
    assert encode(lab.report(slots, changed, activities)) == blob
    assert before == sha(encode((events, activities)))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("axis,limit", [(0, 0.4), (1, 0.55)])
def test_first_crossing_precedes_tied_peak_and_uses_inclusive_f32(axis, limit):
    threshold = float(np.float32(limit))
    below = float(np.nextafter(np.float32(limit), np.float32(0)))
    trace = [[0.0, 0.0, 1.0] for _ in range(4)]
    for row, score in zip(trace, (below, limit, 0.875, 0.875), strict=True):
        row[axis] = score
    assert lab._signal(trace[:1], axis, threshold) == (below, F, None)
    assert lab._signal(trace, axis, threshold) == (0.875, 3 * F, 2 * F)
    assert lab._signal(trace, 1 - axis, threshold) == (0.0, None, None)


@pytest.mark.parametrize("first,opportunity", [(10, 0), (11, 1), (13, 0)])
def test_secondary_opportunity_never_grants_detection(first, opportunity):
    slot, event, activity = _case(_ticks(first))
    slot[1].setflags(write=False)
    slot[2].update(onset=0, active_onset=first * F, active_end=30 * F)
    g = lab._group([lab._observe(slot, event, activity)])
    assert g["unpublished_flags"]["ft97_eligible"] == 1
    assert g["unpublished_flags"]["ft97_opportunity"] == opportunity
    assert g["by_crossing"]["secondary_only"]["crossing_no_detection"] == 1
    assert g["stages"]["published"] == 0
    assert all(cell["crossed"] == 0 for cell in g["primary_sensitivity"].values())


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda s, e, a: s.pop(), "wt129c_slots"),
        (lambda s, e, a: e.append(None), "wt129c_slots"),
        (lambda s, e, a: a.pop(), "wt129c_slots"),
        (lambda s, e, a: s.reverse(), "vd86m_position"),
        (lambda s, e, a: s.__setitem__(5, s[4]), "vd86m_position"),
        (lambda s, e, a: e.__setitem__(5, e[4]), "ea1_order"),
        (lambda s, e, a: e.__setitem__(0, e[4]), "ft116g_baseline_grid"),
        (lambda s, e, a: e.__setitem__(4, None), "ft116g_baseline_grid"),
        (lambda s, e, a: a.__setitem__(0, a[4]), "wt129c_hole"),
        (lambda s, e, a: a.__setitem__(4, None), "wt129c_activity"),
        (lambda s, e, a: a[4].update(extra="sentinel"), "wt129c_activity"),
        (lambda s, e, a: a[4].update(id=a[5]["id"]), "ft97_pcm"),
        (lambda s, e, a: a[4].update(sha256="0" * 64), "ft97_pcm"),
        (lambda s, e, a: a[4]["activity"].pop(), "ft97_pcm"),
        (lambda s, e, a: a[4]["activity"][-1].__setitem__(1, 0.75), "ft97_level"),
        (lambda s, e, a: a[4]["activity"][-1].__setitem__(0, 0.1), "ft97_level"),
        (lambda s, e, a: a[4]["activity"][0].__setitem__(0, True), "ft97_level"),
        (lambda s, e, a: e[4].update(sha256="0" * 64), "bad_capture"),
        (lambda s, e, a: e[4].update(threshold=0.4), "invalid_trace"),
        (lambda s, e, a: e[4].update(incomplete=1), "ea1_balance"),
        (lambda s, e, a: e[4]["clips"][1].update(rms=0.93), "vd54f_rms"),
        (lambda s, e, a: e[4]["clips"][0].update(shadow_ms=1), "sfw2_verifier"),
        (lambda s, e, a: e[4]["trace"][-1].__setitem__(0, 0.99), "invalid_trace"),
    ],
)
def test_rejects_inconsistent_evidence(panel, edit, reason):
    slots = list(panel[0])
    events, activities = deepcopy(panel[1:])
    edit(slots, events, activities)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(slots, events, activities)


@pytest.mark.parametrize(
    "change,reason",
    [
        ("sample", "vd86w_pcm"),
        ("writeable", "wt129c_activity"),
        ("active", "vd86m_pair"),
    ],
)
def test_rejects_sample_or_annotation_drift(panel, change, reason):
    slots = list(panel[0])
    c, x, m = slots[4]
    if change == "active":
        m = dict(m, active_onset=m["active_onset"] + 320)
    else:
        x = x.copy()
        if change == "sample":
            x[-1] += np.float32(1 / 32768)
            x.setflags(write=False)
    slots[4] = (c, x, m)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(slots, *panel[1:])


def test_detection_without_score_crossing_keeps_observed_stage(panel):
    slots, events, activities = panel
    changed = deepcopy(events)
    changed[640].update(detected=1, no_speech=1)
    g = lab.report(slots, changed, activities)["groups"]["controls"]
    assert g["by_crossing"]["neither"]["detected_no_publication"] == 1
    assert g["stages"]["detected_no_publication"] == 2
    assert g["stages"]["crossing_no_detection"] == 1
    assert g["unpublished_flags"]["no_speech"] == 1
    assert g["stages"]["published"] == 1


@pytest.mark.parametrize("delta", [-321, -320, -1, 0, 1, 320, 321])
def test_offsets_preserve_sign_on_the_grid_and_reject_partial_ms(delta):
    end = 30 * F
    if delta % 16:
        with pytest.raises(Invalid, match="^wt129c_alignment$"):
            lab._offset(end, end - delta)
    else:
        assert lab._offset(end, end - delta) == delta / 16


@pytest.mark.parametrize(
    "slot,incorrect",
    [(4, "primary_only"), (7, "both"), (640, "unknown"), (642, "secondary_only")],
)
def test_rejects_disagreement_with_ft97_even_when_one_axis_matches(
    panel, monkeypatch, slot, incorrect
):
    sample = tuple(rows[slot] for rows in panel)
    _, state, n, candidates = lab.evidence._inspect(*sample)
    monkeypatch.setattr(
        lab.evidence, "_inspect", lambda *_: (incorrect, state, n, candidates)
    )
    with pytest.raises(Invalid, match="^wt129c_crossing$"):
        lab._observe(*sample)


def test_no_additional_crossing_at_the_recorded_primary_threshold(panel):
    row = lab._observe(*(rows[640] for rows in panel))
    drift = row._replace(primary=row.primary._replace(peak=lab.THRESHOLD))
    with pytest.raises(Invalid, match="^wt129c_reference$"):
        lab._group([drift])
