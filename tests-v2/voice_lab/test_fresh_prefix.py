"""FT116-G. Full VD86 assignment with fabricated signals and native events."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import fresh_detection as detection
import fresh_prefix as prefix
from hybrid_run import encode, sha
from test_dual_phase_events import F, idle, publish
from test_fresh_detection import _dump, _slots, _streams


@pytest.fixture(scope="module")
def lab():
    sources = {}
    for i in (1, 129, 131, 143, 160, 255):
        wave = np.zeros(12 * 1920, dtype="<f4")
        wave[1920:-1920] = (i + 8) / 1024
        sources[i] = wave
    slots = list(_slots(sources))
    a = {
        k: idle(dict(marks, id=detection.label(k)))
        for k, (_, marks, pcm) in enumerate(slots)
        if pcm is not None
    }

    def clip(k, start, *, kind=1, end=64):
        c = publish(a[k], kind, first=start, last=end, tick=min(start + 15, end - 1))
        x = slots[k][2][start * F : end * F]
        c["rms"] = float(np.float32(np.sqrt(np.square(x, dtype=np.float64).mean())))
        return c

    # Missing overlap inputs do not change the pairings.
    clip(4, 33)["leading_speech_cut"] = True
    clip(4, 70, kind=5, end=100)
    clip(7, 30)["solo"] = False
    clip(516, 33)
    clip(517, 31)
    clip(518, 23)
    clip(519, 33, kind=5)
    clip(524, 27, end=41)["command_tail"] = "continued"
    clip(572, 48)
    clip(640, 32)
    b = deepcopy(a)
    for k, extra in ((4, 2), (516, 3), (517, 1), (518, 3), (572, 3), (640, 2)):
        b[k]["clips"][0]["start"] -= extra * F
    return slots, a, b


def _inputs(lab):
    slots, a, b = lab
    af, ar = _streams(a)
    bf, br = _streams(b)
    return slots, [a.get(i) for i in range(len(slots))], af, bf, br, ar


def test_replicas_align_to_all_positions_and_first_clip_alone_counts(lab):
    slots, baseline, af, bf, br, ar = _inputs(lab)
    native, original = detection.validated(slots, af, ar)
    runs, report = prefix.validated(slots, native, af, bf, br, ar)
    assert list(runs) == ["af", "bf", "br", "ar"]
    assert baseline == native == runs["af"]
    assert report["repeats_match"] is report["baseline_match"] is True
    assert report["slots"] == 1536 and report["readable"] == 22
    assert report["changed_slots"] == [4, 516, 517, 518, 572, 640]
    assert not report["functional_success_measured"]
    assert not report["production_authorized_by_report"]
    for name, body in zip(runs, (af, bf, br, ar), strict=True):
        assert report["captures"][name]["sha256"] == sha(body)
        assert len(runs[name]) == 1536 and runs[name][6] is None
        assert runs[name][4]["clips"][0]["leading_speech_cut"]
        assert runs[name][4]["clips"][0]["start"] == (33 if name[0] == "a" else 31) * F
    assert runs["af"][4]["max_wake_ms"] != runs["ar"][4]["max_wake_ms"]
    assert (
        runs["bf"][4]["clips"][1]["shadow_ms"] != runs["br"][4]["clips"][1]["shadow_ms"]
    )
    assert report["baseline_keys"] == {
        k: v for k, v in original["captures"]["forward"].items() if k != "sha256"
    }
    groups = report["groups"]
    for key, expected in {
        "all": 1536,
        "requests": 768,
        "controls": 768,
        "evaluation/requests": 512,
        "evaluation/controls": 512,
        "evaluation/overlap/controls": 128,
        "evaluation/goal/f02": 80,
        "evaluation/off_literal": 16,
        "evaluation/off_local_variant": 64,
        "evaluation/goal/f04": 64,
        "off_literal": 24,
        "evaluation/cohort/reference": 192,
        "evaluation/family/other_name": 64,
    }.items():
        assert groups[key]["scheduled"] == expected
    all_rows = groups["all"]
    assert all_rows["published"] == 9 and all_rows["unpublished"] == 13
    assert all_rows["multiple"] == all_rows["first_multi_rate"] == 1
    assert all_rows["added_frames"] == {"1": 1, "2": 2, "3": 3}
    assert all_rows["changed_cut"] == all_rows["cut"] == 1
    assert all_rows["marked"]["restored_slots"] == 4
    assert all_rows["active"]["restored_slots"] == 3
    assert all_rows["marked"]["onset"] == dict(neither=3, gained=3, lost=0, both=3)
    assert all_rows["active"]["onset"] == dict(neither=2, gained=3, lost=0, both=4)
    assert all_rows["marked"]["complete"] == dict(neither=4, gained=3, lost=0, both=2)
    assert groups["evaluation/family/other_name"]["marked"]["complete"]["gained"] == 1
    for name, g in groups.items():
        assert g["scheduled"] == g["readable"] + g["unavailable"]
        assert g["published"] + g["unpublished"] == g["readable"]
        for kind, signal in (("marked", ""), ("active", "active_")):
            span = g[kind]
            assert (
                span["restored_samples"] + span["outside_marks_samples"]
                == g["added_samples"]
            )
            for change in ("onset", "complete"):
                assert sum(span[change].values()) == g["published"]
                assert span[change]["lost"] == 0
            for arm in ("a", "b"):
                z = span[arm]
                assert z["marked_samples"] == (
                    z["covered_samples"]
                    + z["lost_start_samples"]
                    + z["lost_end_samples"]
                )
            if name in original["groups"]:
                previous = original["groups"][name]["counts"]
                for metric in (
                    "lost_start_samples",
                    "lost_end_samples",
                    "covered_samples",
                ):
                    assert span["a"][metric] == previous["first_" + signal + metric]
    assert b"synthetic-sentinel" in af and b"blind-vd86" in br
    raw = encode(report)
    assert all(
        s not in raw
        for s in (b"sentinel", b"blind-vd86", b"Nexa", b'shadow":', b"instruction")
    )
    assert len(raw) < 1024 * 1024


def test_half_open_marks_active_edges_disjoint_context_and_veto(lab):
    groups = prefix.validated(*_inputs(lab))[1]["groups"]
    # At 30.25..42.25 frames, activity begins at 31.25. Moving 33 -> 31
    # repairs activity alone. The veto and the second publication remain.
    near = groups["design/near/off_literal"]
    assert near["marked"]["a"]["lost_start_samples"] == 3520
    assert near["marked"]["b"]["lost_start_samples"] == 960
    assert near["marked"]["restored_samples"] == 2 * F
    assert near["active"]["restored_samples"] == 2240
    assert near["changed_cut"] == near["active"]["complete"]["gained"] == 1
    assert near["marked"]["complete"]["gained"] == 0
    for profile, marked, active in (
        ("near", 3520, 2240),
        ("far", 960, 0),
        ("overlap", 0, 0),
    ):
        g = groups[f"evaluation/{profile}/off_literal"]
        assert g["marked"]["restored_samples"] == marked
        assert g["active"]["restored_samples"] == active
    room = groups["evaluation/near/off_room"]
    assert (
        room["marked"]["a"]["lost_end_samples"]
        == room["marked"]["b"]["lost_end_samples"]
        == 2240
    )
    assert room["active"]["b"]["lost_end_samples"] == 960
    disjoint = groups["evaluation/near/off_local_variant"]
    assert disjoint["active"]["b"]["disjoint"] == 1
    assert disjoint["marked"]["outside_marks_samples"] == 3 * F


def test_unchanged_clips_need_no_extension_to_count(lab):
    slots, baseline, af, _, _, ar = _inputs(lab)
    _, report = prefix.validated(slots, baseline, af, af, ar, ar)
    assert report["changed_slots"] == []
    g = report["groups"]["all"]
    assert g["published"] == 9 and g["changed"] == g["added_samples"] == 0
    assert g["cut"] == 1 and g["changed_cut"] == 0
    for name in ("marked", "active"):
        assert g[name]["restored_slots"] == 0
        assert g[name]["a"] == g[name]["b"]
        assert g[name]["complete"]["gained"] == g[name]["complete"]["lost"] == 0


def test_empty_population_cannot_claim_a_repeat():
    slots = list(_slots({}))
    runs, report = prefix.validated(slots, [None] * 1536, b"", b"", b"", b"")
    assert all(events == [None] * 1536 for events in runs.values())
    assert report["baseline_match"] is report["repeats_match"] is None
    assert report["groups"]["all"]["unavailable"] == 1536
    assert report["changed_slots"] == []


@pytest.mark.parametrize(
    "edit,code",
    (
        (lambda x: x.pop(), "ft116g_baseline_grid"),
        (lambda x: x.append(None), "ft116g_baseline_grid"),
        (lambda x: x[4].pop("id"), "ft116g_input"),
        (lambda x: x[4]["clips"][1].update(shadow_ms=True), "bad_clip"),
        (lambda x: x.__setitem__(4, None), "ft116g_baseline_grid"),
        (lambda x: x.__setitem__(6, x[4]), "ft116g_baseline_grid"),
        (lambda x: x.__setitem__(4, x[7]), "ea1_order"),
        (lambda x: x[4].update(max_wake_ms=0), "invalid_trace"),
        (lambda x: x[4]["clips"][0].update(start=32 * F), "ft116g_baseline_clips"),
        (
            lambda x: x[4]["clips"][1].update(shadow="changed"),
            "ft116g_baseline_content",
        ),
        (lambda x: x[5].update(guard=1), "ft116g_baseline_content"),
    ),
)
def test_baseline_is_mandatory_and_indexed_even_for_idle(lab, edit, code):
    slots, baseline, *streams = _inputs(lab)
    altered = deepcopy(baseline)
    edit(altered)
    with pytest.raises(Invalid, match=f"^{code}$"):
        prefix.validated(slots, altered, *streams)


def test_baseline_can_differ_only_in_validated_timing(lab):
    slots, baseline, *streams = _inputs(lab)
    timed = deepcopy(baseline)
    timed[4]["clips"][1]["shadow_ms"] += 1
    timed[4]["trace"][0][2] = timed[4]["max_wake_ms"] = 4.0
    assert prefix.validated(slots, timed, *streams)[1]["baseline_match"]


@pytest.mark.parametrize(
    "passes,edit,code",
    (
        ("ar", lambda r: r[4]["clips"][0].update(start=31 * F), "ft85m_aa_start"),
        ("br", lambda r: r[516]["clips"][0].update(start=29 * F), "ft85m_bb_start"),
        ("br", lambda r: r[5].update(guard=1), "ft85m_bb_counters"),
        ("bf", lambda r: r[5].update(guard=1), "ft85m_bb_counters"),
        ("both", lambda r: r[4]["clips"][0].update(start=31 * F - 1), "bad_clip"),
        ("both", lambda r: r[4]["clips"][0].update(start=-F), "bad_clip"),
        ("both", lambda r: r[4]["clips"][1].update(shadow="hidden"), "ft85m_ab_shadow"),
        (
            "both",
            lambda r: r[4]["clips"][0].update(leading_speech_cut=False),
            "ft85m_ab_leading_speech_cut",
        ),
        ("both", lambda r: r[4]["clips"][0].update(solo=False), "ft85m_ab_solo"),
        (
            "both",
            lambda r: r[4].update(clips=r[4]["clips"][:1], dropped=1),
            "ft85m_ab_publications",
        ),
        (
            "both",
            lambda r: r[4]["clips"][1].update(command_tail="unknown"),
            "ft85m_ab_command_tail",
        ),
        ("both", lambda r: r[4]["clips"][1].update(start=69 * F), "ft85m_ab_start"),
        ("both", lambda r: r[519]["clips"][0].update(start=32 * F), "ft85m_ineligible"),
        ("both", lambda r: r[7]["clips"][0].update(start=29 * F), "ft85m_ineligible"),
        ("both", lambda r: r[516]["clips"][0].update(start=29 * F), "ft85m_prefix"),
        ("both", lambda r: r[5]["trace"][0].__setitem__(0, -0.0), "ft85m_ab_trace"),
        ("both", lambda r: r[516]["clips"][0].update(rms=0.98), "vd54f_rms"),
        ("both", lambda r: r[4].update(extra="hidden"), "bad_capture"),
    ),
)
def test_drift_is_never_offset_by_the_opposite_pass(lab, passes, edit, code):
    slots, a, b = lab
    changed = deepcopy(a if passes == "ar" else b)
    edit(changed)
    af, ar = _streams(a)
    bf, br = _streams(b)
    if passes == "ar":
        ar = _dump(changed, reverse=True)
    if passes in ("br", "both"):
        br = _dump(changed, reverse=True)
    if passes in ("bf", "both"):
        bf = _dump(changed)
    with pytest.raises(Invalid, match=f"^{code}$"):
        prefix.validated(slots, [a.get(i) for i in range(len(slots))], af, bf, br, ar)


def test_both_reverse_passes_are_validated_before_slot_restoration(lab):
    slots, baseline, af, bf, br, ar = _inputs(lab)
    for reversed_b, reversed_a in ((bf, ar), (br, af)):
        with pytest.raises(Invalid, match="^ea1_order$"):
            prefix.validated(slots, baseline, af, bf, reversed_b, reversed_a)
    with pytest.raises(Invalid, match="^vd86m_lines$"):
        prefix.validated(slots, baseline, af, bf, br, ar + ar)
    with pytest.raises(Invalid, match="^vd86m_position$"):
        prefix.validated(slots[::-1], baseline, af, bf, br, ar)


@pytest.mark.parametrize(
    "start, end, reason",
    [(34, 64, "ft85m_prefix"), (30, 65, "ft85m_ab_end"), (30, 64, "ft85m_ab_rms")],
)
def test_even_valid_rms_cannot_mask_shortening_endpoint_or_score_drift(
    lab, start, end, reason
):
    slots, baseline, af, _, _, ar = _inputs(lab)
    altered = deepcopy(lab[2])
    samples = slots[516][2][start * F : end * F]
    rms = float(np.float32(np.sqrt(np.square(samples, dtype=np.float64).mean())))
    altered[516]["clips"][0].update(start=start * F, end=end * F, rms=rms)
    bf, br = _streams(altered)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        prefix.validated(slots, baseline, af, bf, br, ar)


def test_f32_clock_bound_and_baseline_shape(lab):
    slots, baseline, *streams = _inputs(lab)
    with pytest.raises(Invalid, match="^ft116g_baseline_grid$"):
        prefix.validated(slots, tuple(baseline), *streams)
    bad = deepcopy(baseline)
    bad[4]["trace"][0][2] = bad[4]["max_wake_ms"] = 1.0e39
    with pytest.raises(Invalid, match="^vd86m_clock$"):
        prefix.validated(slots, bad, *streams)


def test_new_publication_on_idle_cannot_be_an_extension(lab):
    slots, baseline, af, _, _, ar = _inputs(lab)
    altered = deepcopy(lab[2])
    clip = publish(altered[5], 1)
    x = slots[5][2][clip["start"] : clip["end"]]
    clip["rms"] = float(np.float32(np.sqrt(np.square(x, dtype=np.float64).mean())))
    bf, br = _streams(altered)
    with pytest.raises(Invalid, match="^ft85m_ab_publications$"):
        prefix.validated(slots, baseline, af, bf, br, ar)


@pytest.mark.parametrize(
    "field, gain",
    [("onset_covered", "recovered_onset"), ("complete", "gained_complete")],
)
@pytest.mark.parametrize("delta", [-1, 0])
def test_impossible_transfers_cannot_be_reported(lab, monkeypatch, field, gain, delta):
    group = prefix.geometry._group

    def corrupt(*args):
        g = group(*args)
        if g["published"] == 9:
            g["b"][field] = g["a"][field] - 1
            g[gain] = delta
        return g

    monkeypatch.setattr(prefix.geometry, "_group", corrupt)
    with pytest.raises(Invalid, match="^ft116g_transfer$"):
        prefix.validated(*_inputs(lab))


def test_end_drift_or_inconsistent_nested_coverage_is_invalid(lab, monkeypatch):
    with pytest.raises(Invalid, match="^ft116g_span$"):
        prefix._bounds(
            [dict(start=3, end=8), dict(start=2, end=9)], dict(onset=1, end=10)
        )

    bounds = prefix._bounds

    def wrong(first, marks):
        pair, recovered = bounds(first, marks)
        return pair, recovered if "slot" in marks else recovered + 4 * F

    monkeypatch.setattr(prefix, "_bounds", wrong)
    with pytest.raises(Invalid, match="^ft116g_accounting$"):
        prefix.validated(*_inputs(lab))


def test_repeated_hashes_must_agree_even_if_rows_are_equal(lab, monkeypatch):
    stream = detection._stream

    def wrong(slots, indices, data):
        rows, keys = stream(slots, indices, data)
        if indices[0] > indices[-1]:
            keys["asr_input_sha256"] = "0" * 64
        return rows, keys

    monkeypatch.setattr(detection, "_stream", wrong)
    with pytest.raises(Invalid, match="^ft116g_repeats$"):
        prefix.validated(*_inputs(lab))


@pytest.mark.parametrize("updates", [dict(goal="f02"), dict(cohort="unrecognized")])
def test_grid_rejects_reassigned_controls_before_grouping(lab, updates):
    slots, *args = _inputs(lab)
    slots = slots.copy()
    i = next(i for i, (case, _, _) in enumerate(slots) if not case["request"])
    case, marks, pcm = slots[i]
    slots[i] = (dict(case, **updates), marks, pcm)
    with pytest.raises(Invalid, match="^vd86m_position$"):
        prefix.validated(slots, *args)


def test_overlapping_groups_cannot_duplicate_a_slot_within_one_group(lab, monkeypatch):
    groups = prefix._groups

    def repeated(*args):
        yield from groups(*args)
        yield "all"

    monkeypatch.setattr(prefix, "_groups", repeated)
    with pytest.raises(Invalid, match="^ft116g_group$"):
        prefix.validated(*_inputs(lab))
