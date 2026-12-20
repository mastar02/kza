"""VD86-M. Fixed matrix, artificial arrays and synthetic native events only."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
import fresh_detection as metric
import fresh_matrix
import fresh_waves
from hybrid_run import encode, sha
from test_dual_phase_events import F, cross, idle, publish


def _slots(sources):
    rows = [(c, sources.get(i)) for i, c in enumerate(fresh_matrix.cases())]
    for case, m, wav in fresh_waves.waves(rows):
        x = None
        if wav is not None:
            x = np.frombuffer(wav, dtype="<i2", offset=44).astype("<f4") / np.float32(
                32768
            )
            x.setflags(write=False)
        yield case, m, x


def _streams(events):
    reverse = deepcopy(events)
    for e in reverse.values():
        e["trace"][0] = [*e["trace"][0][:2], 2.0]
        e["max_wake_ms"] = 2.0
        for c in e["clips"]:
            if c["kind"] == 5:
                c["shadow_ms"] += 2
    return _dump(events), _dump(reverse, reverse=True)


def _dump(events, *, reverse=False):
    return b"".join(encode(events[k]) for k in sorted(events, reverse=reverse))


@pytest.fixture(scope="module")
def lab():
    # Two literal local offs, one variant, one room off, three controls. A
    # fourth script is present but has no active audio. Only evaluation has
    # the other voice's background, so design overlaps are genuine holes.
    raw = {4: np.zeros(1920, dtype="<f4")}
    for i in (1, 3, 15, 129, 160, 191, 255):
        x = np.zeros(1920 * 12, dtype="<f4")
        x[1920:-1920] = (i + 8) / 1024
        raw[i] = x
    slots = list(_slots(raw))
    events = {
        k: idle(dict(m, id=f"blind-vd86-{k:04d}"))
        for k, (_, m, x) in enumerate(slots)
        if x is not None
    }

    def clip(k, kind, first=16, last=64, tick=36, prefix=0):
        row = publish(events[k], kind, first=first, last=last, tick=tick)
        x = slots[k][2][(first + prefix) * F : last * F].astype("<f8")
        row["rms"] = float(np.float32(np.sqrt((x @ x) / x.size)))
        return row

    clip(4, 1, prefix=9)
    clip(4, 5, first=70, last=94, tick=88)["leading_speech_cut"] = True
    clip(5, 5, first=31)["leading_speech_cut"] = True
    cross(events[7], 5)
    clip(4 * 15, 1)
    cross(events[4 * 129], 1)
    events[4 * 129].update(detected=1, no_speech=1)
    clip(4 * 129 + 1, 1)
    clip(4 * 129 + 2, 1, last=41)["command_tail"] = "continued"
    clip(4 * 160 + 3, 5)["command_tail"] = "unknown"
    return slots, events


def test_order_bindings_coverage_and_closed_output(lab):
    slots, events = lab
    f, r = _streams(events)
    rows, result = metric.validated(slots, f, r)
    assert result == metric.report(slots, f, r)
    assert len(rows) == result["slots"] == 1536
    assert rows == [events.get(i) for i in range(1536)]
    assert result["repeats_match"] and not result["production_authorized_by_report"]
    assert result["captures"]["forward"]["sha256"] == sha(f) != sha(r)
    assert result["captures"]["reverse"]["sha256"] == sha(r)
    for seal in ("capture_content_sha256", "asr_input_sha256"):
        assert (
            result["captures"]["forward"][seal] == result["captures"]["reverse"][seal]
        )
    assert result["readable"] == len(events) == 25
    assert result["unavailable"]["vd54_no_activity"] == [16, 17, 19]
    assert result["unavailable"]["background_unavailable"] == [6, 14, 18, 62]
    assert sum(map(len, result["unavailable"].values())) == 1536 - 25
    g = result["groups"]
    for key, count in {
        "all": 1536,
        "requests": 768,
        "controls": 768,
        "profile/overlap": 384,
        "voice/v2": 256,
        "split/design": 512,
        "split/evaluation": 1024,
        "cohort/reference": 288,
        "cohort/variant": 480,
        "family/echo": 96,
        "evaluation/music/controls": 128,
        "design/near/requests": 64,
        "goal/f02": 120,
        "goal/f04": 96,
        "off_literal": 24,
        "off_local_variant": 96,
        "evaluation/near/off_literal": 4,
        "off_room": 96,
    }.items():
        assert g[key]["slots"] == sum(g[key]["status"].values()) == count
    a = g["all"]["counts"]
    assert (a["crossing"], a["detected"], a["published"], a["multiple"]) == (8, 7, 6, 1)
    assert (a["command_clips"], a["multi_rate_clips"], a["no_speech"]) == (4, 3, 1)
    assert (a["cut"], a["first_cut"], a["continued"], a["tail_unknown"]) == (2, 1, 1, 1)
    assert a["publications"] == 7 and a["detections"] == 8
    assert g["off_literal/near"]["counts"]["first_full_quiet_uncut"] == 1
    assert g["controls"]["counts"]["published"] == 1
    assert g["design/far/off_literal"]["counts"]["first_lost_start_samples"] == 960
    assert g["design/far/off_literal"]["counts"]["first_active_lost_start_samples"] == 0
    assert (
        g["evaluation/overlap/off_literal"]["counts"]["first_lost_end_samples"]
        == F + 320
    )
    assert (
        g["evaluation/overlap/off_literal"]["counts"]["first_active_lost_end_samples"]
        == 320
    )
    for prefix in ("first_", "first_active_"):
        assert a[prefix + "marked_samples"] == sum(
            a[prefix + s + "_samples"] for s in ("covered", "lost_start", "lost_end")
        )
    raw = encode(result)
    assert all(
        s not in raw
        for s in (
            b"synthetic-sentinel",
            b"blind-vd86-",
            b"Nexa",
            b'trace":',
            b"instruction",
        )
    )


def test_paired_vs_near_uses_distinct_availability_and_publication_denominators(lab):
    slots, events = lab
    paired = metric.report(slots, *_streams(events))["paired"]
    for profile, groups in paired.items():
        for p in groups.values():
            assert (
                p["scheduled"]
                == p["n"] + p["near_only"] + p["profile_only"] + p["neither_available"]
            )
            assert all(sum(x.values()) == p["n"] for x in p["counts"].values())
            assert all(
                sum(x.values()) == p["both_published"] for x in p["crops"].values()
            )
        assert groups["all"]["scheduled"] == 384
        assert groups["all"]["n"] == (4 if profile == "overlap" else 7)
    assert paired["overlap"]["all"]["near_only"] == 3
    far = paired["far"]["requests"]
    assert far["counts"]["published"] == dict(neither=1, gained=1, lost=1, both=1)
    assert far["counts"]["first_full"]["gained"] == 1
    assert far["counts"]["first_full"]["lost"] == 2
    assert far["both_published"] == far["crops"]["first_cut"]["gained"] == 1
    assert paired["music"]["evaluation/controls"]["counts"]["published"]["gained"] == 1


def test_no_native_signals_retains_full_population_without_claiming_parity():
    slots = list(_slots({}))
    report = metric.report(slots, b"", b"")
    assert report["repeats_match"] is None and report["readable"] == 0
    assert report["unavailable"] == {"native_unavailable": list(range(1536))}
    assert report["paired"]["far"]["all"]["neither_available"] == 384
    with pytest.raises(Invalid):
        metric.report(slots, b"{}\n", b"")
    assert metric.label(0) == "blind-vd86-0000"
    assert metric.label(1535) == "blind-vd86-1535"
    for i in (True, -1, 1536):
        with pytest.raises(Invalid):
            metric.label(i)


@pytest.mark.parametrize(
    "edit",
    [
        lambda e: e[4]["clips"][1].update(shadow="different"),
        lambda e: e[4]["clips"][1].update(leading_speech_cut=False),
        lambda e: e[4]["clips"][0].update(command_tail="unknown"),
        lambda e: e[4]["clips"][0].update(solo=False),
        lambda e: e[7]["trace"][0].__setitem__(0, -0.0),
        lambda e: e[7].update(guard=1),
    ],
)
def test_valid_individual_passes_must_match_off_clock_including_idle_and_second_clips(
    lab, edit
):
    slots, events = lab
    altered = deepcopy(events)
    edit(altered)
    with pytest.raises(Invalid, match="^vd86m_drift$"):
        metric.report(slots, _dump(events), _dump(altered, reverse=True))


@pytest.mark.parametrize(
    "edit,reason",
    [
        (lambda e: e[4].update(id="blind-vd86-0000"), "ea1_order"),
        (lambda e: e[4].update(sha256="a" * 64), "bad_capture"),
        (lambda e: e[4].update(frames=0), "bad_capture"),
        (lambda e: e[4].update(threshold=0.4), "invalid_trace"),
        (lambda e: e[4].update(max_wake_ms=0), "invalid_trace"),
        (lambda e: e[4].update(detected=1), "bad_capture"),
        (lambda e: e[4].update(incomplete=1), "ea1_balance"),
        (lambda e: e[4]["clips"][0].update(shadow_ms=1), "sfw2_verifier"),
        (lambda e: e[4]["clips"][1].update(shadow_ms=-1), "bad_clip"),
        (lambda e: e[4]["clips"][1].update(end=71 * F), "ea1_duration"),
        (lambda e: e[4]["clips"][1].update(score=0.91), "ea1_score"),
        (lambda e: e[4]["clips"][1].update(rms=0.93), "vd54f_rms"),
        (lambda e: e[4]["trace"][0].__setitem__(2, -0.01), "invalid_trace"),
        (lambda e: e[4].update(extra=True), "bad_capture"),
    ],
)
def test_equal_but_invalid_is_not_confirmation(lab, edit, reason):
    slots, events = lab
    fake = deepcopy(events)
    edit(fake)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        metric.report(slots, _dump(fake), _dump(fake, reverse=True))


def test_order_lines_duplicates_and_numeric_validation(lab):
    slots, events = lab
    f, r = _streams(events)
    for bad in (
        f,
        r.rstrip(),
        r + r,
        r.replace(b"\n", b"\r\n"),
        r.split(b"\n", 1)[1],
        b"",
        None,
        r.replace(b'{"', b'{"guard":0,"', 1),
        r.replace(b"1.0", b"1e999", 1),
    ):
        with pytest.raises(Invalid):
            metric.report(slots, f, bad)


@pytest.mark.parametrize(
    "i,fields,reason",
    [
        (4, {"slot": True}, "vd86m_position"),
        (4, {"profile": "far"}, "vd86m_position"),
        (4, {"raw_sha256": "0" * 64}, "vd86m_pair"),
        (4, {"sha256": "a" * 64}, "vd86m_wav"),
        (4, {"pcm_sha256": "a" * 64}, "vd86w_pcm"),
        (4, {"onset": 30 * F}, "vd86m_bounds"),
        (4, {"active_onset": 30 * F + 320}, "vd86m_pair"),
        (4, {"active_end": True}, "vd86m_bounds"),
        (4, {"status": "native_unavailable"}, "vd86m_status"),
        (6, {"background_id": "v1"}, "vd86m_background"),
        (6, {"status": "custom"}, "vd86m_missing"),
        (16, {"status": "vd86_no_overlap"}, "vd86m_missing"),
        (6, {"onset": 0}, "vd86m_missing"),
    ],
)
def test_pairing_order_wave_marks_and_holes_are_bound_before_capture(
    lab, i, fields, reason
):
    slots, events = lab
    c, m, pcm = slots[i]
    altered = list(slots)
    altered[i] = (c, dict(m, **fields), pcm)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        metric.report(altered, *_streams(events))


def test_grid_substitution_or_noncanonical_pcm(lab):
    slots, events = lab
    f, r = _streams(events)
    with pytest.raises(Invalid, match="^vd86m_grid$"):
        metric.report(slots[:-1], f, r)
    c, m, pcm = slots[4]
    changed = list(slots)
    changed[4] = (dict(c, request=1), m, pcm)
    with pytest.raises(Invalid, match="^vd86m_position$"):
        metric.report(changed, f, r)
    bad = pcm.copy()
    bad[1] = 0.1
    changed[4] = (c, m, bad)
    with pytest.raises(Invalid, match="^vd86w_pcm$"):
        metric.report(changed, f, r)


def test_unreadable_near_cannot_count_as_a_profile_gain(lab):
    slots, events = lab
    # A rejected near mix with the other profiles still available.
    i = 4 * 129
    case, m, _ = slots[i]
    skipped = dict(
        m,
        status="vd54_saturation",
        samples=None,
        onset=None,
        end=None,
        active_onset=None,
        active_end=None,
        pcm_sha256=None,
        sha256=None,
    )
    rows = list(slots)
    rows[i] = (case, skipped, None)
    kept = {k: e for k, e in events.items() if k != i}
    summary = metric.report(rows, *_streams(kept))
    p = summary["paired"]["far"]["off_literal"]
    assert p["profile_only"] == 1 and p["n"] == 1
    assert p["counts"]["published"] == dict(neither=0, gained=0, lost=0, both=1)


def test_first_clip_wholly_after_reference_covers_neither_edge(lab):
    slots, events = lab
    events = deepcopy(events)
    row = events[4]
    row["clips"] = row["clips"][1:]
    row.update(detected=1, selected=1)
    g = metric.report(slots, *_streams(events))["groups"]["design/near/off_literal"][
        "counts"
    ]
    assert g["published"] == g["first_late"] == g["first_disjoint"] == 1
    for prefix in ("first_", "first_active_"):
        assert g[prefix + "onset_covered"] == g[prefix + "end_covered"] == 0
        assert g[prefix + "lost_start_samples"] == g[prefix + "marked_samples"]
