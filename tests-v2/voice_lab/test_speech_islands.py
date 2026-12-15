"""Known frame markers only. No model calls or access to paired run outputs."""

from dataclasses import replace

import experiment as exp
import pytest
import speech_islands as lab
import speech_islands_report as report
import speech_islands_stream as stream
from test_flow_pairs_analysis import bits

F = report.FRAME
Q = stream.Acoustic(0.01, 0.001)
V = stream.Acoustic(0.8, 0.04)
B = stream.Acoustic(0.8, 0)
NONE = (0, 0, 0)
WAKE = (0.7, 0, 0)
PROBE = (0, 0, 0.93)


def simulate(sounds, hits=None):
    crossings = hits or {}
    state = stream.Stream()
    decisions = []
    for n, f in enumerate(sounds):
        d = state.step(f, *crossings.get(n, NONE))
        if d is not None:
            assert d.cut.decided == n + 1
            decisions.append(d)
    return decisions, state.acoustic.diagnostics()


def test_prefix_causal_exact_closure_without_source_end_flush_or_future_name():
    prefix = [Q] * 12 + [V] * 5 + [Q] * 12
    (first,), flags = simulate(prefix, {14: WAKE})
    assert first.cut == stream.Cut(
        start=6, end=21, onset=12, decided=29, quiet_before=12
    )
    assert first.evidence == stream.Crossing(14, "primary", stream.native_score(0.7))
    assert not any(flags.values())
    none, flags = simulate(prefix[:-1], {14: WAKE})
    assert not none and flags["pending"] == 1
    for suffix in ([V] * 55, [B] * 24, [Q] * 150):
        ds, _ = simulate(prefix + suffix, {14: WAKE, 29: PROBE})
        assert ds[0] == first
        assert simulate(prefix + suffix, {29: PROBE})[0][0].evidence is None
    assert report.after(prefix, 21) == "insufficient"
    assert report.after(prefix + [Q] * 16, 21) == "quiet"
    assert report.after(prefix + [Q] * 15 + [B], 21) == "blank"
    assert report.after(prefix + [B] + [Q] * 14 + [V], 21) == "activity"


@pytest.mark.parametrize("pause", [1, 4, 8, 9, 11])
def test_short_pauses_keep_the_entire_correction_in_one_clip(pause):
    signal = [Q] * 12 + [V] * 4 + [Q] * pause + [V] * 7 + [Q] * 12
    (d,), _ = simulate(signal, {13: PROBE, 17 + pause: WAKE})
    assert d.cut.start == 6 and d.cut.end == 27 + pause
    assert d.evidence.detector == "probe"
    (without,), _ = simulate(signal)
    assert without.cut == d.cut and without.reason == "absent"


def test_settle_permits_two_names_without_overlapping_or_duplicate_audio():
    signal = [Q] * 12 + [V] * 3 + [Q] * 12 + [V] * 4 + [Q] * 12
    (a, b), _ = simulate(signal, {12: WAKE, 13: PROBE, 14: PROBE, 27: PROBE, 28: WAKE})
    assert (a.cut.start, a.cut.end) == (6, 19)
    assert (b.cut.start, b.cut.end) == (21, 35)
    assert a.evidence.detector == "primary" and b.evidence.detector == "probe"


def test_first_window_edges_prior_collision_and_no_new_name_during_continuous_talk():
    signal = [Q] * 12 + [V] * 40 + [Q] * 12
    (on_time,), _ = simulate(signal, {26: (0, 0.55, 1)})
    assert on_time.evidence.detector == "bank"
    (late,), _ = simulate(signal, {27: PROBE, 30: WAKE})
    assert late.cut == on_time.cut and late.reason == "late" and late.evidence is None
    (stale,), _ = simulate(signal, {0: WAKE, 12: PROBE})
    assert stale.reason == "prefix_collision" and stale.evidence is None
    (uncertain,), _ = simulate([Q] * 11 + [V] * 5 + [Q] * 12, {12: WAKE})
    assert uncertain.cut.start == 5 and uncertain.reason == "prefix_short"
    (late_silence,), _ = simulate([Q] * 12 + [V] * 3 + [Q] * 12, {19: WAKE})
    assert late_silence.reason == "absent"


def test_digital_zeros_cannot_close_or_rearm_even_if_silero_is_high():
    sound = [Q] * 12 + [V] * 4 + [Q] * 11 + [B] + [Q] * 11 + [V] * 12 + [Q] * 12
    ds, flags = simulate(sound, {12: WAKE, 40: PROBE})
    assert not ds and flags["blank_abort"] == flags["blank_frames"] == 1
    (d,), _ = simulate(sound + [V] * 3 + [Q] * 12, {len(sound): WAKE})
    assert d.cut.onset == len(sound) and d.evidence.detector == "primary"
    ds, flags = simulate([B] + [V] * 4 + [Q] * 11)
    assert not ds and flags["blocked"] == 1


def test_hard_limit_rejects_the_entire_episode_and_never_splits_a_conversation():
    (longest,), _ = simulate([Q] * 12 + [V] * 77 + [Q] * 12)
    assert longest.cut.end - longest.cut.start == 87
    signal = [Q] * 12 + [V] * 200 + [Q] * 11 + [V] * 22 + [Q] * 12
    ds, flags = simulate(signal, {12: WAKE, 122: WAKE, 225: PROBE})
    assert not ds and flags["over_limit"] == 1 and not flags["blocked"]
    (d,), _ = simulate(signal + [V] * 3 + [Q] * 12, {len(signal): PROBE})
    assert d.cut.start == len(signal) - 6 and d.evidence.frame == len(signal)


def test_voice_evidence_and_rms_gates_are_independent_of_detectors_and_labels():
    threshold = stream.Acoustic(0.35, 0.002)
    assert threshold.voiced and not threshold.quiet
    assert (
        not stream.Acoustic(0, 0.0036).quiet and not stream.Acoustic(0.2, 0.001).quiet
    )
    for sounds in (
        [V, V],
        [stream.Acoustic(0, 0.2)] * 10,
        [stream.Acoustic(0.9, 0.001)] * 10,
    ):
        ds, flags = simulate([Q] * 12 + sounds + [Q] * 12, {12: PROBE})
        assert not ds and flags["short"] == 1
    signal = [Q] * 12 + [threshold, Q, V, Q, V] + [Q] * 12
    untouched = dict(primary=bits(0), bank=bits(0), probe=bits(0))
    raw = [untouched] * len(signal)
    raw[12] = untouched | dict(probe=bits(0.9))
    decisions, _ = lab.segment(iter(signal), iter(raw))
    assert decisions[0].evidence.detector == "probe"
    assert (
        decisions
        == lab.segment(
            iter(signal),
            (
                dict(s, id="unused", request=False, text="unrelated", position=2)
                for s in raw
            ),
        )[0]
    )
    assert (
        replace(decisions[0], reason="absent", evidence=None) == simulate(signal)[0][0]
    )


@pytest.mark.parametrize("bad", [None, True, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_input_does_not_masquerade_as_quiet(bad):
    with pytest.raises(exp.Invalid, match="invalid_frame"):
        stream.Acoustic(bad, 0.001)
    with pytest.raises(exp.Invalid, match="invalid_frame"):
        stream.Stream().step(Q, 1, 1, bad)


def test_geometry_counts_head_cut_duplicate_partial_quiet_and_mix_per_position():
    zones = [
        dict(request=True, onset=F + 5, end=3 * F),
        dict(request=True, onset=4 * F, end=5 * F),
    ]
    signal = [Q, V, V, Q, V, B]

    def score(*crops):
        return report.coverage([dict(start=a, end=b) for a, b in crops], zones, signal)

    rr = score((F, 3 * F + 7), (4 * F, 5 * F + 8))
    assert rr["both_whole"] and rr["clips"][0]["quiet_samples"] == 7
    assert rr["clips"][1]["blank_samples"] == 8
    mixed = score((F + 7, 4 * F + 1))
    assert mixed["positions"]["first"]["head_missing_samples"] == 2
    assert mixed["positions"]["second"]["status"] == "mixed"
    missing = score((F, 3 * F), (2 * F, 3 * F))
    assert missing["positions"]["first"]["status"] == "duplicate"
    assert missing["positions"]["second"]["head_missing_samples"] is None
    changes = report.changes(
        [dict(methods=dict(current=rr, named=mixed))], "named", "current"
    )
    assert changes["lost_both"] == 1 and changes["new_mixed"] == 1
    assert (
        changes["counterexample"]
        and changes["first"]["lost"] == 1
        and changes["second"]["lost"] == 1
    )
