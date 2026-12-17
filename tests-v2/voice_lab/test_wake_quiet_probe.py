"""WE4-W. Synthetic integer energies and VAD only."""

from dataclasses import replace

import pytest

from experiment import Invalid
from test_wake_onset_gate import below, event, f32, tick
from wake_onset_gate import describe
from wake_quiet_probe import evaluate


def signal(first=31, last=43, *, n=70, background=32):
    ticks = [tick(background)] * n
    ticks[first : last + 1] = [tick(800, 0.8)] * (last - first + 1)
    ticks[44] = tick(background, bank=0.55)
    return ticks


def run(ticks):
    return evaluate(ticks, event(ticks))


def rejected(ticks, *reasons):
    assert run(ticks) == dict(
        qualified=False, reasons=list(reasons), start=None, fire=None, end=None
    )


@pytest.mark.parametrize("first,last,fire", [(31, 43, 49), (30, 42, 48), (29, 41, 47)])
def test_exactly_six_frames_old_at_the_original_deadline(first, last, fire):
    ticks = signal(first, last, n=fire + 16)
    snapshot = ticks.copy()
    result = run(ticks)
    assert result == dict(
        qualified=True, reasons=[], start=fire - 24, fire=fire, end=len(ticks)
    )
    assert ticks == snapshot
    assert (result["end"] - result["start"]) * 1280 == 51_200
    # Neither an extra quiet frame nor P12 can be needed for this interval.
    assert run([replace(t, probe=0.0) for t in ticks] + [tick()]) == result


def test_ages_five_and_seven_cannot_substitute_for_six():
    rejected(signal(first=30), "fire_not_recency_only", "vad_age")
    rejected(signal(first=32), "vad_age")


def test_a_unique_crossing_must_actually_reach_fire_and_complete_the_tail():
    ticks = signal()
    rejected(ticks[:49], "no_fire")
    rejected(ticks[:50], "short_tail")
    rejected(ticks[:64], "short_tail")
    assert run(ticks[:65])["qualified"]
    rejected([tick()] * 44 + [tick(bank=0.6)], "no_fire")


def test_one_plateau_is_not_a_new_burst_but_a_second_rise_is():
    ticks = signal()
    ticks[45:50] = [tick(bank=0.93)] * 5
    assert run(ticks)["qualified"]
    ticks[48] = tick(bank=below(0.55))
    rejected(ticks, "bank_return")
    ticks[50] = tick(bank=0.55)
    rejected(ticks, "multiple_candidates")
    ticks = signal()
    ticks[2] = tick(bank=0.55)  # First high without a voice.
    rejected(ticks, "multiple_candidates")


def test_both_opening_checks_matter_even_if_either_head_leaves_the_other():
    ticks = signal()
    ticks[20] = tick(100)
    rejected(ticks, "cross_rejected")
    ticks[20] = tick()
    ticks[25] = tick(100)
    rejected(ticks, "fire_not_recency_only")


def test_no_trimming_an_earlier_part_of_the_same_utterance():
    ticks = signal()
    ticks[20] = tick(800, 0.9)
    # The first voice moves as the old frame falls out of history.
    assert "onset_moved" in run(ticks)["reasons"]
    ticks = signal()
    ticks[19] = tick(800, 0.35)
    rejected(ticks, "earlier_voice")


def test_voice_in_omitted_context_with_exact_lookbehind():
    ticks = [tick()] * 36 + signal()
    ticks[19] = tick(800, 0.35)  # 37 frames before the crossing window.
    assert run(ticks)["qualified"]
    ticks[20] = tick(800, 0.35)
    rejected(ticks, "earlier_voice")


def test_gap_inside_the_original_prefix_even_when_both_we3_windows_fit():
    ticks = signal()
    ticks[35:41] = [tick()] * 6
    rejected(ticks, "split_voice")
    ticks[35:41] = [tick(800, 0.35)] * 6
    assert run(ticks)["qualified"]
    ticks[35] = tick(800, below(0.35))
    rejected(ticks, "split_voice")


def test_three_voice_frames_in_the_last_fifteen_are_needed_independently():
    # First = 27, fire = 47. Four-plus voiced over 24 in either version,
    # split in both. Frame 32 counts toward the last fifteen, 31 does not.
    ticks = signal(first=27, last=41)
    ticks[33:41] = [tick()] * 8
    ticks[40] = tick(800, 0.8)
    rejected(ticks, "split_voice")
    ticks[32] = tick()
    rejected(ticks, "preroll_vad", "split_voice")


def test_second_phrase_during_wait_can_also_look_exactly_six_frames_old():
    ticks = signal(first=36)
    ticks[46:49] = [tick(800, 0.85)] * 3
    (c,) = describe(ticks, event(ticks))["candidates"]
    assert c["at_cross"]["ok"] and c["fire"] == 54
    assert c["at_fire"]["reject"] == ["no_recent_vad"]
    assert c["at_fire"]["age"] == 6
    rejected(ticks, "vad_return", "level_return")


@pytest.mark.parametrize("index", [44, 48, 49, 50, 64])
def test_strict_background_vad_including_fire_and_closing_frame(index):
    ticks = signal()
    ticks[index] = replace(ticks[index], vad=below(0.20))
    assert run(ticks)["qualified"]
    ticks[index] = replace(ticks[index], vad=f32(0.20))
    rejected(ticks, "vad_return")


@pytest.mark.parametrize("index", [49, 50, 64])
def test_voice_at_fire_or_after_it_cannot_merge_a_new_utterance(index):
    ticks = signal()
    ticks[index] = tick(800, 0.7)
    rejected(ticks, "vad_return", "level_return")
    ticks = signal()
    ticks[65] = tick(800, 0.7)
    assert run(ticks)["qualified"]  # End is exclusive, not a tail verdict.


@pytest.mark.parametrize("index", [20, 25, 40, 44, 48, 49, 50, 64])
def test_digital_blank_even_with_a_preserved_vad_bit(index):
    ticks = signal()
    ticks[index] = replace(ticks[index], energy=0, rms=0.0)
    rejected(ticks, "digital_blank")


@pytest.mark.parametrize("index", [44, 48, 49, 50, 64])
def test_level_only_at_the_exact_f32_threshold_is_not_quiet(index):
    ticks = signal(background=40)
    assert f32(f32(1.8) * 40 / 32768) == 72 / 32768
    ticks[index] = replace(tick(71), bank=ticks[index].bank)
    assert run(ticks)["qualified"]
    ticks[index] = replace(tick(72), bank=ticks[index].bank)
    rejected(ticks, "level_return")


def test_fire_update_changes_only_the_initial_endpoint_floor():
    ticks = signal(background=100)
    ticks[:7] = [tick(70)] * 7
    ticks[50:65] = [tick(150)] * 15
    assert run(ticks)["qualified"]
    # At fire rank=7, with seven low ambient frames. After adding an
    # eighth low frame, rank=7.2 and the interpolated floor drops to 76.
    ticks[49] = tick(70)
    rejected(ticks, "level_return")


def test_third_quiet_frame_at_close_can_reclassify_the_first_post_frame():
    ticks = signal(background=100)
    ticks[50] = tick(165)
    ticks[62:65] = [tick(84), tick(84), tick(85)]
    assert run(ticks)["qualified"]  # Exactly 85% does not trigger a replay.
    ticks[64] = tick(84)
    rejected(ticks, "level_return")
    ticks[50] = tick(151)
    assert run(ticks)["qualified"]


def test_early_end_of_voice_does_not_hide_activity_just_before_crossing():
    ticks = signal(first=29, last=41)
    ticks[42] = tick(90, 0.30)
    rejected(ticks, "vad_return", "level_return")


def test_late_floor_decrease_cannot_fall_below_the_native_minimum():
    ticks = signal(background=100)
    ticks[50:65] = [tick(1)] * 15
    ticks[50] = tick(35)
    # 0.0006 * 1.8 is between 35 and 36 S16 units.
    assert run(ticks)["qualified"]
    ticks[50] = tick(36)
    rejected(ticks, "level_return")


def test_full_prefix_is_needed_before_crossing_even_when_it_exists_at_fire():
    ticks = signal()[21:]
    # Cross = 23 with a short history. By 28 both the onset and a quiet
    # lead fit, but the missing frame at the earlier check cannot be inferred.
    rejected(ticks, "cross_rejected")
    shifted = signal()[20:]
    assert run(shifted) == dict(qualified=True, reasons=[], start=5, fire=29, end=45)


def test_primary_or_absent_bank_is_outside_the_we3_universe():
    ticks = signal()
    ticks[65] = tick(primary=0.4)
    with pytest.raises(Invalid, match="we3_primary"):
        run(ticks)
    ticks = signal()
    ticks[44] = tick(bank=below(0.55))
    with pytest.raises(Invalid, match="we3_no_bank"):
        run(ticks)


def test_event_mismatch_missing_ticks_or_bad_energy_abort_instead_of_a_veto():
    ticks = signal()
    e = event(ticks)
    with pytest.raises(Invalid, match="we3_idle"):
        evaluate(ticks[:49] + ticks[50:], e)
    with pytest.raises(Invalid, match="we3_idle"):
        evaluate(ticks, dict(e, detected=1))
    with pytest.raises(Invalid, match="we3_trace"):
        evaluate(ticks, event([tick()] * len(ticks)))
    ticks[64] = replace(ticks[64], energy=0)
    with pytest.raises(Invalid, match="we3_signal"):
        evaluate(ticks, e)
