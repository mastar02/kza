//! LP138. Positions are relative to the primary trigger, not to the crop.
use super::*;

type Pulse = [(f32, f32); 24]; // VAD probability and RMS of W-24 through W-1.

fn rise() -> Pulse {
    let mut pulse = [(0.01, QUIET); 24];
    pulse[24 - 17] = (0.01, 0.005);
    pulse[24 - 16] = (0., 0.006);
    pulse[24 - 15] = (0.20, 0.006);
    pulse[24 - 14..].fill((0.50, 0.006));
    pulse
}

fn notch() -> Pulse {
    let mut pulse = rise();
    pulse[24 - 17..=24 - 16].fill((0.50, 0.006));
    pulse
}

fn observed(pulse: Pulse) -> Scene {
    let mut scene = Scene::new();
    let mut history = History::default();
    for ((pcm, voiced, origin), (vad, rms)) in scene.frames.iter_mut().zip(pulse) {
        *voiced = (PREROLL_VAD_THRESHOLD..=1.).contains(&vad);
        pcm.fill(rms);
        let stamp = origin.unwrap();
        assert!(history.observe(stamp.index, Some(stamp.bound.at), vad, frame_rms(pcm)));
    }
    let w0 = scene.trigger;
    assert!(history.observe(w0.index, Some(w0.bound.at), 0.50, SPEECH));
    scene.history = history;
    scene
}

#[test]
fn joined_rise_does_not_require_a_vad_crossing_at_minus_sixteen() {
    let mut accepted = 0;
    for bridge in [0.004_f32, 0.004_f32.next_up(), 0.006_f32.next_down()] {
        for vad in [0., 0.20, 0.35, 1.] {
            for next in [0.20, 0.35, 0.50] {
                let mut pulse = rise();
                pulse[24 - 17] = (0.20_f32.next_down(), bridge);
                pulse[24 - 16].0 = vad;
                pulse[24 - 15].0 = next;
                let scene = observed(pulse);
                assert_eq!(wake_preroll_start(&scene.frames, false, 0.002), START);
                accepted += usize::from(scene.lead().is_some());
            }
        }
    }
    assert_eq!(accepted, 36);
}

#[test]
fn a_missing_or_non_adjacent_observation_erases_the_entire_energy_history() {
    for skip in [false, true] {
        let mut scene = observed(rise());
        assert!(scene.lead().is_some());
        let next = scene.trigger;
        let index = next.index + if skip { 2 } else { 1 };
        assert!(
            !scene
                .history
                .observe(index, skip.then_some(next.bound.at), 0.9, SPEECH)
        );
        assert!(scene.history.rms.iter().all(|&r| r == 0.0));
        assert!(scene.history.levels.iter().all(|&l| l == Level::Unknown));
        assert!(scene.history.last.is_none());
        assert!(scene.lead().is_none());
        assert!(
            scene
                .history
                .observe(index + 1, Some(next.bound.at), 0.8, SPEECH)
        );
        assert!(!scene.history.joined_rise());
    }
}

#[test]
fn speech_before_the_rise_cannot_be_treated_as_a_weak_frame() {
    let mut pulse = rise();
    pulse[24 - 17] = (0.20, 0.005);
    assert!(observed(pulse).lead().is_none());
    let mut scene = observed(rise());
    scene.frames[24 - 17].1 = true;
    assert!(scene.history.joined_rise());
    assert!(scene.lead().is_none());
}

#[test]
fn a_long_rise_never_overrides_the_original_vetoes() {
    check_final_vetoes(&observed(rise()), 51);
    // LP147 must neither add a cut on a competing veto nor extend the PCM.
    for n in [50, 51] {
        check_final_vetoes(&observed(notch()), n);
    }
}

fn check_final_vetoes(scene: &Scene, n: usize) {
    for fault in 0..9 {
        let mut rec = scene.capture();
        rec.samples.resize(n * FRAME, SPEECH);
        match fault {
            0 => rec.follow_up_of = Some(uuid::Uuid::new_v4()),
            1 => rec.leading_speech_cut = true,
            2 => rec.disputed_tail_cut = true,
            3 => rec.cut_owned_by = Some(3),
            4 => rec.kind = UtteranceKind::RecoveredCommand,
            5 => rec.uncontested_wake = false,
            6 => rec.ambiguous_source = true,
            7 => rec.onset_samples = FRAME,
            _ => rec.kind = UtteranceKind::MultiRateWake,
        }
        let leading = rec.leading_speech_cut;
        let before = (
            rec.id,
            rec.samples.clone(),
            rec.onset_samples,
            rec.clipped_prefix(),
        );
        finish(&mut rec);
        assert_eq!(rec.leading_speech_cut, leading);
        let cut = rec.clipped_prefix();
        assert_eq!(before, (rec.id, rec.samples, rec.onset_samples, cut));
    }
}

#[test]
fn the_loudest_of_all_seven_quiet_frames_sets_the_inclusive_rise_floor() {
    let mut accepted = 0;
    for i in 0..7 {
        let mut pulse = rise();
        pulse[i] = (0.20_f32.next_down(), 0.004);
        for frame in &mut pulse[24 - 16..=24 - 14] {
            frame.1 = 3. * 0.004;
        }
        // W-13 only needs 0.006. W-17 may be weak without raising the floor.
        accepted += usize::from(observed(pulse).lead().is_some());
    }
    assert_eq!(accepted, 7);
}

#[test]
fn one_deficient_frame_cannot_borrow_strength_from_its_neighbours() {
    for peak in [QUIET, 0.004] {
        let threshold = (3. * peak).max(0.006);
        for i in 0..7 {
            for lag in 14..=16 {
                let mut pulse = rise();
                pulse[i].1 = peak;
                for frame in &mut pulse[24 - 16..=24 - 14] {
                    frame.1 = SPEECH;
                }
                pulse[24 - lag].1 = threshold.next_down();
                assert!(observed(pulse).lead().is_none(), "peak {i}, W-{lag}");
            }
        }
    }
    for (lag, minimum) in [(15, 0.20_f32), (14, 0.50), (13, 0.50)] {
        let mut pulse = rise();
        pulse[24 - lag].0 = minimum.next_down();
        assert!(observed(pulse).lead().is_none(), "VAD W-{lag}");
    }
    let mut pulse = rise();
    pulse[24 - 13].1 = 0.006_f32.next_down();
    assert!(observed(pulse).lead().is_none());
}

#[test]
fn no_earlier_speech_zero_or_detached_weak_sound_can_prove_this_rise() {
    for lag in 17..=24 {
        for invalid in [(0.20, QUIET), (0., 0.), (0., 0.006), (0.50, SPEECH)] {
            let mut pulse = rise();
            pulse[24 - lag] = invalid;
            assert!(observed(pulse).lead().is_none(), "W-{lag}");
        }
        if lag != 17 {
            let mut pulse = rise();
            pulse[24 - lag].1 = 0.004_f32.next_up();
            assert!(observed(pulse).lead().is_none(), "W-{lag}");
        }
    }
    let mut scene = observed(rise());
    scene.frames[0].2 = None;
    assert!(scene.lead().is_none());
}

#[test]
fn a_clause_older_than_the_observed_frames_still_vetoes_a_rise() {
    let scene = observed(rise());
    let mut prior = PrefixGuard::default();
    for _ in 0..4 {
        prior.push(true, SPEECH);
    }
    for (pcm, voiced, _) in &scene.frames {
        prior.push(*voiced, frame_rms(pcm));
    }
    assert!(prior.clipped_speech(WIDE) && prior.clipped_tail(WIDE));
    let none = PrefixGuard::default();
    for (guard, disputed) in [(prior, none), (none, prior)] {
        assert!(
            scene
                .history
                .prepare(
                    &scene.frames,
                    &scene.clock,
                    Some(scene.trigger),
                    guard,
                    disputed,
                    false
                )
                .is_none()
        );
    }
}

// Exercise the commit bounds independently of the endpoint's shorter limit.
// Account for each original frame, including W0, through the normal mono path.
fn commit(scene: &Scene, samples: usize, cut: bool) -> usize {
    check_commit(scene, samples, cut, cut)
}

fn check_commit(scene: &Scene, samples: usize, cut: bool, expected_cut: bool) -> usize {
    let mut rec = Recording::new(UtteranceKind::Command, 0.90);
    rec.quiet_lead = scene.lead();
    rec.uncontested_wake = true;
    rec.time = scene.trigger.bound.unix_ms;
    for (pcm, _, origin) in scene.frames.range(START..) {
        rec.append_stamped(pcm, *origin);
    }
    let mut stamp = scene.trigger;
    while rec.samples.len() < samples {
        let n = FRAME.min(samples - rec.samples.len());
        rec.append_stamped(&[SPEECH; FRAME][..n], Some(stamp));
        stamp.index += 1;
        stamp.bound.at += Duration::from_millis(80);
        stamp.bound.unix_ms += 80;
        stamp.bound.source_bound_ms += 80;
    }
    rec.leading_speech_cut = cut;
    let original = (rec.id, rec.time, rec.decision_rms());
    let body = rec.samples.clone();
    let bound = rec.audio_start_bound(stamp.bound);
    if rec.quiet_lead.is_some() {
        finish(&mut rec);
    }
    assert_eq!(original, (rec.id, rec.time, rec.decision_rms()));
    assert_eq!(rec.leading_speech_cut, expected_cut);
    let expected_bound = if rec.onset_samples == 0 {
        bound
    } else {
        scene.frames[BEGIN].2.unwrap().bound.source_bound_ms
    };
    assert_eq!(rec.audio_start_bound(stamp.bound), expected_bound);
    assert!(matches!(rec.onset_samples, 0 | 3840));
    assert!(rec.samples[rec.onset_samples..] == body);
    let (prefix, partial) = rec.samples[..rec.onset_samples].as_chunks::<FRAME>();
    assert!(partial.is_empty());
    for (i, block) in prefix.iter().enumerate() {
        assert!(block == &scene.frames[24 - 18 + i].0);
    }
    rec.samples.len()
}

#[test]
fn only_a_joined_rise_can_extend_an_already_long_clip() {
    let scene = observed(rise());
    let lengths = [47, 51, 84].map(|n| commit(&scene, n * FRAME, false));
    assert_eq!(lengths, [64_000, 69_120, 111_360]);
}

#[test]
fn neither_rise_nor_ordinary_lead_can_cross_the_original_readable_budget() {
    let ordinary = Scene::new();
    assert_eq!(commit(&ordinary, 47 * FRAME, false), 64_000);
    assert_eq!(commit(&ordinary, 51 * FRAME, false), 51 * FRAME);
    for scene in [&ordinary, &observed(rise())] {
        for n in [48 * FRAME, 49 * FRAME, 64_000, 64_001, 108_160, 85 * FRAME] {
            assert_eq!(commit(scene, n, false), n);
        }
        for n in [47 * FRAME, 51 * FRAME] {
            assert_eq!(commit(scene, n, true), n);
        }
    }
}

#[test]
fn lp147_dip_requires_a_quiet_lead_and_strong_voice_on_both_sides() {
    for vad in [0.20, PREROLL_VAD_THRESHOLD.next_down()] {
        let mut pulse = notch();
        pulse[24 - 15].0 = vad;
        let scene = observed(pulse);
        assert_eq!(wake_preroll_start(&scene.frames, false, 0.002), START);
        assert!(scene.lead().is_some());
    }
    for lag in [17, 16, 15, 14, 13] {
        let mut pulse = notch();
        pulse[24 - lag].0 = pulse[24 - lag].0.next_down();
        assert!(observed(pulse).lead().is_none(), "VAD W-{lag}");
    }
    for lag in 18..=24 {
        let mut pulse = notch();
        pulse[24 - lag] = (0.1, 0.004_f32.next_up());
        assert!(observed(pulse).lead().is_none(), "detached W-{lag}");
    }
    // At the ordinary VAD boundary, the original primary owns the onset.
    let mut pulse = notch();
    pulse[24 - 15].0 = PREROLL_VAD_THRESHOLD;
    let scene = observed(pulse);
    assert!(wake_preroll_start(&scene.frames, false, 0.002) < START);
    assert!(scene.lead().is_none());
    let mut scene = observed(notch());
    scene.frames[24 - 17].2 = None;
    assert!(scene.lead().is_none());
}

#[test]
fn lp147_no_gap_in_the_energy_bridge_including_minus_seventeen() {
    for peak in [QUIET, 0.004] {
        let threshold = (3. * peak).max(0.006);
        let mut pulse = notch();
        pulse[24 - 18].1 = peak;
        for frame in &mut pulse[24 - 17..=24 - 14] {
            frame.1 = threshold;
        }
        assert!(observed(pulse).lead().is_some());
        for lag in 14..=17 {
            let mut gap = pulse;
            gap[24 - lag].1 = threshold.next_down();
            assert!(observed(gap).lead().is_none(), "peak {peak}, W-{lag}");
        }
    }
}

#[test]
fn lp147_only_whole_voiced_rises_blocked_by_length_mark_a_new_cut() {
    let mut one = rise();
    one[24 - 16].0 = PREROLL_VAD_THRESHOLD;
    for pulse in [one, notch()] {
        let scene = observed(pulse);
        assert!(scene.lead().is_some());
        for n in [47, 51, 84] {
            assert_eq!(commit(&scene, n * FRAME, false), (n + 3) * FRAME);
        }
        for n in [48, 49, 50, 85] {
            assert_eq!(check_commit(&scene, n * FRAME, false, true), n * FRAME);
            assert_eq!(commit(&scene, n * FRAME, true), n * FRAME);
        }
        // The first and last partial clips also exceed their respective
        // extension budgets. An ineligible shape must not set a cut.
        for samples in [63_999, 64_001, 108_801] {
            assert_eq!(commit(&scene, samples, false), samples);
        }
    }
    one[24 - 16].0 = PREROLL_VAD_THRESHOLD.next_down();
    let unvoiced = observed(one);
    assert!(unvoiced.lead().is_some());
    assert_eq!(commit(&unvoiced, 64_000, false), 64_000);
}
