//! LP198/LP199. Positions are relative to W0. Each synthetic frame specifies four
//! successive 20 ms PCM amplitudes and one VAD score. Recompute the history
//! after every mutation, including those inside a single frame.
use super::*;

type Pulse = [([f32; 4], f32); 24];
const Q: f32 = 1. / 512.;
const CROSS: f32 = 1.5 * Q;

fn delayed(peak: f32) -> Pulse {
    let mut p = [([peak; 4], 0.1); 24];
    let floor = peak.max(0.0006);
    let crossing = 1.5 * floor;
    p[24 - 16] = ([floor, crossing, crossing, crossing], 0.35_f32.next_down());
    p[24 - 15..=24 - 13].fill(([(3. * floor).max(0.006); 4], 0.1));
    p[24 - 12..=24 - 10].fill(([crossing; 4], 0.1));
    // Last possible triple. At floor Q only W-8 is Strong.
    p[24 - 9..=24 - 7].fill(([crossing; 4], 0.5));
    p[24 - 8].0 = [0.006; 4];
    p
}

// Shift the crossing to W-17 for an early vote there. Leave exactly one
// gap at W-16 so the original primary preroll still starts at W-15.
fn prior_vote(p: &mut Pulse, lag: usize) {
    if lag == 17 {
        p[24 - 17] = ([Q, CROSS, CROSS, CROSS], 0.35);
        p[24 - 16].0 = [CROSS, CROSS, CROSS, 1.5 * CROSS];
    } else {
        assert_eq!(lag, 16);
        p[24 - 16].1 = 0.35;
    }
    for frame in p[START..].iter_mut().take_while(|f| f.1 < 0.5) {
        frame.1 = 0.35;
    }
}

fn observed(pulse: Pulse) -> Scene {
    let mut scene = Scene::new();
    let mut history = History::default();
    for ((pcm, vote, origin), (blocks, vad)) in scene.frames.iter_mut().zip(pulse) {
        *vote = (PREROLL_VAD_THRESHOLD..=1.).contains(&vad);
        for (part, level) in pcm
            .as_chunks_mut::<{ FRAME / 4 }>()
            .0
            .iter_mut()
            .zip(blocks)
        {
            part.fill(level);
        }
        let stamp = origin.unwrap();
        let rms = frame_rms(pcm);
        assert_eq!(
            history.observe(stamp.index, Some(stamp.bound.at), vad, rms),
            rms.is_finite()
        );
    }
    let w0 = scene.trigger;
    assert!(history.observe(w0.index, Some(w0.bound.at), 0.5, SPEECH));
    scene.history = history;
    scene
}

#[track_caller]
fn accept(p: Pulse, voiced: bool) -> Scene {
    let scene = observed(p);
    assert_eq!(wake_preroll_start(&scene.frames, false, 0.002), START);
    let lead = scene
        .lead()
        .expect("expected an edge on the ordinary 15-frame crop");
    assert!(matches!(lead.kind, LeadKind::Rise { voiced: v } if v == voiced));
    scene
}

#[track_caller]
fn reject(p: Pulse) {
    assert!(observed(p).lead().is_none());
}

#[test]
fn all_triple_positions_and_one_strong_vote_are_sufficient() {
    for voiced in [false, true] {
        for start in START..=24 - 9 {
            for strong in start..start + 3 {
                let mut p = delayed(Q);
                p[24 - 9..=24 - 7].fill(([CROSS; 4], 0.1));
                for frame in &mut p[start..start + 3] {
                    frame.1 = 0.5;
                }
                p[strong].0 = [0.006; 4];
                if voiced {
                    prior_vote(&mut p, 17);
                }
                accept(p, voiced);
            }
        }
    }
}

#[test]
fn a_late_split_or_unconfirmed_triple_cannot_borrow_a_strong_vote() {
    let mut p = delayed(Q);
    p[24 - 9].1 = 0.1;
    p[24 - 6] = ([0.006; 4], 0.5); // First triple ends one frame too late.
    reject(p);
    for lag in 7..=9 {
        let mut p = delayed(Q);
        p[24 - lag].1 = 0.5_f32.next_down(); // Still set in the primary VAD mask.
        reject(p);
    }
    let mut p = delayed(Q);
    p[24 - 8].0 = [0.006_f32.next_down(); 4];
    p[24 - 11] = ([SPEECH; 4], 1.);
    reject(p);
}

#[test]
fn the_bridge_extends_through_the_third_vote_but_no_further() {
    for lag in 7..=12 {
        let mut p = delayed(Q);
        p[24 - 9].0 = [SPEECH; 4];
        p[24 - lag].0 = [CROSS.next_down(); 4];
        reject(p);
    }
    let mut p = delayed(Q);
    p[24 - 6].0 = [0.; 4];
    accept(p, false);
}

#[test]
fn crossing_can_be_in_either_frame_and_need_not_be_monotone_above_the_floor() {
    for first in 0..8 {
        let mut p = delayed(Q);
        let mut blocks = [CROSS; 8];
        blocks[..first].fill(Q);
        blocks[first] = 2. * CROSS;
        // A crossing at the first block also has to grow locally and overall.
        if first == 0 {
            blocks[3] = 3. * CROSS;
        }
        blocks[7] = blocks[7].max(1.5 * blocks[0]).max(1.5 * blocks[4]);
        if first < 4 {
            prior_vote(&mut p, 17);
        }
        p[24 - 17].0.copy_from_slice(&blocks[..4]);
        p[24 - 16].0.copy_from_slice(&blocks[4..]);
        accept(p, first < 4);
    }
}

#[test]
fn local_and_overall_growth_are_independent_inclusive_bounds() {
    let start = 1.25 * Q;
    let last = 1.5 * start;
    for lag in [17, 16] {
        let mut p = delayed(Q);
        if lag == 17 {
            prior_vote(&mut p, 17);
        }
        p[24 - lag].0 = [start, CROSS, CROSS, last];
        accept(p, lag == 17);
        p[24 - lag].0[3] = last.next_down(); // Still passes overall growth.
        reject(p);
    }
    let mut p = delayed(Q);
    p[24 - 17].0 = [start, Q, Q, Q];
    p[24 - 16].0 = [Q, CROSS, CROSS, last];
    accept(p, false);
    p[24 - 16].0[3] = last.next_down(); // Still passes growth within W-16.
    reject(p);
}

#[test]
fn no_holes_nonfinite_samples_recrossings_or_subfloor_edges() {
    for i in 0..8 {
        for invalid in [0., f32::NAN, f32::INFINITY] {
            let mut p = delayed(Q);
            prior_vote(&mut p, 17);
            p[24 - 17 + i / 4].0[i % 4] = invalid;
            reject(p);
        }
        if i >= 2 {
            let mut p = delayed(Q);
            prior_vote(&mut p, 17);
            p[24 - 17 + i / 4].0[i % 4] = CROSS.next_down();
            reject(p);
        }
    }
    accept(delayed(0.0002), false);
    let mut p = delayed(0.0002);
    let below = (1.5 * 0.0006_f32).next_down();
    p[24 - 17].0 = [0.0002; 4];
    p[24 - 16].0 = [0.0002, below, below, below];
    reject(p);
}

#[test]
fn a_drop_in_the_last_block_of_either_frame_can_still_meet_both_growth_bounds() {
    for lag in [17, 16] {
        let mut p = delayed(Q);
        if lag == 17 {
            prior_vote(&mut p, 17);
        }
        // For W-16, keep the first period of W-17 well below the
        // overall growth limit. Isolate the bridge at the last period.
        if lag == 16 {
            p[24 - 17].0[0] = Q / 2.;
        }
        p[24 - lag].0 = [Q / 2., -CROSS, 2. * CROSS, -CROSS];
        accept(p, lag == 17);
        p[24 - lag].0[3] = -CROSS.next_down();
        reject(p);
        // Isolate the growth bound while both last periods clear the bridge.
        let start = 1.25 * Q;
        let last = 1.5 * start;
        p[24 - lag].0 = [start, -CROSS, 2. * CROSS, -last];
        accept(p, lag == 17);
        p[24 - lag].0[3] = -last.next_down();
        reject(p);
    }
}

// Leave headroom even for 0.004.next_up() in the floor or W-17.
// Keep the first crossing in W-16 even if the high background is missed.
fn with_margin() -> Pulse {
    let mut p = delayed(0.004);
    p[24 - 17].0 = [Q; 4];
    p[24 - 16].0 = [Q, 0.008, 0.008, 0.008];
    for f in &mut p[24 - 15..=24 - 7] {
        f.0 = [SPEECH; 4];
    }
    p
}

#[test]
fn a_later_crossing_needs_a_quiet_first_frame() {
    let mut p = delayed(0.004);
    p[24 - 17] = ([0.004; 4], 0.20_f32.next_down());
    p[24 - 16].0[0] = 0.004;
    accept(p, false);
    let mut p = with_margin();
    p[24 - 17] = ([0.004; 4], 0.20_f32.next_down());
    accept(p, false);
    p[24 - 17].1 = 0.20;
    reject(p);
    p[24 - 17].1 = 0.1;
    accept(p, false);
    p[24 - 17].0 = [0.004_f32.next_up(); 4];
    reject(p);
}

#[test]
fn every_background_frame_must_be_quiet_independently_of_contrast() {
    for i in 0..7 {
        let mut p = with_margin();
        for (good, bad) in [
            ((1. / 32768., 0.1), (0., 0.1)),
            ((Q, 0.20_f32.next_down()), (Q, 0.20)),
            ((0.004, 0.1), (0.004_f32.next_up(), 0.1)),
        ] {
            p[i] = ([good.0; 4], good.1);
            accept(p, false);
            p[i] = ([bad.0; 4], bad.1);
            reject(p);
        }
    }
}

#[test]
fn every_background_frame_rms_sets_both_contrast_bounds() {
    for i in 0..7 {
        let mut p = with_margin();
        p[..7].fill(([Q; 4], 0.1));
        p[i] = ([0.; 4], 0.1);
        p[i].0[i % 4] = -0.008; // 80 ms RMS .004, peak .008, mean magnitude .002.
        // Isolate 3x at W-14 and 1.5x at the crossing's last block.
        for (lag, factor) in [(14, 3.), (16, 1.5)] {
            let mut trial = p;
            let limit = factor * 0.004_f32;
            let start = if lag == 14 { 0 } else { 3 };
            trial[24 - lag].0[start..].fill(limit);
            accept(trial, false);
            trial[24 - lag].0[start..].fill(limit.next_down());
            reject(trial);
        }
    }
}

#[test]
fn quiet_history_uses_rms_of_the_whole_frame_before_the_edge() {
    // A single loud 20 ms block contributes half its RMS to the 80 ms
    // frame. The other three blocks here are silent. Neither a peak nor
    // the arithmetic mean of block magnitudes gives that result.
    for i in 0..7 {
        for j in 0..4 {
            let mut p = with_margin();
            p[i] = ([0.; 4], 0.1);
            p[i].0[j] = -0.008;
            accept(p, false);
            p[i].0[j] = -0.008_f32.next_up();
            reject(p);
        }
    }
}

#[test]
fn each_of_the_three_loud_frames_must_have_no_holes_and_meet_both_floors() {
    for background in [Q, 0.004] {
        for lag in 13..=15 {
            let mut p = delayed(background);
            p[24 - lag].0.fill((3. * background).max(0.006).next_down());
            reject(p);
            for block in 0..4 {
                p[24 - lag].0 = [SPEECH; 4];
                p[24 - lag].0[block] = 0.;
                reject(p);
            }
        }
    }
}

#[test]
fn an_edge_cannot_cross_a_clause_an_origin_gap_or_another_crop() {
    let mut scene = observed(delayed(Q));
    let mut clause = PrefixGuard::default();
    for _ in 0..4 {
        clause.push(true, SPEECH);
    }
    for (pcm, vote, _) in &scene.frames {
        clause.push(*vote, frame_rms(pcm));
    }
    assert!(clause.clipped_speech(WIDE) && clause.clipped_tail(WIDE));
    let none = PrefixGuard::default();
    for (kept, guards) in [
        (15, (clause, none)),
        (15, (none, clause)),
        (14, (none, none)),
        (16, (none, none)),
        (20, (none, none)),
    ] {
        assert!(
            scene
                .history
                .prepare_for(
                    kept,
                    &scene.frames,
                    &scene.clock,
                    Some(scene.trigger),
                    guards,
                    false
                )
                .is_none()
        );
    }
    scene.frames[0].2 = None;
    assert!(scene.lead().is_none());
}

#[test]
fn only_voice_before_the_crop_marks_a_length_veto_and_no_tail_is_lost() {
    for vote in [None, Some(17), Some(16)] {
        let mut p = delayed(Q);
        if let Some(lag) = vote {
            prior_vote(&mut p, lag);
        }
        let scene = accept(p, vote.is_some());
        for (samples, fits, blocked_by_length) in [
            (47 * FRAME, true, false),
            (48 * FRAME, false, true),
            (49 * FRAME, false, true),
            (64_000, false, true),
            (51 * FRAME, true, false),
            (84 * FRAME, true, false),
            (85 * FRAME, false, true),
            (63_999, false, false),
            (64_001, false, false),
            (108_801, false, false),
        ] {
            let mut rec = scene.capture();
            rec.samples.resize(samples, SPEECH);
            let original = rec.samples.clone();
            let rms = rec.decision_rms();
            finish(&mut rec);
            assert_eq!(rec.leading_speech_cut, vote.is_some() && blocked_by_length);
            assert_eq!(rec.onset_samples, if fits { 3 * FRAME } else { 0 });
            assert_eq!(rec.decision_rms(), rms);
            assert!(rec.samples[rec.onset_samples..] == original);
            if fits {
                for (actual, (pcm, _, _)) in rec.samples[..rec.onset_samples]
                    .as_chunks::<FRAME>()
                    .0
                    .iter()
                    .zip(scene.frames.range(BEGIN..START))
                {
                    assert!(actual == pcm);
                }
            }
        }
    }
}

#[test]
fn a_competing_veto_never_marks_new_voice_or_adds_context() {
    let mut p = delayed(Q);
    prior_vote(&mut p, 17);
    p[24 - 17].1 = 0.5;
    let scene = accept(p, true);
    for n in [47 * FRAME, 50 * FRAME] {
        for fault in 0..4 {
            let mut rec = scene.capture();
            rec.samples.resize(n, SPEECH);
            match fault {
                0 => rec.uncontested_wake = false,
                1 => rec.ambiguous_source = true,
                2 => rec.disputed_tail_cut = true,
                _ => rec.kind = UtteranceKind::MultiRateWake,
            }
            let original = rec.samples.clone();
            finish(&mut rec);
            assert!(!rec.leading_speech_cut);
            assert_eq!(rec.onset_samples, 0);
            assert!(rec.samples == original);
        }
    }
}

#[test]
fn an_early_crossing_cannot_end_in_a_flat_second_frame() {
    let mut p = delayed(Q);
    prior_vote(&mut p, 17);
    accept(p, true);
    p[24 - 16].0 = [CROSS; 4]; // Global and W-17 growth both meet 1.5.
    reject(p);
    p[24 - 16].0[3] = (1.5 * CROSS).next_down();
    reject(p);
}

#[test]
fn an_early_crossing_needs_a_vote_in_one_of_those_two_frames() {
    let mut p = delayed(Q);
    prior_vote(&mut p, 17);
    p[24 - 17].1 = 0.35_f32.next_down();
    reject(p);
    p[24 - 16].1 = 0.35;
    accept(p, true);
}

#[test]
fn a_missing_vote_at_minus_sixteen_already_spends_the_single_gap() {
    for other in [15, 14] {
        let mut p = delayed(Q);
        prior_vote(&mut p, 17);
        accept(p, true); // Only W-16 is missing.
        p[24 - other].1 = 0.35_f32.next_down();
        reject(p); // Two adjacent or separated gaps.
        p[24 - 16].1 = 0.35;
        accept(p, true); // Only the interior gap remains.
    }
}

#[test]
fn a_vote_followed_by_480_ms_without_votes_is_detached() {
    let mut p = delayed(Q);
    prior_vote(&mut p, 17);
    for f in &mut p[24 - 16..=24 - 11] {
        f.1 = 0.35_f32.next_down();
    }
    reject(p);
}

#[test]
fn count_one_gap_in_total_starting_at_the_first_vote_even_inside_the_crop() {
    for first in 12..=16 {
        let mut p = delayed(Q);
        for f in &mut p[24 - first..=24 - 10] {
            f.1 = 0.35;
        }
        p[24 - 10].1 = 0.35_f32.next_down();
        accept(p, first == 16);
        // Test adjacent gaps and separated ones. The first vote is unchanged.
        for gap in 11..first {
            let mut broken = p;
            broken[24 - gap].1 = 0.35_f32.next_down();
            reject(broken);
        }
    }
}

#[test]
fn a_120_ms_gap_across_two_loud_bridge_frames_is_not_continuous() {
    let mut p = delayed(Q);
    p[24 - 12].0 = [SPEECH, 0., 0., 0.];
    p[24 - 11].0 = [0., 0., 0., SPEECH];
    reject(p);
}

#[test]
fn no_twenty_ms_dip_before_the_triple_can_hide_inside_a_loud_frame() {
    for lag in 10..=15 {
        for i in 0..4 {
            let mut p = delayed(Q);
            p[24 - lag].0 = [SPEECH; 4];
            p[24 - lag].0[i] = CROSS;
            accept(p, false);
            p[24 - lag].0[i] = CROSS.next_down();
            reject(p);
        }
    }
}

#[test]
fn exactly_one_subwindow_in_the_triple_may_reach_the_floor() {
    let mut p = delayed(Q);
    p[24 - 9..=24 - 7].fill(([SPEECH; 4], 0.5));
    // Even a single allowed subwindow cannot waive the whole-frame limit.
    let mut low = p;
    low[24 - 9].0 = [CROSS, CROSS, Q, CROSS];
    reject(low);
    for first in 0..12 {
        let mut trial = p;
        trial[24 - 9 + first / 4].0[first % 4] = Q;
        accept(trial, false);
        for second in first + 1..12 {
            let mut broken = trial;
            broken[24 - 9 + second / 4].0[second % 4] = CROSS.next_down();
            reject(broken);
        }
        trial[24 - 9 + first / 4].0[first % 4] = Q.next_down();
        reject(trial);
    }
}

#[test]
fn later_votes_cannot_rescue_an_earlier_broken_bridge() {
    let mut p = delayed(Q);
    p[24 - 12..=24 - 10].fill(([SPEECH; 4], 0.5));
    p[24 - 12].0 = [Q, Q, SPEECH, SPEECH];
    // A later window would also require that earlier bridge to be intact.
    // The observable result cannot distinguish that from an early return.
    reject(p);
    p[24 - 12].0 = [SPEECH; 4];
    p[24 - 9].0 = [0.; 4];
    accept(p, false); // This hole lies strictly after confirmation.
}

#[test]
fn three_soft_votes_do_not_end_the_bridge_before_a_strong_vote() {
    let mut p = delayed(Q);
    p[24 - 12..=24 - 10].fill(([0.005; 4], 0.5));
    accept(p, false); // First Strong at W-8 confirms W-10..W-8.
    p[24 - 12].0[0] = Q;
    reject(p); // One dip is allowed inside the confirming triple only.
    p[24 - 10].0.fill(0.006);
    accept(p, false); // Now the same dip is inside W-12..W-10.
}
