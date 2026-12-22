//! LP278. Drive the first vote and the four 20 ms windows from the same
//! synthetic frames. Rebuild both the PCM and its history after each change.
use super::*;

type Pulse = [([f32; 4], f32); 24];

fn attack(first: usize) -> Pulse {
    let mut p = [([QUIET; 4], 0.1); 24];
    p[first] = ([QUIET, 0.003, 0.005, 0.009], 0.35);
    p[first + 1..=first + 3].fill(([0.010; 4], 0.50));
    p
}

fn observed(p: Pulse) -> Scene {
    let mut scene = Scene::new();
    let mut history = History::default();
    for ((pcm, vote, origin), (quarters, vad)) in scene.frames.iter_mut().zip(p) {
        *vote = (PREROLL_VAD_THRESHOLD..=1.).contains(&vad);
        for (part, level) in pcm
            .as_chunks_mut::<{ FRAME / 4 }>()
            .0
            .iter_mut()
            .zip(quarters)
        {
            for pair in part.as_chunks_mut::<2>().0 {
                *pair = [level, -level];
            }
        }
        let stamp = origin.unwrap();
        let rms = frame_rms(pcm);
        assert_eq!(
            history.observe(stamp.index, Some(stamp.bound.at), vad, rms),
            rms.is_finite()
        );
    }
    let w0 = scene.trigger;
    assert!(history.observe(w0.index, Some(w0.bound.at), 0.50, SPEECH));
    scene.history = history;
    scene
}

#[track_caller]
fn ordinary(p: Pulse) -> Scene {
    let scene = observed(p);
    assert_eq!(wake_preroll_start(&scene.frames, false, 0.002), START);
    let lead = scene.lead().expect("soft attack on the 15-frame crop");
    assert!(matches!(lead.kind, LeadKind::Ordinary));
    scene
}

#[track_caller]
fn reject(p: Pulse) {
    assert!(observed(p).lead().is_none());
}

#[test]
fn all_four_positions_and_both_kinds_of_soft_vote() {
    for first in START..=START + 3 {
        for vad in [0.35, 0.50_f32.next_down(), 0.50, 1.0] {
            let mut p = attack(first);
            p[first].1 = vad;
            ordinary(p);
        }
    }
}

#[test]
fn keep_the_previous_paths_at_the_left_and_upper_boundaries() {
    let earlier = observed(attack(START - 1));
    assert!(matches!(
        earlier.lead().unwrap().kind,
        LeadKind::Rise { voiced: true }
    ));
    let mut hard = attack(START);
    hard[START] = ([0.006; 4], 0.50);
    check_commit(&ordinary(hard));
}

// Choose the fourth quarter so the measured 80 ms RMS lands on a specific
// f32, while the first crossing and final energy remain admissible.
fn at_rms(target: f32) -> Pulse {
    let mut p = attack(START);
    let last = (4. * f64::from(target).powi(2) - 3. * f64::from(QUIET).powi(2)).sqrt();
    p[START].0 = [QUIET, QUIET, QUIET, last as f32];
    assert_eq!(frame_rms(&observed(p).frames[START].0), target);
    p
}

#[test]
fn both_interior_rms_neighbours_can_cross_in_the_last_quarter() {
    ordinary(at_rms(0.004_f32.next_up()));
    ordinary(at_rms(0.006_f32.next_down()));
}

#[test]
fn neither_rms_endpoint_nor_a_non_vote_or_late_vote_can_start_the_attack() {
    // At exactly .006, use .35 to avoid the pre-existing strong-vote path.
    reject(at_rms(0.004));
    reject(at_rms(0.006));
    reject(attack(START + 4));
    let mut p = attack(START);
    p[START].1 = 0.35_f32.next_down();
    reject(p);
}

#[test]
fn require_quiet_even_next_to_the_attack_and_never_skip_the_first_vote() {
    let first = START + 3;
    for i in 0..first {
        for bad in [
            ([QUIET; 4], 0.20),
            ([QUIET; 4], 0.35),
            ([0.; 4], 0.1),
            ([0.004_f32.next_up(); 4], 0.1),
        ] {
            let mut p = attack(first);
            p[i] = bad;
            reject(p);
        }
    }
}

#[test]
fn accept_exact_confirmation_thresholds_and_any_position_of_the_peak_floor() {
    let first = START + 3;
    for peak in [QUIET, 0.0025] {
        let limit = (3. * peak).max(0.006);
        for i in 0..first {
            let mut p = attack(first);
            p[i] = ([peak; 4], 0.20_f32.next_down());
            p[first].0[3] = limit;
            p[first + 1..=first + 3].fill(([limit; 4], 0.50));
            ordinary(p);
        }
    }
}

#[test]
fn require_absolute_and_relative_energy_on_the_last_quarter_and_each_confirmation() {
    let first = START + 3;
    for peak in [QUIET, 0.0025] {
        let too_low = (3. * peak).max(0.006).next_down();
        for i in 0..first {
            for j in first..=first + 3 {
                let mut p = attack(first);
                p[i].0.fill(peak);
                if j == first {
                    p[j].0[3] = too_low;
                } else {
                    p[j].0.fill(too_low);
                }
                reject(p);
            }
        }
    }
}

#[test]
fn a_later_strong_run_cannot_repair_one_missing_confirmation() {
    for i in START + 1..=START + 3 {
        let mut p = attack(START);
        p[START + 4..=START + 6].fill(([0.010; 4], 0.50));
        p[i].1 = 0.50_f32.next_down();
        reject(p);
    }
}

fn rising(background: f32) -> Pulse {
    let mut p = attack(START);
    p[..START].fill(([0.0002; 4], 0.1));
    p[START - 1].0.fill(background);
    let bridge = 1.5 * background.max(0.0006);
    p[START].0 = [bridge.next_down(), bridge, bridge, 0.009];
    p
}

#[test]
fn inclusive_bridge_reaches_all_twelve_confirmation_windows() {
    for background in [0.0002, QUIET, 0.0025] {
        for j in 0..12 {
            let mut p = rising(background);
            p[START + 1 + j / 4].0[j % 4] = p[START].0[1];
            ordinary(p);
        }
    }
}

#[test]
fn first_window_must_be_lower_and_no_gap_can_hide_in_a_loud_frame() {
    for background in [0.0002, QUIET, 0.0025] {
        let mut p = rising(background);
        let bridge = p[START].0[1];
        p[START].0[0] = bridge;
        reject(p);
        // The third quarter follows the crossing. The fourth has a separate
        // energy requirement. Only the bridge limits the next 12 quarters.
        for index in std::iter::once(2).chain(4..16) {
            let mut p = rising(background);
            p[START + index / 4].0[index % 4] = bridge.next_down();
            reject(p);
        }
    }
}

#[test]
fn reject_sparse_impulses_despite_a_quiet_floor_and_loud_averages() {
    // The relative bridge is just .0009 here. Even when every window
    // meets it, a train of separated peaks is not a sustained onset.
    let mut p = rising(0.0002);
    let bridge = p[START].0[1];
    for frame in &mut p[START + 1..=START + 3] {
        frame.0 = [bridge, bridge, bridge, 0.012];
    }
    reject(p);
    for i in START + 1..=START + 3 {
        let mut p = rising(0.0002);
        p[i].0 = [0.009, 0.004, 0.004, 0.009];
        reject(p);
    }
    let mut p = rising(0.0002);
    p[START].0 = [0.0002, 0.009, bridge, 0.006];
    reject(p);
}

#[test]
fn quiet_dip_after_confirmation_starts_is_only_one_window_total() {
    let mut p = rising(0.0002);
    p[START + 1].0[3] = 0.004;
    p[START + 3].0[0] = 0.004_f32.next_up();
    ordinary(p);
    p[START + 3].0[0] = 0.004;
    reject(p);
}

#[test]
fn each_attack_window_must_be_positive_and_finite() {
    for i in 0..4 {
        for invalid in [0.0, f32::NAN, f32::INFINITY] {
            let mut p = at_rms(0.005);
            p[START].0[i] = invalid;
            reject(p);
        }
    }
}

#[test]
fn the_first_quarter_is_quiet_even_when_the_relative_bridge_is_higher() {
    // A floor of .003 leaves the relative bridge at .0045. The first
    // quarter must still be quiet on the same absolute scale as the history.
    let mut p = attack(START);
    p[..START].fill(([0.003; 4], 0.1));
    for level in [0.004_f32.next_down(), 0.004, 0.004_f32.next_up(), 0.0044] {
        p[START].0 = [level, 0.0041, 0.0041, 0.0091];
        let scene = observed(p);
        assert!(scene.history.rms[START] > 0.004 && scene.history.rms[START] < 0.006);
        assert_eq!(
            scene.history.soft_onset(START, &scene.frames),
            level <= 0.004
        );
        assert_eq!(scene.lead().is_some(), level <= 0.004);
    }
}

#[test]
fn the_window_guard_checks_the_retained_pcm_even_after_a_valid_vote() {
    // Isolate the PCM check. Corrupt one window or vote *after* observation
    // so that invalid history cannot short-circuit the check under test.
    let mut scene = ordinary(attack(START));
    for i in 0..4 {
        let at = START + i;
        scene.frames[at].1 = false;
        assert!(!scene.history.soft_onset(START, &scene.frames));
        scene.frames[at].1 = true;
        for j in 0..4 {
            let original = scene.frames[at].0;
            for invalid in [0.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                scene.frames[at].0.as_chunks_mut::<{ FRAME / 4 }>().0[j].fill(invalid);
                assert!(!scene.history.soft_onset(START, &scene.frames));
                scene.frames[at].0 = original;
                assert!(scene.history.soft_onset(START, &scene.frames));
            }
        }
    }
}

#[test]
fn an_older_clause_or_missing_origin_still_blocks_the_wider_crop() {
    let mut scene = observed(attack(START));
    let mut clause = PrefixGuard::default();
    for _ in 0..4 {
        clause.push(true, SPEECH);
    }
    for (pcm, vote, _) in &scene.frames {
        clause.push(*vote, frame_rms(pcm));
    }
    assert!(clause.clipped_speech(WIDE) && clause.clipped_tail(WIDE));
    let none = PrefixGuard::default();
    for (guard, disputed) in [(clause, none), (none, clause)] {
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
    scene.frames[BEGIN].2 = None;
    assert!(scene.lead().is_none());
}

#[test]
fn preserve_all_three_or_none_and_keep_the_tail_decision_and_vetoes() {
    for first in START..=START + 3 {
        let mut p = attack(first);
        p[BEGIN].0.fill(0.0005);
        p[BEGIN + 1].0.fill(0.0008);
        check_commit(&ordinary(p));
    }
}

fn check_commit(scene: &Scene) {
    for (samples, cut, ambiguous, added) in [
        (47 * FRAME, false, false, 3 * FRAME),
        (46 * FRAME + 640, false, false, 0),
        (48 * FRAME, false, false, 0),
        (50 * FRAME, false, false, 0),
        (51 * FRAME, false, false, 0),
        (47 * FRAME, true, false, 0),
        (47 * FRAME, false, true, 0),
    ] {
        let mut rec = scene.capture();
        let mut stamp = scene.trigger;
        while rec.samples.len() < samples {
            stamp.index += 1;
            stamp.bound.at += Duration::from_millis(80);
            stamp.bound.unix_ms += 80;
            stamp.bound.source_bound_ms += 80;
            let n = (samples - rec.samples.len()).min(FRAME);
            rec.append_stamped(&[-SPEECH; FRAME][..n], Some(stamp));
        }
        rec.leading_speech_cut = cut;
        rec.ambiguous_source = ambiguous;
        let body = rec.samples.clone();
        let original = (rec.id, rec.time, rec.decision_rms());
        finish(&mut rec);
        assert_eq!((rec.id, rec.time, rec.decision_rms()), original);
        assert_eq!(
            (rec.leading_speech_cut, rec.ambiguous_source),
            (cut, ambiguous)
        );
        let start = if added == 0 { START } else { BEGIN };
        assert_eq!(
            rec.audio_start_bound(stamp.bound),
            scene.frames[start].2.unwrap().bound.source_bound_ms
        );
        assert_eq!(rec.onset_samples, added);
        assert!(rec.samples[added..] == body);
        if added > 0 {
            for i in 0..3 {
                assert!(rec.samples[i * FRAME..(i + 1) * FRAME] == scene.frames[BEGIN + i].0);
            }
        }
    }
}
