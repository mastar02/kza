//! LP166. W−k is k frames before the primary. Every candidate below
//! keeps the original twenty frames and all samples from W0 onwards.
use super::*;

const VOICE: f32 = 1024. / 32768.;

fn empty() -> (PrefixGuard, PrefixGuard) {
    Default::default()
}

fn scene(first: usize, edit: Option<(usize, f32, f32)>) -> Scene {
    let mut s = Scene::new();
    s.history = History::default();
    for (i, (pcm, voiced, stamp)) in s.frames.iter_mut().enumerate() {
        let before = 24 - i;
        let (vad, rms) = if let Some((_, p, r)) = edit.filter(|e| e.0 == before) {
            (p, r)
        } else if (14..=first).contains(&before) {
            (0.50, VOICE)
        } else if before == first + 1 {
            // Above the floor-relative limit but still Level::Quiet.
            (0.01, 106. / 32768.)
        } else {
            (0.01, (32 + i) as f32 / 32768.)
        };
        pcm.fill(rms);
        *voiced = vad >= PREROLL_VAD_THRESHOLD;
        let at = stamp.unwrap();
        s.history
            .observe(at.index, Some(at.bound.at), vad, frame_rms(pcm));
    }
    s.history
        .observe(s.trigger.index, Some(s.trigger.bound.at), 0.9, VOICE);
    s
}

fn lead(s: &Scene, kept: usize, guards: (PrefixGuard, PrefixGuard)) -> Option<Box<Lead>> {
    s.history
        .prepare_for(kept, &s.frames, &s.clock, Some(s.trigger), guards, false)
}

fn capture(s: &Scene, samples: usize, paired: bool) -> Recording {
    let mut rec = Recording::new(UtteranceKind::Command, 0.9);
    rec.uncontested_wake = true;
    rec.time = s.trigger.bound.unix_ms;
    rec.onset_samples = 5 * FRAME;
    rec.quiet_lead =
        s.history
            .prepare_for(20, &s.frames, &s.clock, Some(s.trigger), empty(), paired);
    assert!(rec.quiet_lead.is_some());
    for (pcm, _, stamp) in s.frames.range(4..) {
        rec.append_stamped(pcm, *stamp);
    }
    let mut stamp = s.trigger;
    while rec.samples.len() < samples {
        let n = FRAME.min(samples - rec.samples.len());
        rec.append_stamped(&[VOICE; FRAME][..n], Some(stamp));
        stamp.index += 1;
        stamp.bound.at += Duration::from_millis(80);
        stamp.bound.unix_ms += 80;
        stamp.bound.source_bound_ms += 80;
    }
    rec
}

#[test]
fn the_actual_fallback_adds_only_missing_quiet_frames_and_preserves_the_decision() {
    for (first, extra) in [(17, 1), (18, 2), (19, 3)] {
        let s = scene(first, None);
        assert_eq!(
            primary_preroll_start(&s.frames, false, 0.0017, |_| false),
            4
        );
        // Include synthetic sizes above the normal endpoint to isolate the
        // two review budgets. A half frame never buys a shorter prefix.
        for n in [47, 48, 49, 50, 51, 84, 85, 86, 87, 88] {
            for tail in [0, FRAME / 2] {
                let mut r = capture(&s, n * FRAME + tail, false);
                let key = (r.id, r.time, r.decision_rms().to_bits());
                let body = r.samples.clone();
                let last = r.sample_span.unwrap().1.bound;
                let budget = if n <= 50 { 50 } else { 87 };
                let added = if tail == 0 && n + extra <= budget {
                    extra
                } else {
                    0
                };
                finish(&mut r);
                assert_eq!(key, (r.id, r.time, r.decision_rms().to_bits()));
                assert!(!r.clipped_prefix());
                assert_eq!(r.onset_samples, (5 + added) * FRAME);
                assert!(r.samples[added * FRAME..] == body);
                for i in 0..added {
                    assert!(r.samples[i * FRAME..(i + 1) * FRAME] == s.frames[4 - added + i].0);
                }
                assert_eq!(
                    r.audio_start_bound(last),
                    s.frames[4 - added].2.unwrap().bound.source_bound_ms
                );
            }
        }
    }
}

#[test]
fn earlier_votes_weak_sound_and_dips_cannot_be_skipped_to_find_a_later_window() {
    for first in [16, 20] {
        assert!(lead(&scene(first, None), 20, empty()).is_none());
    }
    for first in 17..=19 {
        for k in first + 1..=24 {
            for (p, r, ok) in [
                (0.20_f32.next_down(), 0.004, true),
                (0.2, QUIET, false),
                (0.01, 0., false),
                (0.01, 0.004_f32.next_up(), false),
                (0.35, QUIET, false),
                (0.49, VOICE, false),
                (f32::NAN, QUIET, false),
            ] {
                let s = scene(first, Some((k, p, r)));
                assert_eq!(lead(&s, 20, empty()).is_some(), ok, "{first} {k} {p} {r}");
            }
        }
        for k in 14..=first {
            for (p, r, ok) in [
                (0.5, 0.006, true),
                (0.5_f32.next_down(), VOICE, false),
                (0.9, 0.006_f32.next_down(), false),
                (0.2, VOICE, false),
            ] {
                let mut s = scene(first, Some((k, p, r)));
                assert_eq!(lead(&s, 20, empty()).is_some(), ok);
                s.frames[24 - k].1 = false;
                assert!(lead(&s, 20, empty()).is_none());
            }
        }
    }
}

#[test]
fn neither_edge_can_clear_a_prior_clause_or_a_disputed_tail() {
    let s = scene(17, None);
    // Independent masks stress both checks even when the activity marks
    // disagree with the in-ring VAD. The last clause predates the ring.
    for (older, expected) in [
        (&[21, 22, 23][..], [true, false]),
        (&[21, 24, 25, 26][..], [false, true]),
        (&[25, 26, 27, 28][..], [true, true]),
    ] {
        let mut guard = PrefixGuard::default();
        for k in (1..=29).rev() {
            let voiced = older.contains(&k) || (14..=17).contains(&k);
            guard.push(voiced, if voiced { SPEECH } else { QUIET });
        }
        assert_eq!([20, 21].map(|n| guard.clipped_speech(n)), expected);
        assert_eq!([20, 21].map(|n| guard.clipped_tail(n)), expected);
        let empty = PrefixGuard::default();
        for guards in [(guard, empty), (empty, guard)] {
            assert!(lead(&s, 20, guards).is_none());
        }
    }
}

// At every width k the head has k−first quiet frames. Moving the cut
// within them leaves the gap to earlier voice unchanged and can only
// expose more of its run. The clause search ends at first+32 throughout.
// Build the last 24 marks from the actual candidate, unlike the deliberately
// independent masks above. A retirement keeping fewer cannot qualify.
#[test]
fn no_intermediate_only_veto_with_shared_primary_and_retired_marks() {
    for first in [18, 19] {
        let s = scene(first, None);
        let marks: Vec<_> = s
            .frames
            .iter()
            .map(|(pcm, v, _)| (*v, frame_rms(pcm)))
            .collect();
        let wide = first + 4;
        let check = |blocked: &dyn Fn(usize) -> bool| {
            let edges = blocked(20) || blocked(wide);
            assert!(edges || !(21..wide).any(blocked));
            edges
        };
        let mut seen = [[false; 2]; 2];
        // W−34 through W−25 spans the furthest possible 11-frame
        // connection scan at width 23. Include silent VAD hangover.
        for mut pattern in 0..3_usize.pow(10) {
            let mut guard = PrefixGuard::default();
            for _ in 25..=34 {
                let mark = pattern % 3;
                pattern /= 3;
                guard.push(mark != 0, if mark == 2 { SPEECH } else { QUIET });
            }
            for &(voice, level) in &marks {
                guard.push(voice, level);
            }
            let live = check(&|n| guard.clipped_speech(n));
            let disputed = guard.retire_secondary(24);
            let tail = check(&|n| disputed.clipped_tail(n));
            seen[0][usize::from(live)] = true;
            seen[1][usize::from(tail)] = true;
        }
        assert_eq!(seen, [[true; 2]; 2]);

        // Beyond that scan only a clause can matter. Exercise the last
        // admitted distance and the next one with an actual disputed tail.
        for distance in [31, 32] {
            let newer = first + distance;
            let mut guard = PrefixGuard::default();
            for _ in 0..4 {
                guard.push(true, SPEECH);
            }
            for _ in 24..newer {
                guard.push(false, QUIET);
            }
            for &(voice, level) in &marks {
                guard.push(voice, level);
            }
            let veto = distance == 31;
            assert_eq!(check(&|n| guard.clipped_speech(n)), veto);
            assert_eq!(
                lead(&s, 20, (guard, PrefixGuard::default())).is_none(),
                veto
            );
            let disputed = guard.retire_secondary(newer);
            assert_eq!(check(&|n| disputed.clipped_tail(n)), veto);
            assert_eq!(lead(&s, 20, (guard, disputed)).is_none(), veto);
        }
    }
}

#[test]
fn only_the_complete_primary_history_through_the_trigger_qualifies() {
    let s = scene(19, None);
    for kept in 0..=24 {
        assert_eq!(lead(&s, kept, empty()).is_some(), kept == 20);
    }
    for i in 0..24 {
        let mut broken = scene(19, None);
        broken.frames[i].2 = None;
        assert!(lead(&broken, 20, empty()).is_none());
    }
    let mut broken = scene(19, None);
    broken.trigger.index += 1;
    assert!(lead(&broken, 20, empty()).is_none());
    broken.trigger.index -= 1;
    broken.frames.pop_front();
    assert!(lead(&broken, 20, empty()).is_none());
}

#[test]
fn late_context_never_overrides_the_original_vetoes_or_the_arbitration() {
    let s = scene(18, None);
    for fault in 0..12 {
        let mut r = capture(&s, 40 * FRAME, false);
        match fault {
            0 => r.leading_speech_cut = true,
            1 => r.disputed_tail_cut = true,
            2 => r.cut_owned_by = Some(1),
            3 => r.ambiguous_source = true,
            4 => r.uncontested_wake = false,
            5 => r.kind = UtteranceKind::MultiRateWake,
            6 => r.kind = UtteranceKind::RecoveredCommand,
            7 => r.follow_up_of = Some(uuid::Uuid::new_v4()),
            8 => r.onset_samples = 0,
            9 => r.onset_samples = 4 * FRAME,
            10 => r.onset_samples = 6 * FRAME,
            _ => r.onset_samples = 20 * FRAME,
        }
        let prior = (r.clipped_prefix(), r.onset_samples, r.samples.clone());
        finish(&mut r);
        assert_eq!(prior, (r.clipped_prefix(), r.onset_samples, r.samples));
    }
}

#[test]
fn twenty_frames_without_the_trigger_are_insufficient_even_at_the_right_offset() {
    let s = scene(18, None);
    for (size, added) in [(20, 0), (21, 2)] {
        let mut r = capture(&s, size * FRAME, false);
        let original = r.samples.clone();
        finish(&mut r);
        assert_eq!(r.onset_samples, (5 + added) * FRAME);
        assert!(r.samples[added * FRAME..] == original);
        assert!(!r.clipped_prefix());
    }
}

// Exercise the real unsealed, generation-bound totals. A paired reader
// additionally requires a ring ticket, which this fixture never supplies.
#[test]
fn totals_require_both_the_original_and_the_extended_private_span() {
    for fault in 0..6 {
        let mut s = scene(19, None);
        let (mut writer, mut reader) = channel_comparison::queue(1);
        let mut channel = |sample: f32, voice: bool| {
            let raw = [(sample * 32768.) as i16, -32].repeat(FRAME);
            writer.record(&[sample; FRAME], &raw, 0, 7, 0, None);
            reader.consumed += FRAME as u64;
            reader
                .take(Some(7))
                .unwrap()
                .classify(if voice { 0.5 } else { 0.01 }, false)
        };
        for (pcm, voiced, stamp) in &mut s.frames {
            stamp.as_mut().unwrap().channels = channel(pcm[0], *voiced);
        }
        s.trigger.channels = channel(VOICE, true);
        match fault {
            1 => s.frames[2].2.as_mut().unwrap().channels = None,
            2 => s.frames[4].2.as_mut().unwrap().channels = None,
            3 => s.frames[1].2.as_mut().unwrap().bound.source_bound_ms = 0,
            _ => {}
        }
        let mut rec = capture(&s, 21 * FRAME, fault == 5);
        assert_eq!(rec.channels.is_some(), fault != 2);
        if fault == 4 {
            s.tx.send_replace(AmbientDemand::for_test(8));
        }
        finish(&mut rec);
        assert_eq!(rec.samples.len(), 24 * FRAME);
        assert_eq!(
            rec.audio_start_bound(s.trigger.bound) == 0,
            matches!(fault, 3 | 4)
        );
        assert_eq!(rec.channels.is_some(), fault == 0);
        if let Some(total) = rec.channels {
            assert_eq!(total.generation, 7);
            let report = total.report(rec.samples.len()).unwrap();
            let energy: u64 = rec
                .samples
                .iter()
                .map(|x| (x * 32768.) as u64)
                .map(|x| x * x)
                .sum();
            assert_eq!(report.energy[0], energy);
            assert_eq!((report.voice_frames, report.background_frames), (7, 17));
        }
    }
}
