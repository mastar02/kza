//! LP131 / HF27. A sealed span proves continuity, never permission.
//! Only the distinct, live mono stream determines the widened crop.
use super::*;
use Capture::{Continuous, MissingTicket, MonoOnly, NoLease, RotateAtStart};
use channel_comparison::{OtherRing, Totals};

const GENERATION: u64 = 7;
const LEASE: u64 = 19;
const W0: usize = WAKE_LOOKBACK_FRAMES;
const LENGTH: usize = (WIDE + 1) * FRAME;

fn live(i: usize) -> i16 {
    i as i16 + if i < START { 32 } else { 1024 }
}

fn other(i: usize) -> i16 {
    -256 - i as i16
}

fn subscribed() -> AmbientDemand {
    AmbientDemand::for_test(GENERATION)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Capture {
    Continuous,
    NoLease,
    RotateAtStart,
    MissingTicket(usize),
    MonoOnly(usize),
}

// Keep both ends of the real ring alive through the assertions. Closing
// either invalidates the incarnation, independently of any subscription.
fn capture(
    demand: AmbientDemand,
    paired: bool,
    mode: Capture,
    check: impl FnOnce(Recording, &watch::Sender<AmbientDemand>, &OtherRing),
) {
    let (tx, changes) = watch::channel(demand);
    let mut clock = AmbientClock::new(changes);
    let (mut writer, mut reader) = crate::ring::capture_ring();
    let ring = OtherRing::default();
    writer.set_other(ring.clone());
    reader.compare_during(clock.generation);
    let granted = clock.generation.is_some() && mode != NoLease;
    if granted {
        assert!(ring.grant(LEASE));
    }
    let now = AmbientStamp::now();
    let mut history = History::default();
    let mut frames = VecDeque::new();
    for i in 0..=W0 {
        let sample = f32::from(live(i)) / 32768.;
        let vad = if i < START { 0.01 } else { 0.5 };
        if mode == RotateAtStart && i == START {
            assert!(ring.grant(LEASE + 1));
        }
        let mono_only = mode == MonoOnly(i);
        if mono_only {
            assert!(writer.try_push(&[sample; FRAME]).is_ok());
        } else {
            let snapshot = writer.stereo_snapshot((mode != MissingTicket(i)).then_some(0));
            let raw = [live(i), other(i)].repeat(FRAME);
            assert!(
                writer
                    .try_push_compared(&[sample; FRAME], &raw, 0, snapshot)
                    .is_ok()
            );
        }
        let mut pcm = [0.; FRAME];
        assert_eq!(reader.try_read(&mut pcm), FRAME);
        assert!(pcm.iter().all(|&s| s == sample));
        let delta = (W0 - i) as u64 * 80;
        let bound = AmbientStamp {
            at: now.at - Duration::from_millis(delta),
            unix_ms: now.unix_ms - delta,
            // The oldest upstream sample belongs to the *second* extra frame.
            source_bound_ms: now.unix_ms - delta - if i == BEGIN + 1 { 200 } else { 40 },
        };
        clock.frame += 1;
        let origin = FrameOrigin {
            index: clock.frame,
            bound,
            channels: reader
                .take_channels(clock.generation)
                .and_then(|f| f.classify(vad, false)),
        };
        assert_eq!(
            origin.channels.is_some(),
            clock.generation.is_some() && !mono_only
        );
        assert!(history.observe(origin.index, Some(bound.at), vad, sample));
        frames.push_back((pcm, i >= START, Some(origin)));
    }
    let Some(trigger) = frames.pop_back() else {
        panic!("missing W0")
    };
    let mut rec = Recording::new(UtteranceKind::Command, 0.9);
    rec.time = now.unix_ms;
    rec.uncontested_wake = true;
    rec.quiet_lead = history.prepare(
        &frames,
        &clock,
        trigger.2,
        PrefixGuard::default(),
        PrefixGuard::default(),
        paired,
    );
    assert!(rec.quiet_lead.is_some());
    for (pcm, _, origin) in frames.range(START..).chain([&trigger]) {
        rec.append_stamped(pcm, *origin);
    }
    assert_eq!(
        rec.audio_start_bound(now),
        now.unix_ms - (W0 - START) as u64 * 80 - 40
    );
    let mono_gap = matches!(mode, MonoOnly(i) if (START..=W0).contains(&i));
    assert_eq!(
        rec.channels.map(|t| t.generation),
        clock.generation.filter(|_| !mono_gap)
    );
    if let Some(totals) = rec.channels {
        let sealed = granted && !matches!(mode, MissingTicket(i) if (START..=W0).contains(&i));
        assert!(totals.report(rec.samples.len()).is_some());
        assert_eq!(totals.ring_mark().is_some(), sealed);
        assert_eq!(ring.still_current(&totals), sealed);
    }
    check(rec, &tx, &ring);
}

fn publish(mut rec: Recording, demand_changed: bool) -> (AudioUtterance, Option<Totals>) {
    let initial = (rec.id.to_string(), rec.time, rec.decision_rms().to_bits());
    finish(&mut rec);
    assert_eq!(rec.samples.len(), LENGTH);
    assert_eq!(rec.onset_samples, EXTRA * FRAME);
    assert_eq!(rec.sample_span.is_none(), demand_changed);
    let totals = rec.channels;
    let u = rec.into_utterance(
        "escritorio",
        0,
        String::new(),
        0,
        totals.map(|t| t.generation),
    );
    let earliest = initial.1 - (W0 - BEGIN - 1) as u64 * 80 - 200;
    assert_eq!(
        u.audio_start_bound_unix_ms,
        if demand_changed { 0 } else { earliest }
    );
    assert_eq!(initial.0, u.utterance_id);
    assert_eq!(initial.1, u.captured_at_unix_ms);
    assert_eq!(initial.2, u.rms.to_bits());
    assert!(u.uncontested_wake && !u.ambiguous_source && !u.leading_speech_cut);
    assert!(
        u.pcm_f32le
            .iter()
            .copied()
            .eq((BEGIN..=W0)
                .flat_map(|i| (f32::from(live(i)) / 32768.).to_le_bytes().repeat(FRAME)))
    );
    (u, totals)
}

#[test]
fn complete_pair_covers_the_exact_widened_interval_but_cannot_renew_a_lease() {
    capture(subscribed(), true, Continuous, |rec, _, ring| {
        let (u, Some(totals)) = publish(rec, false) else {
            panic!("missing totals")
        };
        assert_eq!(totals.generation, GENERATION);
        assert_eq!(u.channels, totals.report(LENGTH));
        let Some(report) = u.channels else {
            panic!("missing report")
        };
        assert_eq!((report.voice_frames, report.background_frames), (16, 3));
        assert!(ring.still_current(&totals));
        assert!(ring.read(totals, LEASE + 1).is_none());
        let Some(peer) = ring.read(totals, LEASE) else {
            panic!("missing peer")
        };
        assert!(
            peer.iter()
                .copied()
                .eq((BEGIN..=W0).flat_map(|i| other(i).to_le_bytes().repeat(FRAME)))
        );
        ring.clear();
        assert!(!ring.still_current(&totals));
        assert!(ring.read(totals, LEASE).is_none());
    });
}

#[test]
fn the_same_mono_interval_is_published_without_a_review_subscriber() {
    // A registered room can have no current demand and no active lease.
    capture(AmbientDemand::default(), true, NoLease, |rec, _, ring| {
        assert!(ring.snapshot(0).is_none());
        let (u, totals) = publish(rec, false);
        assert!(u.channels.is_none() && totals.is_none());
    });
}

#[test]
fn rotating_the_lease_revokes_the_published_pair_even_with_an_active_replacement() {
    capture(subscribed(), true, Continuous, |rec, _, ring| {
        let (u, Some(totals)) = publish(rec, false) else {
            panic!("missing published pair")
        };
        assert!(u.channels.is_some());
        assert_eq!(u.channels, totals.report(LENGTH));
        assert!(ring.grant(LEASE));
        assert!(ring.read(totals, LEASE).is_some());
        assert!(ring.grant(LEASE + 1));
        assert!(ring.snapshot(0).is_some());
        assert!(!ring.still_current(&totals));
        assert!(ring.read(totals, LEASE).is_none());
        assert!(ring.read(totals, LEASE + 1).is_none());
    });
}

// A ticketless span can still provide complete aggregate levels. Only
// unpaired publication may report them. Neither branch may read the peer.
fn publish_without_ticket(rec: Recording, paired: bool, ring: &OtherRing) {
    let Some(wide) = rec.quiet_lead.as_ref().and_then(|l| l.channels) else {
        panic!("missing wide measurements")
    };
    let Some(report) = wide.report(LENGTH) else {
        panic!("incomplete wide measurements")
    };
    assert_eq!((report.voice_frames, report.background_frames), (16, 3));
    assert!(wide.ring_mark().is_none());
    assert!(ring.read(wide, LEASE).is_none());
    assert!(ring.read(wide, LEASE + 1).is_none());
    let (u, totals) = publish(rec, false);
    assert_eq!(totals.is_none(), paired);
    assert_eq!(u.channels, (!paired).then_some(report));
    if let Some(totals) = totals {
        assert_eq!(totals.generation, GENERATION);
        assert_eq!(totals.report(LENGTH), u.channels);
        assert!(totals.ring_mark().is_none());
        assert!(ring.read(totals, LEASE).is_none());
    }
}

#[test]
fn rotation_between_lead_and_command_does_not_splice_the_two_leases() {
    capture(subscribed(), true, RotateAtStart, |rec, _, ring| {
        let Some(ordinary) = rec.channels else {
            panic!("missing ordinary measurements")
        };
        assert!(ring.read(ordinary, LEASE).is_none());
        assert!(ring.read(ordinary, LEASE + 1).is_some());
        publish_without_ticket(rec, true, ring);
    });
}

#[test]
fn an_active_generation_without_a_grant_is_not_a_ticket() {
    for paired in [true, false] {
        capture(subscribed(), paired, NoLease, |rec, tx, ring| {
            assert_eq!(tx.borrow().generation(), Some(GENERATION));
            assert!(ring.snapshot(0).is_none());
            publish_without_ticket(rec, paired, ring);
        });
    }
}

#[test]
fn one_missing_ticket_anywhere_retains_the_mono_bound_without_a_paired_copy() {
    // Hold demand and the other ring fixed to isolate the publication
    // guard. Toggling paired here does not register a room or grant access.
    for i in BEGIN..=W0 {
        for paired in [true, false] {
            capture(subscribed(), paired, MissingTicket(i), |rec, _, ring| {
                assert!(ring.snapshot(0).is_some());
                publish_without_ticket(rec, paired, ring);
            });
        }
    }
}

#[test]
fn a_missing_measurement_cannot_be_replaced_by_a_shorter_report() {
    for i in [START - 1, START, W0] {
        for paired in [true, false] {
            capture(subscribed(), paired, MonoOnly(i), |rec, _, _| {
                // The ordinary span omits the lead. The wide one includes
                // every ordinary frame, so the inverse asymmetry cannot arise.
                assert_eq!(rec.channels.is_some(), i < START);
                assert!(
                    rec.quiet_lead
                        .as_ref()
                        .is_some_and(|l| l.channels.is_none())
                );
                let (u, totals) = publish(rec, false);
                assert!(u.channels.is_none() && totals.is_none());
            });
        }
    }
}

#[test]
fn withdrawn_demand_stays_absent_through_publication_even_with_a_live_ticket() {
    for paired in [true, false] {
        capture(subscribed(), paired, Continuous, |rec, tx, ring| {
            let Some(wide) = rec.quiet_lead.as_ref().and_then(|l| l.channels) else {
                panic!("missing wide measurements")
            };
            assert!(wide.report(LENGTH).is_some());
            assert_eq!(
                tx.send_replace(AmbientDemand::default()).generation(),
                Some(GENERATION)
            );
            assert!(ring.still_current(&wide));
            assert!(tx.borrow().generation().is_none());
            let (u, totals) = publish(rec, true);
            assert!(u.channels.is_none() && totals.is_none());
            assert!(tx.borrow().generation().is_none());
        });
    }
}

#[test]
fn incompatible_generation_or_frame_count_retires_only_the_comparison() {
    for wrong_generation in [true, false] {
        capture(subscribed(), true, Continuous, |mut rec, _, ring| {
            let (Some(original), Some(lead)) = (&mut rec.channels, &mut rec.quiet_lead) else {
                panic!("missing ordinary totals or lead")
            };
            // Isolate the two final guards, keeping the ticket on both sides.
            if wrong_generation {
                original.generation += 1;
            } else {
                lead.channels = Some(*original);
            }
            let Some(wide) = lead.channels else {
                panic!("missing wide totals")
            };
            assert!(ring.still_current(&wide));
            assert_eq!(original.generation != wide.generation, wrong_generation);
            assert_eq!(wide.report(LENGTH).is_some(), wrong_generation);
            let (u, totals) = publish(rec, false);
            assert!(u.channels.is_none() && totals.is_none());
        });
    }
}

#[test]
fn unconsumed_demand_changes_cannot_publish_an_old_pair_or_bound() {
    for next in [GENERATION, GENERATION + 1, 0] {
        capture(subscribed(), true, Continuous, |rec, tx, ring| {
            assert!(
                rec.quiet_lead
                    .as_ref()
                    .and_then(|l| l.channels)
                    .is_some_and(|t| ring.still_current(&t) && t.report(LENGTH).is_some())
            );
            if next == 0 {
                tx.send_replace(AmbientDemand::default());
                tx.send_replace(AmbientDemand::for_test(GENERATION));
            } else {
                tx.send_replace(AmbientDemand::for_test(next));
            }
            let (u, totals) = publish(rec, true);
            assert!(u.channels.is_none() && totals.is_none());
        });
    }
}
