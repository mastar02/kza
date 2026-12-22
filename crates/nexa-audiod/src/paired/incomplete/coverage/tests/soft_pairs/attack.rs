//! HF444. What can the admitted stereo totals and the offered peer windows
//! distinguish? The clock, VAD and primary steps below are synthetic inputs.
//! No device, model, permission change, actual utterance or DSP is simulated.
use super::*;
use crate::endpoint::EndpointDecision;
use floor::{Activity, Band};
use nexa_proto::v1::ChannelComparison;
use std::ops::Range;

#[derive(Debug, PartialEq)]
struct Evidence {
    coverage: PrivateWakeCoverage,
    clip: ChannelComparison,
    // Every opportunity before scheduling. No peer assessment is implied.
    offered: Vec<Offer>,
}

#[derive(Clone, Debug, PartialEq)]
struct Offer {
    end: u64,
    band: Band,
    activity: Option<Activity>,
    generation: u64,
    levels: ChannelComparison,
}

// Independent calendar. Tile each of the two floor runs from its own
// start. The eight intervening frames are above .004, so discard both
// incomplete tails. Exact ordered equality also rules out ANY extra offer.
fn verify_schedule(offers: &[Offer], live: usize, f: u64, before: Range<u64>) -> Result<(), u64> {
    let mut actual = offers.iter();
    for (base, last) in [(0, f), (f + 8, 750)] {
        for end in (base + 25..=last).step_by(25) {
            let pulses = (end - 24..=end).filter(|n| before.contains(n)).count();
            // A single unit sample per live frame. The optional peer pulse
            // has constant magnitude. Private VAD is a separate bit here:
            // neither energy bin from the clip classifier is populated.
            let mut energy = vec![0; 2];
            let mut zero_frames = vec![0; 2];
            energy[live] = 25;
            energy[1 - live] = pulses as u64 * 256_u64.pow(2) * N as u64;
            zero_frames[1 - live] = 25 - pulses as u32;
            let expected = Offer {
                end,
                band: if end <= base + 50 {
                    Band::Early
                } else {
                    Band::Sustained
                },
                activity: Some(Activity::Quiet),
                generation: 5,
                levels: ChannelComparison {
                    live_channel: Some(live as u32),
                    voice_frames: 0,
                    background_frames: 0,
                    energy,
                    voice_energy: vec![0; 2],
                    background_energy: vec![0; 2],
                    clipped_samples: vec![0; 2],
                    zero_frames,
                },
            };
            if actual.next() != Some(&expected) {
                return Err(end);
            }
        }
    }
    actual.next().map_or(Ok(()), |extra| Err(extra.end))
}

fn bipolar(level: i16) -> [i16; N] {
    std::array::from_fn(|s| if s % 16 < 8 { level } else { -level })
}

// One-based frames after warmup. Live leaves the floor on F+1 and has
// eight high frames. W=F+5. Compare a fixed W-15..W+13 inclusive span.
fn trace(live: usize, f: u64, before: Range<u64>, lag: u64, vad_lag: u64) -> Evidence {
    let w = f + 5;
    let mut m = Meter::default();
    let mut pos = point(0);
    let mut clip = Totals::default();
    let mut offered = Vec::new();
    // Move one nonzero S16 sample on the quiet channel between frames.
    let quiet = |phase: u64, peer: i16| {
        let mut x = [0; N];
        x[(phase % 13) as usize] = 1;
        stereo_sample(live, x, bipolar(peer))
    };
    let floor: Vec<_> = (0..13).map(|phase| quiet(phase, 0)).collect();
    let body = [0, 320].map(|peer| stereo_sample(live, bipolar(512), bipolar(peer)));
    let mut tick = || {
        pos.number += 1;
        pos.bound.at += Duration::from_millis(80);
        pos.bound.unix_ms += 80;
        pos.bound.source_bound_ms += 80;
        pos
    };
    assert_eq!((WARM, BLOCK), (32, 750));
    for n in 0..32 {
        let pair = floor[n % 13];
        let offer = m.measure(
            5,
            tick(),
            Some((false, false)),
            PrimaryStep::Idle,
            true,
            Some((
                pair.level,
                Some(pair.frame.with_private_activity(0., false)),
            )),
        );
        assert!(offer.is_none() && m.closed.is_none());
        assert_eq!(m.totals.measured_frames, 0);
    }
    for i in 1..=BLOCK {
        let high = (f + 1..=f + 8).contains(&i);
        let voiced = high && i > f + vad_lag;
        let pair = if high {
            let peer_start = f + 1 + lag;
            body[usize::from((peer_start..peer_start + 4).contains(&i))]
        } else if before.contains(&i) {
            quiet(i, 256)
        } else {
            floor[(i % 13) as usize]
        };
        let vad = if voiced { 0.9 } else { 0.0 };
        if (w - 15..=w + 13).contains(&i) {
            clip = clip
                .append(pair.frame.classify(vad, false).unwrap(), N)
                .unwrap();
        }
        let route = if i == w {
            PrimaryStep::Started
        } else if i == w + 13 {
            PrimaryStep::Capture(EndpointDecision::Complete)
        } else if (w + 1..w + 13).contains(&i) {
            PrimaryStep::Capture(EndpointDecision::Listening)
        } else {
            PrimaryStep::Idle
        };
        let offered_pair = m.measure(
            5,
            tick(),
            Some((i == w, false)),
            route,
            !high && !(w..=w + 13).contains(&i),
            Some((
                pair.level,
                Some(pair.frame.with_private_activity(vad, false)),
            )),
        );
        assert_eq!(m.totals.measured_frames, i);
        assert_eq!(m.closed.is_some(), i == BLOCK);
        if let Some((band, window)) = offered_pair {
            offered.push(Offer {
                end: i,
                band,
                activity: m.floor.live_in(band),
                generation: window.generation,
                levels: window.report(25 * N).unwrap(),
            });
        }
    }
    assert_eq!(verify_schedule(&offered, live, f, before), Ok(()));
    let coverage = m.closed.unwrap();
    assert_eq!(coverage.measured_frames, BLOCK);
    assert_eq!(coverage.starts.unwrap().completed, 1);
    let counts = coverage.channel_floor.unwrap();
    assert_eq!((counts.paired_frames, counts.low_frames), (750, 742));
    assert_eq!(counts.peer_strong, 0);
    assert_eq!(counts.raw_pairs.unwrap().peer_strong, 0);
    // Both floor runs contain at least three full windows.
    assert_eq!(counts.early_voice, unassessed(4));
    assert_eq!(counts.peer_voice, unassessed(offered.len() as u64 - 4));
    assert_eq!(counts.soft_voice, unassessed(0));
    assert_eq!(counts.mixed_voice, unassessed(0));
    Evidence {
        coverage,
        clip: clip.report(29 * N).unwrap(),
        offered,
    }
}

#[test]
fn the_same_counts_hide_late_attacks_and_detached_early_energy() {
    for live in 0..=1 {
        let aligned = trace(live, 99, 0..0, 0, 0);
        let counts = aligned.coverage.channel_floor.unwrap();
        assert_eq!(counts.sustained, 594);
        assert_eq!(counts.raw_pairs.unwrap().during_floor_raised, 0);
        assert_eq!(opportunities(counts), (4, 24));
        assert_eq!(aligned.offered.len(), 28);
        assert!(
            aligned
                .offered
                .iter()
                .all(|o| o.levels.energy[1 - live] == 0)
        );
        assert_eq!(
            aligned.clip.voice_energy[1 - live],
            4 * 320_u64.pow(2) * N as u64
        );

        for d in [1, 2] {
            // Same peer pulse, but 80 or 160 ms later inside the high run.
            assert_eq!(trace(live, 99, 0..0, d, 0), aligned);
            // An attached lead and an earlier isolated pulse occupy the
            // same prefix, in the 24 frames after the last offered window.
            let lead = trace(live, 99, 100 - d..100, 0, 0);
            assert_eq!(trace(live, 99, 90..90 + d, 0, 0), lead);
            let low = lead.coverage.channel_floor.unwrap();
            assert_eq!(low.peer_raised, d);
            assert_eq!(low.raw_pairs.unwrap().during_floor_raised, d * 4);
            assert_eq!(lead.offered, aligned.offered);
        }
    }
}

#[test]
fn the_last_two_floor_frames_reach_the_peer_only_at_a_window_boundary() {
    // Enumerate phases, not a prevalence estimate. The next live frame
    // exceeds .004, so no soft or mixed window may rescue the suffix.
    let mut histogram = [0; 3];
    for f in 75..100 {
        let evidence = trace(0, f, f - 1..f + 1, 0, 0);
        let edge = evidence.offered.iter().find(|o| o.end == 75).unwrap();
        assert_eq!(edge.band, Band::Sustained);
        let energy = edge.levels.energy[1];
        let per_frame = 256_u64.pow(2) * N as u64;
        assert_eq!(energy % per_frame, 0);
        let visible = energy / per_frame;
        assert_eq!(visible, 77_u64.saturating_sub(f));
        histogram[visible as usize] += 1;
    }
    assert_eq!(histogram, [23, 1, 1]);
}

#[test]
fn peer_energy_moving_across_a_live_vote_changes_the_clip_bins() {
    for live in 0..=1 {
        // The active VAD first votes at 102 although level rose at 100.
        let early = trace(live, 99, 0..0, 0, 2);
        let late = trace(live, 99, 0..0, 2, 2);
        assert_eq!(early.coverage, late.coverage);
        assert_eq!(early.offered, late.offered);
        assert_eq!(early.clip.energy, late.clip.energy);
        assert_eq!(early.clip.voice_frames, 6);
        let peer = 1 - live;
        let e = 320_u64.pow(2) * N as u64;
        let bins = |c: &ChannelComparison| [c.background_energy[peer], c.voice_energy[peer]];
        assert_eq!(bins(&early.clip), [2 * e, 2 * e]);
        assert_eq!(bins(&late.clip), [0, 4 * e]);
    }
}

#[test]
fn a_single_frame_at_the_edge_changes_one_offer_despite_equal_totals() {
    let mut earlier = trace(0, 76, 75..76, 0, 0);
    let mut attached = trace(0, 76, 76..77, 0, 0);
    assert_eq!(earlier.coverage, attached.coverage);
    assert_eq!(earlier.clip, attached.clip);
    // Only the window ending at 75 can see the earlier pulse.
    let a = earlier.offered.remove(2);
    let b = attached.offered.remove(2);
    assert_eq!(earlier.offered, attached.offered);
    assert_eq!((a.end, b.end), (75, 75));
    assert_eq!(a.levels.energy[1], 256_u64.pow(2) * N as u64);
    assert_eq!(b.levels.energy[1], 0);
    assert_eq!((a.levels.zero_frames[1], b.levels.zero_frames[1]), (24, 25));
}

#[test]
fn a_zero_peer_window_must_still_arrive_in_full_and_on_time() {
    let mut offers = trace(1, 99, 0..0, 0, 0).offered;
    let check = |rows: &[Offer]| verify_schedule(rows, 1, 99, 0..0);
    assert_eq!(check(&offers), Ok(()));
    offers[2].end += 1;
    assert_eq!(check(&offers), Err(75));
    offers[2].end -= 1;
    offers[2].band = Band::Early;
    assert_eq!(check(&offers), Err(75));
    offers[2].band = Band::Sustained;
    offers[2].levels.zero_frames[0] -= 1;
    assert_eq!(check(&offers), Err(75));
    offers[2].levels.zero_frames[0] += 1;
    assert_eq!(check(&offers), Ok(()));
    let missing = offers.remove(2);
    assert_eq!(check(&offers), Err(75));
    offers.insert(2, missing);
    assert_eq!(check(&offers), Ok(()));
    offers.push(Offer {
        end: 750,
        ..offers[2].clone()
    });
    assert_eq!(check(&offers), Err(750));
}
