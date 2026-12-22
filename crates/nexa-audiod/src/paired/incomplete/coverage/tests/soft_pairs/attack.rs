//! HF444. What can the admitted stereo totals and the offered peer windows
//! distinguish? The clock, VAD and primary steps below are synthetic inputs.
//! No device, model, permission change, actual utterance or DSP is simulated.
use super::*;
use crate::endpoint::EndpointDecision;
use nexa_proto::v1::ChannelComparison;
use std::ops::Range;

#[derive(Debug, PartialEq)]
struct Evidence {
    coverage: PrivateWakeCoverage,
    clip: ChannelComparison,
    // Last measured frame and peer energy of each opportunity, BEFORE
    // scheduling. No opportunity is treated as a negative VAD result.
    offered: Vec<(u64, u64)>,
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
    for number in 1..=u64::from(WARM) + BLOCK {
        pos.number = number;
        pos.bound.at += Duration::from_millis(80);
        pos.bound.unix_ms += 80;
        pos.bound.source_bound_ms += 80;
        let i = number.saturating_sub(u64::from(WARM));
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
            pos,
            Some((i == w, false)),
            route,
            !high && !(w..=w + 13).contains(&i),
            Some((
                pair.level,
                Some(pair.frame.with_private_activity(vad, false)),
            )),
        );
        if let Some((band, window)) = offered_pair {
            assert_eq!(m.floor.live_in(band), Some(floor::Activity::Quiet));
            offered.push((i, window.report(25 * N).unwrap().energy[1 - live]));
        }
    }
    let coverage = m.closed.unwrap();
    assert_eq!(coverage.measured_frames, BLOCK);
    assert_eq!(coverage.starts.unwrap().completed, 1);
    let counts = coverage.channel_floor.unwrap();
    assert_eq!((counts.paired_frames, counts.low_frames), (750, 742));
    assert_eq!(counts.peer_strong, 0);
    assert_eq!(counts.raw_pairs.unwrap().peer_strong, 0);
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
        assert!(aligned.offered.iter().all(|&(_, energy)| energy == 0));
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
        let energy: u64 = evidence.offered.iter().map(|&(_, n)| n).sum();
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
