//! FT58-J. Compare one native command and its acoustic veto with two
//! causal timelines on the same synthetic input. Votes are programmed.
//! No speech recognizer, semantic claim, permission or device is involved.
#![cfg(feature = "voice-lab")]

use nexa_audiod::dsp::{FRAME_SAMPLES, frame_rms};
use nexa_audiod::lab_intervals::{Interval, Intervals};
use ring::digest::{SHA256, digest};
use std::fmt::Write;
use std::sync::Arc;
use std::time::Duration;

// EA2 exercises RoomPipeline and the in-process command-tail API. Its
// cursor checks every sample and vote position. One isolated synthetic
// wake, no follow-up, no extra settling and no trailing inference frame.
#[path = "boundary_audio/replay.rs"]
#[allow(clippy::unwrap_used)]
mod replay;

#[derive(Clone)]
struct Signal {
    pcm: Arc<[f32]>,
    vad: Arc<[f32]>,
}

fn sha(data: &[u8]) -> String {
    let mut text = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        assert!(write!(text, "{b:02x}").is_ok());
    }
    text
}

// Exclusive frame positions, including the trigger in the recording.
// Only the following frames contribute to the endpoint's elapsed time.
const TRIGGER: usize = 32;
const VOICE_END: usize = TRIGGER + 8;
const END: usize = VOICE_END + 8;
const RETURN: usize = VOICE_END + 9;
const TAIL_END: usize = END + 24;

type Block = (f32, f32); // RMS, VAD
const BED: Block = (33. / 32768., 0.02);
const HIGH: Block = (983. / 32768., 0.90);

fn baseline() -> [Block; 96] {
    let mut blocks = [BED; 96];
    blocks[TRIGGER..VOICE_END].fill(HIGH);
    blocks
}

fn signal(blocks: &[Block]) -> Signal {
    // Flip the phase of a different pair in every frame. Each offset is
    // identifiable without changing the RMS or adding a DC component.
    let pcm: Arc<[f32]> = blocks
        .iter()
        .enumerate()
        .flat_map(|(i, &(level, _))| {
            (0..FRAME_SAMPLES).map(move |s| {
                if s.is_multiple_of(2) ^ (s / 2 == i) {
                    level
                } else {
                    -level
                }
            })
        })
        .collect();
    for (frame, &(rms, _)) in pcm.as_chunks::<FRAME_SAMPLES>().0.iter().zip(blocks) {
        assert_eq!(frame_rms(frame).to_bits(), rms.to_bits());
    }
    Signal {
        pcm,
        vad: blocks.iter().map(|b| b.1).collect(),
    }
}

fn timeline(wave: &Signal, mut stream: Intervals) -> Result<Vec<Interval>, &'static str> {
    let mut intervals = vec![];
    for (i, &score) in wave.vad.iter().enumerate() {
        if let Some(clip) = stream.push(score).map_err(|_| "invalid vote")? {
            assert_eq!(clip.observed, i + 1);
            intervals.push(clip);
        }
    }
    intervals.extend(stream.finish());
    Ok(intervals)
}

fn closed(start: usize, stop: usize, observed: usize) -> Interval {
    Interval {
        start,
        stop,
        observed,
        closed: true,
    }
}

async fn native(wave: &Signal, end: usize, tail: &str) -> Result<(), &'static str> {
    let clip = tokio::time::timeout(
        Duration::from_secs(5),
        replay::arm(wave, Some(TRIGGER * FRAME_SAMPLES), None),
    )
    .await
    .map_err(|_| "stalled capture")?
    .ok_or("missing native command")?;
    let start = (TRIGGER - 16) * FRAME_SAMPLES;
    assert_eq!((clip.start, clip.end), (start, end * FRAME_SAMPLES));
    let bytes: Vec<_> = wave.pcm[start..end * FRAME_SAMPLES]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    assert_eq!(clip.pcm, sha(&bytes));
    assert!(!clip.cut);
    assert_eq!(clip.tail, tail);
    Ok(())
}

fn pause(wave: &Signal) -> Result<Vec<Interval>, &'static str> {
    timeline(wave, Intervals::new(6, 14, 4).map_err(|_| "pause policy")?)
}

#[tokio::test]
async fn identical_command_and_votes_can_have_opposite_tail_results() -> Result<(), &'static str> {
    let reference = signal(&baseline());
    for (rms, verdict) in [
        (0.0019, "quiet"),
        (0.002_f32.next_down(), "quiet"),
        (0.002, "continued"),
        // Adjacent exact S16 magnitudes straddling the same threshold.
        (65. / 32768., "quiet"),
        (66. / 32768., "continued"),
    ] {
        let mut frames = baseline();
        frames[RETURN..RETURN + 4].fill((rms, 0.9));
        let wave = signal(&frames);
        let end = END * FRAME_SAMPLES;
        assert!(wave.pcm[..end] == reference.pcm[..end]);
        native(&wave, END, verdict).await?;
        assert_eq!(
            timeline(&wave, Intervals::default())?,
            [closed(29, 42, 46), closed(46, 55, 59)]
        );
        assert_eq!(pause(&wave)?, [closed(26, 57, 67)]);
    }
    Ok(())
}

#[tokio::test]
async fn veto_precedes_closure_but_quiet_needs_all_24_frames() -> Result<(), &'static str> {
    let mut frames = baseline();
    frames[RETURN..RETURN + 4].fill((0.002, 0.9));
    native(&signal(&frames[..RETURN + 1]), END, "unknown").await?;
    let pair = signal(&frames[..RETURN + 2]);
    native(&pair, END, "continued").await?;
    assert_eq!(
        pause(&pair)?,
        [Interval {
            start: 26,
            stop: 51,
            closed: false,
            observed: 51
        }]
    );

    frames[RETURN..RETURN + 4].fill((0.0019, 0.9));
    native(&signal(&frames[..TAIL_END - 1]), END, "unknown").await?;
    let full = signal(&frames[..TAIL_END]);
    native(&full, END, "quiet").await?;
    assert_eq!(pause(&full)?, [closed(26, 57, 67)]);
    // The observer alone cannot create a command.
    assert!(
        tokio::time::timeout(Duration::from_secs(5), replay::arm(&full, None, None))
            .await
            .map_err(|_| "stalled no-wake control")?
            .is_none()
    );
    Ok(())
}

#[tokio::test]
async fn no_return_noise_digital_blanks_and_false_votes() -> Result<(), &'static str> {
    for (block, verdict) in [
        (BED, "quiet"),
        ((0.0, 0.0), "unknown"),
        ((0.030, 0.0), "quiet"),
        ((0.002, 0.35), "continued"),
    ] {
        let mut frames = baseline();
        frames[RETURN..RETURN + 4].fill(block);
        let wave = signal(&frames);
        native(&wave, END, verdict).await?;
        assert_eq!(timeline(&wave, Intervals::default())?, [closed(29, 42, 46)]);
        assert_eq!(pause(&wave)?, [closed(26, 44, 54)]);
    }
    // One spurious vote over the unmodified room tone postpones the
    // open observer, but does not suffice to open a fresh interval.
    let mut frames = baseline();
    frames[RETURN].1 = 0.90;
    let wave = signal(&frames);
    native(&wave, END, "quiet").await?;
    assert_eq!(timeline(&wave, Intervals::default())?, [closed(29, 42, 46)]);
    assert_eq!(pause(&wave)?, [closed(26, 54, 64)]);

    // With constant loud noise, two votes in three frames reopen the
    // short observer. The native tail still needs an adjacent pair.
    frames[RETURN..RETURN + 3].fill((0.030, 0.0));
    frames[RETURN].1 = 0.9;
    frames[RETURN + 2].1 = 0.9;
    let wave = signal(&frames);
    native(&wave, END, "quiet").await?;
    assert_eq!(
        timeline(&wave, Intervals::default())?,
        [closed(29, 42, 46), closed(46, 54, 58)]
    );
    assert_eq!(pause(&wave)?, [closed(26, 56, 66)]);
    Ok(())
}

#[tokio::test]
async fn a_loud_return_just_before_or_at_each_quiet_limit() -> Result<(), &'static str> {
    for gap in [5, 6, 7, 8, 13, 14] {
        let mut frames = baseline();
        let at = VOICE_END + gap;
        frames[at..at + 4].fill(HIGH);
        let wave = signal(&frames);
        if gap < 8 {
            native(&wave, at + 4 + 8, "quiet").await?;
        } else {
            native(&wave, END, "continued").await?;
        }
        let short = timeline(&wave, Intervals::default())?;
        if gap < 6 {
            assert_eq!(short, [closed(29, at + 6, at + 10)]);
        } else {
            assert_eq!(short, [closed(29, 42, 46), closed(at - 3, at + 6, at + 10)]);
        }
        if gap < 14 {
            assert_eq!(pause(&wave)?, [closed(26, at + 8, at + 18)]);
        } else {
            assert_eq!(pause(&wave)?, [closed(26, 44, 54), closed(48, 62, 72)]);
        }
    }
    Ok(())
}
