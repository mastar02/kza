//! HF435. The synthetic wake engine sees only the selected mono channel.
//! The other channel is observed through the existing comparison grant.
use super::*;
use crate::watchdog::{Events, Mic};

struct Observe {
    seen: mpsc::UnboundedSender<Option<f32>>,
    calls: usize,
    resume: std::sync::mpsc::Receiver<()>,
}

impl WakeEngine for Observe {
    fn reset(&mut self) {
        self.seen.send(None).unwrap();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.calls += 1;
        self.seen
            .send(Some(nexa_audiod::dsp::frame_rms(samples)))
            .unwrap();
        // RoomPipeline joins each blocking inference before reading another
        // frame. Hold the next score until the first 150 decisions are visible.
        if self.calls == 151 {
            self.resume.recv().unwrap();
        }
        Detector.wake_score(samples)
    }
}

type Block = [i16; FRAME_SAMPLES];
const SILENCE: Block = [0; FRAME_SAMPLES];

fn stereo(writer: &mut CaptureProducer, active: usize, mono: &Block, peer: &Block) {
    let raw: Vec<_> = mono
        .iter()
        .zip(peer)
        .flat_map(|(&sample, &peer)| {
            if active == 0 {
                [sample, peer]
            } else {
                [peer, sample]
            }
        })
        .collect();
    let samples: Vec<_> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from(pair[active]) / 32768.)
        .collect();
    let grant = writer.comparison_generation().unwrap();
    writer
        .try_push_stereo(&samples, &raw, active, Some(grant))
        .unwrap();
}

// A zero-mean synthetic marker for Detector, not evidence of speech.
fn marker(i: usize) -> Block {
    tone(match i {
        0 => 24576,
        1..=3 => 4096,
        _ => 0,
    })
}

fn tone(level: i16) -> Block {
    std::array::from_fn(|j| if j % 16 < 8 { level } else { -level })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BeforeWake {
    Moving,
    ChangedAfterCheck,
    Confirmed,
}

async fn exercise(active: usize, other: bool, outliers: bool, before: BeforeWake) {
    let freeze = before != BeforeWake::Moving;
    let restarted = before == BeforeWake::Confirmed;
    let (_, service) = services();
    let mut review = subscribe(&service, true).await;
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (_fail, lost) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (release, resume) = std::sync::mpsc::channel();
    let wake = Observe {
        seen: progress,
        calls: 0,
        resume,
    };
    let (stop, shutdown) = watch::channel(false);
    let events = Arc::new(Events::unmuted());
    let mic = Mic(Source(writers, lost), events.clone());
    let mut config = room("living");
    config.mic_channel = active as u8;
    let worker = tokio::spawn(
        RoomPipeline::new(&config, mic, Detector, wake, 0.4)
            .with_quiet_context()
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(DisabledShadow)),
                shutdown,
            ),
    );
    let mut writer = sessions.recv().await.unwrap();
    assert_eq!(seen.recv().await, Some(None));
    let status = || async {
        service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones
            .remove(0)
    };

    // Twelve seconds. Identical except for one sample in frames 75 and 150.
    // A moving nonzero sample prevents exact repetition at any short lag.
    let mut prefix = Vec::new();
    for i in 0..150 {
        let mut frame = [0; FRAME_SAMPLES];
        frame[i + 1] = if outliers && i % 75 == 74 { 2 } else { 1 };
        let peer = if other && i >= 135 {
            marker(i - 135)
        } else {
            SILENCE
        };
        if i >= 135 && !freeze {
            prefix.extend(frame);
        }
        stereo(&mut writer, active, &frame, &peer);
        let rms = seen.recv().await.unwrap().unwrap();
        assert!(rms > 0. && rms < 1. / 32768.);
    }
    let quiet = status().await;
    assert_eq!(quiet.frames_captured, 150);
    assert_eq!(quiet.recoveries, 0);
    assert!(quiet.last_rms > 0. && quiet.last_rms < 1. / 32768.);
    let faults = quiet.signal_faults.unwrap();
    assert_eq!(faults.near_zero, if outliers { 0 } else { 76 });
    assert_eq!((faults.frozen, faults.clipping), (0, 0));
    let mut repeated = SILENCE;
    repeated[151] = 1;
    let during_voice = if other { tone(8192) } else { SILENCE };
    if freeze {
        stereo(&mut writer, active, &repeated, &SILENCE);
    } else {
        stereo(&mut writer, active, &marker(0), &during_voice);
    }
    seen.recv().await.unwrap().unwrap();
    // capture() publishes the previous guard observation with this heartbeat.
    let boundary = status().await;
    assert_eq!(boundary.frames_captured, 151);
    let guard = boundary.wake.unwrap();
    assert_eq!(guard.guard_normal_frames, 150);
    assert_eq!(
        (
            guard.guard_normal_voice_frames,
            guard.detected,
            guard.published
        ),
        (0, 0, 0)
    );
    assert_eq!(events.checks.load(Ordering::Relaxed), 0);
    assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
    assert!(review.next().now_or_never().is_none());
    release.send(()).unwrap();

    if freeze {
        // Same low energy, but now bitwise identical. Only a further
        // matching frame after the simulated unmuted read may retire it.
        // Keep a distinct, varying peer signal in the last 15 possible
        // pre-roll frames up to and including the confirming frame. The
        // selected mono must stay identical throughout the entire freeze.
        let peer = |i: i16| if i >= 60 { tone(12000 + i) } else { SILENCE };
        for i in 1..75 {
            stereo(&mut writer, active, &repeated, &peer(i));
            seen.recv().await.unwrap().unwrap();
        }
        while events.checks.load(Ordering::Relaxed) == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(status().await.signal_faults.unwrap().frozen, 1);
        assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
        if restarted {
            stereo(&mut writer, active, &repeated, &peer(75));
            writer = sessions.recv().await.unwrap();
            // The confirmation can retire capture before inference, or after
            // it if the simulated probe completes at the next read boundary.
            if seen.recv().await.unwrap().is_some() {
                assert_eq!(seen.recv().await, Some(None));
            }
            assert_eq!(events.reboots.load(Ordering::Relaxed), 1);
        } else {
            // The 76th frame changes. The live mono session must retain
            // the exact 15-frame suffix and all its peer contributions.
            prefix.extend(repeated.repeat(15));
        }
    }

    // Only in the moving case was 151 already the first marker frame.
    for i in usize::from(!freeze)..14 {
        let peer = if i < 4 { &during_voice } else { &SILENCE };
        stereo(&mut writer, active, &marker(i), peer);
        seen.recv().await.unwrap().unwrap();
    }
    let command = review.next().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    assert_eq!(
        command.pcm_f32le.len(),
        (if restarted { 14 } else { 29 }) * FRAME_SAMPLES * 4
    );
    let expected = prefix
        .into_iter()
        .chain((0..14).flat_map(marker))
        .flat_map(|s| (f32::from(s) / 32768.).to_le_bytes());
    assert!(command.pcm_f32le.iter().copied().eq(expected));
    let stats = command.channels.unwrap();
    assert_eq!(stats.live_channel, Some(active as u32));
    assert_eq!(stats.voice_frames, 4);
    let voice_energy = if other {
        4 * 8192_u64.pow(2) * FRAME_SAMPLES as u64
    } else {
        0
    };
    assert_eq!(stats.voice_energy[1 - active], voice_energy);
    let background = match before {
        BeforeWake::Moving if other => 24576_u64.pow(2) + 3 * 4096_u64.pow(2),
        BeforeWake::ChangedAfterCheck => (12060_u64..12075).map(|x| x.pow(2)).sum(),
        _ => 0,
    } * FRAME_SAMPLES as u64;
    assert_eq!(stats.background_energy[1 - active], background);
    assert_eq!(stats.energy[1 - active], voice_energy + background);
    let done = status().await;
    assert_eq!(
        done.frames_captured,
        150 + 75 * u64::from(freeze) + u64::from(restarted) + 14
    );
    assert_eq!(done.recoveries, u64::from(restarted));
    let wake = done.wake.unwrap();
    assert_eq!((wake.detected, wake.selected, wake.published), (1, 1, 1));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(events.checks.load(Ordering::Relaxed), usize::from(freeze));
    assert_eq!(
        events.reboots.load(Ordering::Relaxed),
        usize::from(restarted)
    );
    assert!(review.next().now_or_never().is_none());
}

#[tokio::test]
async fn two_lsb_outliers_break_floor_accounting_but_not_wake() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in [0, 1] {
            for other in [false, true] {
                for outliers in [false, true] {
                    exercise(active, other, outliers, BeforeWake::Moving).await;
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_later_true_freeze_still_recovers_and_drops_the_old_prefix() {
    tokio::time::timeout(
        Duration::from_secs(5),
        exercise(0, true, true, BeforeWake::Confirmed),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn a_changed_confirmation_retains_the_same_peer_signal_in_the_prefix() {
    tokio::time::timeout(
        Duration::from_secs(5),
        exercise(0, true, true, BeforeWake::ChangedAfterCheck),
    )
    .await
    .unwrap();
}
