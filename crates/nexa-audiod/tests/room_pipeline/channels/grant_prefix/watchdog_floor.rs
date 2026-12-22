//! HF435. The synthetic wake engine sees only the selected mono channel.
//! The other channel is observed through the existing comparison grant.
use super::*;
use crate::watchdog::{Events, Mic};

struct Observe(mpsc::UnboundedSender<f32>);

impl WakeEngine for Observe {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let score = Detector.wake_score(samples)?;
        self.0.send(nexa_audiod::dsp::frame_rms(samples)).unwrap();
        Ok(score)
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
    let level = match i {
        0 => 24576,
        1..=3 => 4096,
        _ => 0,
    };
    std::array::from_fn(|j| if j % 16 < 8 { level } else { -level })
}

async fn exercise(active: usize, other: bool, outliers: bool, freeze: bool) {
    let (_, service) = services();
    let mut review = subscribe(&service, true).await;
    let (writers, mut sessions) = mpsc::unbounded_channel();
    let (_fail, lost) = mpsc::unbounded_channel();
    let (progress, mut seen) = mpsc::unbounded_channel();
    let (stop, shutdown) = watch::channel(false);
    let events = Arc::new(Events::unmuted());
    let mic = Mic(Source(writers, lost), events.clone());
    let mut config = room("living");
    config.mic_channel = active as u8;
    let worker = tokio::spawn(
        RoomPipeline::new(&config, mic, Detector, Observe(progress), 0.4)
            .with_quiet_context()
            .run(
                service.clone(),
                Arc::new(SharedShadow::new(DisabledShadow)),
                shutdown,
            ),
    );
    let mut writer = sessions.recv().await.unwrap();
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
    for i in 0..150 {
        let mut frame = [0; FRAME_SAMPLES];
        frame[i + 1] = if outliers && i % 75 == 74 { 2 } else { 1 };
        let peer = if other && i >= 135 {
            marker(i - 135)
        } else {
            SILENCE
        };
        stereo(&mut writer, active, &frame, &peer);
        let rms = seen.recv().await.unwrap();
        assert!(rms > 0. && rms < 1. / 32768.);
    }
    let quiet = status().await;
    assert_eq!(quiet.frames_captured, 150);
    assert_eq!(quiet.recoveries, 0);
    assert!(quiet.last_rms > 0. && quiet.last_rms < 1. / 32768.);
    let faults = quiet.signal_faults.unwrap();
    assert_eq!(faults.near_zero, if outliers { 0 } else { 76 });
    assert_eq!((faults.frozen, faults.clipping), (0, 0));
    assert_eq!(quiet.wake.unwrap().detected, 0);
    assert_eq!(events.checks.load(Ordering::Relaxed), 0);
    assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
    assert!(review.next().now_or_never().is_none());

    if freeze {
        // Same low energy, but now bitwise identical. Only a further
        // matching frame after the simulated unmuted read may retire it.
        let mut repeated = [0; FRAME_SAMPLES];
        repeated[151] = 1;
        for _ in 0..75 {
            stereo(&mut writer, active, &repeated, &SILENCE);
            seen.recv().await.unwrap();
        }
        while events.checks.load(Ordering::Relaxed) == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(status().await.signal_faults.unwrap().frozen, 1);
        assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
        stereo(&mut writer, active, &repeated, &SILENCE);
        writer = sessions.recv().await.unwrap();
        assert_eq!(events.reboots.load(Ordering::Relaxed), 1);
    }

    // Replay the peer's exact marker on the selected channel.
    for i in 0..14 {
        stereo(&mut writer, active, &marker(i), &SILENCE);
        seen.recv().await.unwrap();
    }
    let command = review.next().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    let prefix = if freeze { 0 } else { 15 };
    assert_eq!(command.pcm_f32le.len(), (prefix + 14) * FRAME_SAMPLES * 4);
    let expected = (0..14)
        .flat_map(marker)
        .flat_map(|s| (f32::from(s) / 32768.).to_le_bytes());
    assert!(
        command.pcm_f32le[prefix * FRAME_SAMPLES * 4..]
            .iter()
            .copied()
            .eq(expected)
    );
    let stats = command.channels.unwrap();
    assert_eq!(stats.live_channel, Some(active as u32));
    let peer_energy = (24576_u64.pow(2) + 3 * 4096_u64.pow(2)) * FRAME_SAMPLES as u64;
    assert_eq!(
        stats.background_energy[1 - active],
        if other && !freeze { peer_energy } else { 0 }
    );
    let done = status().await;
    assert_eq!(done.frames_captured, if freeze { 240 } else { 164 });
    assert_eq!(done.recoveries, u64::from(freeze));
    let wake = done.wake.unwrap();
    assert_eq!((wake.detected, wake.selected, wake.published), (1, 1, 1));
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(events.checks.load(Ordering::Relaxed), usize::from(freeze));
    assert_eq!(events.reboots.load(Ordering::Relaxed), usize::from(freeze));
    assert!(review.next().now_or_never().is_none());
}

#[tokio::test]
async fn two_lsb_outliers_break_floor_accounting_but_not_wake() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in [0, 1] {
            for other in [false, true] {
                for outliers in [false, true] {
                    exercise(active, other, outliers, false).await;
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_later_true_freeze_still_recovers_and_drops_the_old_prefix() {
    tokio::time::timeout(Duration::from_secs(5), exercise(0, true, true, true))
        .await
        .unwrap();
}
