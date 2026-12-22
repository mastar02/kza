//! Synthetic S16 twins. Compare the input conversion only, never a model score.
use super::*;
use nexa_audiod::dsp::frame_rms;

pub(super) fn tone(shifted: bool) -> [f32; FRAME_SAMPLES] {
    // One period of a 1 kHz sine rounded to S16 at 16 kHz. Move the
    // marker between two exact zeros within the first period only.
    const PERIOD: [i16; 16] = [
        0, 24, 45, 59, 64, 59, 45, 24, 0, -24, -45, -59, -64, -59, -45, -24,
    ];
    std::array::from_fn(|j| {
        let value = if j == 8 * usize::from(shifted) {
            1
        } else {
            PERIOD[j % PERIOD.len()]
        };
        f32::from(value) / 32_768.
    })
}

// Emulate only the clamp, scaling and truncation of fresh samples in
// OpenWakeWord::wake_score. Block equality includes the 480 samples
// carried into the next input within a continuous session. This double
// cannot detect adapter drift or establish equal ONNX features or scores,
// especially after recovery resets the overlap and detector history.
fn mel_sample(sample: f32) -> u32 {
    (sample.clamp(-1., 1.) * 32_767.).trunc().to_bits()
}

#[test]
fn moving_one_lsb_preserves_rms_and_the_mel_input() {
    let fixed = tone(false);
    let moved = tone(true);
    assert_eq!(
        fixed.iter().zip(moved).filter(|(a, b)| **a != *b).count(),
        2
    );
    for (a, b) in fixed.into_iter().zip(moved) {
        assert_eq!(mel_sample(a), mel_sample(b));
    }
    let lsb = 1. / 32_768.;
    assert_eq!([fixed[0], fixed[8], moved[0], moved[8]], [lsb, 0., 0., lsb]);
    let rms = frame_rms(&fixed);
    assert_eq!(rms.to_bits(), frame_rms(&moved).to_bits());
    assert!(rms > lsb && rms <= 0.004);
    assert_ne!(mel_sample(2. * lsb), mel_sample(lsb));
}

// Observe raw inputs at the actual inference boundary. The wake and VAD
// doubles both return zero, so a busy turn cannot defer the preflight.
struct Trace {
    moving: bool,
    runs: Arc<Mutex<Vec<usize>>>,
}

impl WakeEngine for Trace {
    fn reset(&mut self) {
        self.runs.lock().unwrap().push(0);
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let mut runs = self.runs.lock().unwrap();
        let index = runs.last_mut().unwrap();
        assert!(samples == tone(self.moving && *index % 2 == 1));
        *index += 1;
        Ok(0.)
    }
}

async fn exercise(moving: bool) {
    let runs = Arc::new(Mutex::new(Vec::new()));
    let rig = Rig::start(
        Simulation,
        Trace {
            moving,
            runs: runs.clone(),
        },
    );
    let events = Arc::clone(&rig.events);
    let mut sent = 0;
    // (total frames, cumulative frozen frames for the fixed block). The
    // preflight at frame 75 cannot cause a reboot until another match.
    for (through, fixed_faults) in [
        (74, 0usize),
        (75, 1),
        (76, 2),
        (150, 2),
        (151, 3),
        (152, 4),
        (160, 4),
    ] {
        for i in sent..through {
            rig.send(Wave::TwinTone(moving && i % 2 == 1), 1).await;
        }
        sent = through;
        wait_for_frames(&rig.service, through).await;
        let status = rig.status().await;
        let faults = if moving { 0 } else { fixed_faults };
        assert_eq!(status.frames_captured, through);
        assert_eq!(
            status.signal_faults.unwrap().frozen,
            faults as u64,
            "frame {through}"
        );

        // Wait for the simulated pin reply and, on confirmation, the reboot
        // and next owner. Never enqueue audio into a retiring session.
        let checks = faults.div_ceil(2);
        let reboots = faults / 2;
        while events.checks.load(Ordering::Relaxed) < checks
            || events.reboots.load(Ordering::Relaxed) < reboots
            || events.starts.load(Ordering::Relaxed) < reboots + 1
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(events.checks.load(Ordering::Relaxed), checks);
        assert_eq!(events.reboots.load(Ordering::Relaxed), reboots);
        assert_eq!(events.starts.load(Ordering::Relaxed), reboots + 1);
    }
    let status = rig.status().await;
    let recoveries = if moving { 0 } else { 2 };
    assert_eq!(status.recoveries, recoveries);
    assert_eq!(status.wake.unwrap().detected, 0);
    let faults = status.signal_faults.unwrap();
    assert_eq!(faults.clipping, 0);
    assert_eq!(faults.near_zero, 0);
    assert!(
        rig.health()
            .await
            .contains(&format!("capture_repeated_runs={recoveries};"))
    );
    rig.stop().await;
    // Both workers have joined. Include any late checks or attempts, even
    // a rejected attempt that would not increment the reboot count.
    let reboots = recoveries as usize;
    assert_eq!(events.checks.load(Ordering::Relaxed), reboots);
    assert_eq!(events.attempts.lock().unwrap().len(), reboots);
    assert_eq!(events.reboots.load(Ordering::Relaxed), reboots);
    assert_eq!(events.starts.load(Ordering::Relaxed), reboots + 1);
    assert_eq!(events.stops.load(Ordering::Relaxed), reboots + 1);
    // The confirming frame counts for capture health but leaves the old
    // session before inference. A new session resets the model clock.
    let expected: &[usize] = if moving { &[160] } else { &[75, 75, 8] };
    assert_eq!(*runs.lock().unwrap(), expected);
}

#[tokio::test(start_paused = true)]
async fn matching_quantized_blocks_can_have_different_capture_continuity() {
    tokio::time::timeout(Duration::from_secs(10), async {
        exercise(false).await;
        exercise(true).await;
    })
    .await
    .unwrap();
}
