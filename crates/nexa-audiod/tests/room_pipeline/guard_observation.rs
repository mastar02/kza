//! Real room loop and gRPC snapshots. Scores and samples are deterministic.
use super::*;
use nexa_proto::v1::{MicrophoneRoomStatus, WakeCounters};

const PULSE: f32 = -0.001;
const VOICE: f32 = 0.002;
const BELOW: f32 = 0.003;
const CLEAR: f32 = 0.004;

struct Vad;

impl VadEngine for Vad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0];
        Ok(if marker == VOICE || marker == CLEAR {
            0.5
        } else if marker == BELOW {
            0.5_f32.next_down()
        } else {
            0.
        })
    }
}

struct Scores(f32);

impl WakeEngine for Scores {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0];
        Ok(if marker == PULSE {
            0.53
        } else if marker == VOICE || marker == BELOW {
            self.0
        } else if marker == CLEAR {
            0.9
        } else {
            0.
        })
    }
}

fn total(w: &WakeCounters) -> u64 {
    w.guard_normal_frames + w.guard_strict_frames + w.guard_cooldown_frames
}

async fn observe(
    service: &AudioService<Ma1260, Simulation>,
    ready: impl Fn(&MicrophoneRoomStatus, &WakeCounters) -> bool,
) -> WakeCounters {
    loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        if let Some(mic) = snapshot.microphones.first() {
            let w = mic.wake.as_ref().unwrap();
            // Check every poll, including the interval before the next frame.
            assert_eq!(
                w.guard_blocked_frames,
                w.guard_strict_blocked_frames
                    .saturating_add(w.guard_cooldown_blocked_frames)
            );
            assert!(total(w) <= mic.frames_captured);
            assert!(w.guard_strict_blocked_frames <= w.guard_strict_frames);
            assert!(w.guard_cooldown_blocked_frames <= w.guard_cooldown_frames);
            assert!(w.guard_strict_blocked_voice_frames <= w.guard_strict_voice_frames);
            assert!(w.guard_cooldown_blocked_voice_frames <= w.guard_cooldown_voice_frames);
            if ready(mic, w) {
                return *w;
            }
        }
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn primary_veto_is_atomic_before_the_next_frame_and_survives_reconnect() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for (pulses, score) in [(3_u64, 0.42), (9, 0.84)] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let (tx, receiver) = mpsc::channel(64);
            let worker = tokio::spawn(
                RoomPipeline::new(
                    &room("living"),
                    FrameSource(receiver),
                    Vad,
                    Scores(score),
                    0.4,
                )
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(Shadow)),
                    shutdown,
                ),
            );
            frames(&tx, 24, 0.).await;
            for i in 1..=pulses {
                frames(&tx, 1, PULSE).await;
                frames(&tx, if i == pulses { 32 } else { 51 }, 0.).await;
            }
            // The last NoSpeech decision itself still belongs to the old state.
            // No further frame is sent until the current block is observable.
            let normal = 24 + 2 * 52 + 33;
            let strict = (pulses - 3) * 52;
            for (marker, blocked) in [(VOICE, 1), (BELOW, 2)] {
                frames(&tx, 1, marker).await;
                let w = observe(&service, |_, w| w.guard_blocked_frames == blocked).await;
                assert_eq!(w.no_speech, pulses);
                assert_eq!(w.detected, pulses);
                assert_eq!(w.guard_normal_frames, normal);
                assert_eq!(total(&w), normal + strict + blocked);
                assert_eq!(w.guard_normal_voice_frames, 0);
                let expected = if pulses == 3 {
                    (blocked, 0, 1, 0)
                } else {
                    (0, blocked, 0, 1)
                };
                assert_eq!(
                    (
                        w.guard_strict_blocked_frames,
                        w.guard_cooldown_blocked_frames,
                        w.guard_strict_blocked_voice_frames,
                        w.guard_cooldown_blocked_voice_frames,
                    ),
                    expected,
                );
                assert_eq!(w.guard_strict_frames, strict + expected.0);
                assert_eq!(w.guard_cooldown_frames, expected.1);
                assert_eq!(w.guard_strict_voice_frames, expected.2);
                assert_eq!(w.guard_cooldown_voice_frames, expected.3);
            }

            // A valid primary passes in either state. Stop immediately after
            // its detection, before a heartbeat could carry its exposure.
            frames(&tx, 1, CLEAR).await;
            let before = observe(&service, |_, w| w.detected == pulses + 1).await;
            assert_eq!(total(&before), normal + strict + 2);
            tx.send(Err(AudioError::Unavailable)).await.unwrap();
            let closed = observe(&service, |m, _| m.recoveries == 1).await;
            assert_eq!(total(&closed), normal + strict + 3);
            assert_eq!(
                closed.guard_strict_voice_frames + closed.guard_cooldown_voice_frames,
                2
            );
            assert_eq!(closed.guard_blocked_frames, 2);

            // A new session starts Normal and retains all older observations.
            frames(&tx, 1, VOICE).await;
            observe(&service, |_, w| w.detected == pulses + 2).await;
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            let done = observe(&service, |m, w| m.frames_captured == total(w)).await;
            assert_eq!(total(&done), normal + strict + 4);
            assert_eq!(done.guard_normal_frames, normal + 1);
            assert_eq!(done.guard_normal_voice_frames, 1);
            assert_eq!(done.guard_blocked_frames, 2);
            assert_eq!(done.published, 0);
        }
    })
    .await
    .unwrap();
}
