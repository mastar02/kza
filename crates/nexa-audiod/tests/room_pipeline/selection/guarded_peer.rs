//! A second room has a recent history of wake scores without speech.
//! A filtered wake cannot open a command, yet sustained overlapping voice
//! from that room must still remove room certainty without altering ranking.

use super::*;
use nexa_proto::v1::WakeCounters;

const FLOOR: f32 = 0.002;
const PULSE: f32 = -0.001;
const DELTA: f32 = 0.0001;

struct Scores {
    level: f32,
    score: f32,
}

impl WakeEngine for Scores {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0];
        Ok(if marker == PULSE {
            0.53
        } else if marker == self.level + DELTA {
            self.score
        } else {
            0.
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum Source {
    Nearby,
    Weaker,
    Silent,
    Clear,
    Alone,
}

async fn counters(service: &AudioService<Ma1260, Simulation>, id: &str) -> WakeCounters {
    service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .microphones
        .into_iter()
        .find(|m| m.room_id == id)
        .unwrap()
        .wake
        .unwrap()
}

async fn observe(case: Source, first: usize, finish: usize, post_only: bool) -> (bool, bool) {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let names = ["living", "hall"];
    let levels = match case {
        Source::Silent => [FLOOR, 0.024],
        Source::Weaker => [0.024, 0.060],
        Source::Alone => [0.060, FLOOR],
        _ => [0.060, 0.024],
    };
    let clear = matches!(case, Source::Clear);
    let alone = matches!(case, Source::Alone);
    let scores = [
        if clear { 0.90 } else { 0.72 },
        if alone { 0.0 } else { 0.72 },
    ];
    let workers = [0, 1].map(|i| {
        let (tx, rx) = mpsc::channel(32);
        let worker = RoomPipeline::new(
            &room(names[i]),
            FrameSource(rx),
            Detector,
            Scores {
                level: levels[i],
                score: scores[i],
            },
            0.4,
        )
        .with_arbiter(arbiter.clone());
        (
            tx,
            tokio::spawn(worker.run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown.clone(),
            )),
        )
    });
    let mut count = 0;
    for cycle in 0..=9 {
        for j in 0..2 {
            let n = if cycle == 0 { 12 } else { 26 };
            for (i, (tx, _)) in workers.iter().enumerate() {
                let pulse = i == 0 && cycle > 0 && j == 0;
                if pulse {
                    frames(tx, 1, PULSE).await;
                }
                frames(tx, n - usize::from(pulse), FLOOR).await;
            }
            count += n as u64;
            for name in names {
                wait_for_input(&service, Some(name), count).await;
            }
        }
    }
    let prior = counters(&service, names[0]).await;
    assert_eq!(
        (prior.detected, prior.no_speech, prior.published),
        (9, 9, 0)
    );
    assert!(prior.guard_cooldown_frames > 0);
    let old = counters(&service, names[1]).await;
    assert_eq!(
        (old.detected, old.published, old.guard_blocked_frames),
        (0, 0, 0)
    );
    for i in [first, 1 - first] {
        let tx = &workers[i].0;
        if post_only && i == 0 {
            frames(tx, 2, FLOOR).await;
        } else {
            frames(tx, 2, levels[i]).await;
        }
        frames(tx, 1, levels[i] + DELTA).await;
        frames(tx, 5, levels[i]).await;
        frames(tx, 1, FLOOR).await;
        wait_for_input(&service, Some(names[i]), count + 9).await;
    }
    for i in [finish, 1 - finish] {
        frames(&workers[i].0, 12, FLOOR).await;
        wait_for_input(&service, Some(names[i]), count + 21).await;
    }
    let flags = if alone {
        (false, false)
    } else {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        assert_eq!(clip.room_id, if clear { names[0] } else { names[1] });
        (clip.uncontested_wake, clip.ambiguous_source)
    };
    for (i, (tx, _)) in workers.iter().enumerate() {
        frames(tx, 2, FLOOR).await;
        wait_for_input(&service, Some(names[i]), count + 23).await;
    }
    assert_quiet(&mut stream).await;
    let local = counters(&service, names[0]).await;
    let peer = counters(&service, names[1]).await;
    assert_eq!(local.detected, 9 + u64::from(clear));
    assert_eq!(local.no_speech, 9);
    assert_eq!(local.yielded, 0);
    assert_eq!(local.guard_cooldown_blocked_frames, u64::from(!clear));
    assert_eq!(
        local.guard_cooldown_blocked_voice_frames,
        u64::from(!clear && !matches!(case, Source::Silent))
    );
    assert_eq!(local.published, u64::from(clear));
    assert_eq!(peer.detected, u64::from(!alone));
    assert_eq!(peer.published, u64::from(!alone && !clear));
    assert_eq!(peer.yielded, u64::from(clear));
    stop.send_replace(true);
    for (_, worker) in workers {
        worker.await.unwrap().unwrap();
    }
    flags
}

#[tokio::test]
async fn guarded_peer_witness_removes_certainty_only_for_competing_voice() {
    tokio::time::timeout(Duration::from_secs(30), async {
        for (case, expected) in [
            (Source::Nearby, (false, true)),
            (Source::Weaker, (false, false)),
            (Source::Silent, (true, false)),
            (Source::Clear, (false, false)),
            (Source::Alone, (false, false)),
        ] {
            for first in 0..2 {
                for finish in 0..2 {
                    assert_eq!(
                        observe(case, first, finish, false).await,
                        expected,
                        "{case:?} first={first} finish={finish}"
                    );
                }
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn guarded_peer_post_trigger_voice_still_marks_nearby_peer_ambiguous() {
    tokio::time::timeout(Duration::from_secs(20), async {
        for first in 0..2 {
            for finish in 0..2 {
                assert_eq!(
                    observe(Source::Nearby, first, finish, true).await,
                    (false, true),
                    "post_only first={first} finish={finish}"
                );
            }
        }
    })
    .await
    .unwrap();
}

struct StrictOrSecondary {
    level: f32,
    primary_score: f32,
    secondary_score: f32,
    frame: usize,
    wake_at: Option<usize>,
    secondary_at: Option<usize>,
}

impl WakeEngine for StrictOrSecondary {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.frame;
        self.frame += 1;
        let marker = samples[0];
        Ok(if marker == PULSE {
            0.53
        } else if marker == self.level + DELTA || self.wake_at == Some(i) {
            self.primary_score
        } else {
            0.
        })
    }

    fn additional_score(&self) -> Option<f32> {
        // self.frame was incremented inside wake_score for the current frame.
        (self.secondary_score > 0.).then_some(if self.secondary_at == Some(self.frame - 1) {
            self.secondary_score
        } else {
            0.
        })
    }
}

struct VerifiedShadow;

impl ShadowStt for VerifiedShadow {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        Ok("nexa prende la luz".into())
    }
}

type Worker = (
    mpsc::Sender<Result<f32, AudioError>>,
    tokio::task::JoinHandle<Result<(), nexa_audiod::capture_seal::CaptureError>>,
);

async fn warm_guard(
    service: &AudioService<Ma1260, Simulation>,
    workers: &[Worker],
    names: &[&str],
    pulses: usize,
) -> u64 {
    let mut count = 0;
    for cycle in 0..=pulses {
        for j in 0..2 {
            let n = if cycle == 0 { 12 } else { 26 };
            let half = if n == 26 { 13 } else { n };
            let mut sent = 0;
            while sent < n {
                let take = half.min(n - sent);
                for (i, (tx, _)) in workers.iter().enumerate() {
                    let pulse = i == 0 && cycle > 0 && j == 0 && sent == 0;
                    if pulse {
                        frames(tx, 1, PULSE).await;
                    }
                    frames(tx, take - usize::from(pulse), FLOOR).await;
                }
                sent += take;
                count += take as u64;
                for name in names {
                    wait_for_input(service, Some(name), count).await;
                }
            }
        }
    }
    count
}

async fn age_out_activity(
    service: &AudioService<Ma1260, Simulation>,
    workers: &[Worker],
    names: &[&str],
    mut count: u64,
) -> u64 {
    // Advance wall time by 2.4 s (> nominal = 2.0 s) while keeping every
    // inter-frame gap at 600 ms (<< FRAME_TIMEOUT = 2.0 s) so process_frames
    // never disconnects or resets AmbientGuard.
    for _ in 0..4 {
        tokio::time::sleep(Duration::from_millis(600)).await;
        for (tx, _) in workers {
            frames(tx, 1, FLOOR).await;
        }
        count += 1;
        for name in names {
            wait_for_input(service, Some(name), count).await;
        }
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    // Flush the 24-frame lookback with fresh quiet frames at the post-aging timestamp
    // so `buffered` (< 20 ms) stays well below `nominal` (2.0 s).
    for _ in 0..2 {
        for (tx, _) in workers {
            frames(tx, 12, FLOOR).await;
        }
        count += 12;
        for name in names {
            wait_for_input(service, Some(name), count).await;
        }
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    count
}

#[tokio::test]
async fn guarded_peer_witness_also_works_in_strict_mode() {
    tokio::time::timeout(Duration::from_secs(20), async {
        for (case, expected) in [
            (Source::Nearby, (false, true)),
            (Source::Silent, (true, false)),
        ] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let arbiter = WakeArbiter::default();
            let names = ["living", "hall"];
            let levels = match case {
                Source::Silent => [FLOOR, 0.024],
                _ => [0.060, 0.024],
            };
            let workers = [0, 1].map(|i| {
                let (tx, rx) = mpsc::channel(32);
                let worker = RoomPipeline::new(
                    &room(names[i]),
                    FrameSource(rx),
                    Detector,
                    StrictOrSecondary {
                        level: levels[i],
                        primary_score: if i == 0 { 0.43 } else { 0.72 },
                        secondary_score: 0.,
                        frame: 0,
                        wake_at: None,
                        secondary_at: None,
                    },
                    0.4,
                )
                .with_arbiter(arbiter.clone());
                (
                    tx,
                    tokio::spawn(worker.run(
                        service.clone(),
                        Arc::new(SharedShadow::new(SilentShadowStub)),
                        shutdown.clone(),
                    )),
                )
            });
            let count = warm_guard(&service, &workers, &names, 3).await;
            let prior = counters(&service, names[0]).await;
            assert_eq!(
                (prior.detected, prior.no_speech, prior.published),
                (3, 3, 0)
            );
            assert!(prior.guard_strict_frames > 0);
            for (i, (tx, _)) in workers.iter().enumerate() {
                frames(tx, 2, levels[i]).await;
                frames(tx, 1, levels[i] + DELTA).await;
                frames(tx, 5, levels[i]).await;
                frames(tx, 1, FLOOR).await;
                wait_for_input(&service, Some(names[i]), count + 9).await;
            }
            for (i, (tx, _)) in workers.iter().enumerate() {
                frames(tx, 12, FLOOR).await;
                wait_for_input(&service, Some(names[i]), count + 21).await;
            }
            let clip = stream.next().await.unwrap().unwrap();
            assert_eq!(clip.room_id, "hall");
            assert_eq!((clip.uncontested_wake, clip.ambiguous_source), expected);
            let local = counters(&service, names[0]).await;
            assert_eq!(local.guard_strict_blocked_frames, 1);
            assert_eq!(
                local.guard_strict_blocked_voice_frames,
                u64::from(!matches!(case, Source::Silent))
            );
            stop.send_replace(true);
            for (_, w) in workers {
                w.await.unwrap().unwrap();
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn same_room_multi_rate_wake_rescues_command_after_guarded_primary() {
    tokio::time::timeout(Duration::from_secs(30), async {
        for (pulses, primary_score) in [(3, 0.43), (9, 0.60)] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let arbiter = WakeArbiter::default();
            // Warmup frame count = 12*2 + pulses*26*2; age_out_activity adds 28 frames.
            let warm = 24 + pulses * 52;
            let base = warm + 28;
            let (tx, rx) = mpsc::channel(64);
            let worker = RoomPipeline::new(
                &room("escritorio"),
                FrameSource(rx),
                Detector,
                StrictOrSecondary {
                    level: 0.060,
                    primary_score,
                    secondary_score: 0.90,
                    frame: 0,
                    wake_at: Some(base + 8),
                    secondary_at: Some(base + 9),
                },
                0.4,
            )
            .with_arbiter(arbiter);
            let handle = tokio::spawn(worker.run(
                service.clone(),
                Arc::new(SharedShadow::new(VerifiedShadow)),
                shutdown,
            ));
            let workers = [(tx, handle)];
            let count = warm_guard(&service, &workers, &["escritorio"], pulses).await;
            assert_eq!(count as usize, warm);
            let count = age_out_activity(&service, &workers, &["escritorio"], count).await;
            assert_eq!(count as usize, base);
            let before = counters(&service, "escritorio").await;
            assert_eq!(
                (before.detected, before.no_speech),
                (pulses as u64, pulses as u64)
            );
            if pulses == 3 {
                assert!(before.guard_strict_frames > 0);
            } else {
                assert!(before.guard_cooldown_frames > 0);
            }
            // The 24-frame preroll holds fresh quiet FLOOR frames. Drive voiced speech
            // so at base+18 (after delay=9) preroll holds 6 FLOOR + 18 voiced frames.
            let tx = &workers[0].0;
            frames(tx, 10, 0.060).await;
            wait_for_input(&service, Some("escritorio"), count + 10).await;
            frames(tx, 14, 0.060).await;
            wait_for_input(&service, Some("escritorio"), count + 24).await;
            frames(tx, 14, FLOOR).await;
            wait_for_input(&service, Some("escritorio"), count + 38).await;
            let clip = stream.next().await.unwrap().unwrap();
            assert_eq!(clip.room_id, "escritorio");
            assert_eq!(clip.kind(), UtteranceKind::MultiRateWake);
            assert!(clip.uncontested_wake && !clip.ambiguous_source);
            let c = counters(&service, "escritorio").await;
            if pulses == 3 {
                assert_eq!(c.guard_strict_blocked_voice_frames, 1);
            } else {
                assert_eq!(c.guard_cooldown_blocked_voice_frames, 1);
            }
            stop.send_replace(true);
            for (_, w) in workers {
                w.await.unwrap().unwrap();
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn other_room_guarded_voice_cancels_in_flight_multi_rate_wake_but_silent_pulse_does_not() {
    tokio::time::timeout(Duration::from_secs(30), async {
        for voiced_peer in [true, false] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let arbiter = WakeArbiter::default();
            let names = ["living", "escritorio"];
            let warm = 24 + 9 * 52;
            let base = warm + 28;
            let peer_level = if voiced_peer { 0.060 } else { FLOOR };
            let workers = [0, 1].map(|i| {
                let (tx, rx) = mpsc::channel(64);
                let worker = RoomPipeline::new(
                    &room(names[i]),
                    FrameSource(rx),
                    Detector,
                    StrictOrSecondary {
                        level: if i == 0 { peer_level } else { 0.060 },
                        primary_score: if i == 0 { 0.72 } else { 0. },
                        secondary_score: if i == 1 { 0.90 } else { 0. },
                        frame: 0,
                        wake_at: None,
                        secondary_at: (i == 1).then_some(base + 9),
                    },
                    0.4,
                )
                .with_arbiter(arbiter.clone());
                (
                    tx,
                    tokio::spawn(worker.run(
                        service.clone(),
                        Arc::new(SharedShadow::new(VerifiedShadow)),
                        shutdown.clone(),
                    )),
                )
            });
            let count = warm_guard(&service, &workers, &names, 9).await;
            assert_eq!(count as usize, warm);
            let count = age_out_activity(&service, &workers, &names, count).await;
            assert_eq!(count as usize, base);
            assert!(counters(&service, "living").await.guard_cooldown_frames > 0);
            // Open escritorio's MultiRateWake (provisional opens at base+18 and is
            // actively listening at base+23 = count+24).
            frames(&workers[1].0, 10, 0.060).await;
            wait_for_input(&service, Some("escritorio"), count + 10).await;
            frames(&workers[1].0, 14, 0.060).await;
            wait_for_input(&service, Some("escritorio"), count + 24).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            // Living (in Cooldown, 0.72 < 0.85) now fires a blocked wake while
            // escritorio is still listening.
            frames(&workers[0].0, 2, peer_level).await;
            frames(&workers[0].0, 1, peer_level + DELTA).await;
            frames(&workers[0].0, 3, peer_level).await;
            wait_for_input(&service, Some("living"), count + 6).await;
            tokio::time::sleep(Duration::from_millis(20)).await;
            // Finish escritorio's endpoint.
            frames(&workers[1].0, 14, FLOOR).await;
            wait_for_input(&service, Some("escritorio"), count + 38).await;
            if voiced_peer {
                assert_quiet(&mut stream).await;
                assert_eq!(counters(&service, "escritorio").await.published, 0);
                assert_eq!(
                    counters(&service, "living")
                        .await
                        .guard_cooldown_blocked_voice_frames,
                    1
                );
            } else {
                let clip = stream.next().await.unwrap().unwrap();
                assert_eq!(clip.room_id, "escritorio");
                assert_eq!(clip.kind(), UtteranceKind::MultiRateWake);
                let living = counters(&service, "living").await;
                assert_eq!(living.guard_cooldown_blocked_frames, 1);
                assert_eq!(living.guard_cooldown_blocked_voice_frames, 0);
            }
            stop.send_replace(true);
            for (_, w) in workers {
                w.await.unwrap().unwrap();
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn guarded_voice_followed_by_silence_leaves_later_peer_command_uncontested() {
    tokio::time::timeout(Duration::from_secs(20), async {
        let (_, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let arbiter = WakeArbiter::default();
        let names = ["living", "hall"];
        let workers = [0, 1].map(|i| {
            let (tx, rx) = mpsc::channel(64);
            let worker = RoomPipeline::new(
                &room(names[i]),
                FrameSource(rx),
                Detector,
                Scores {
                    level: 0.060,
                    score: 0.72,
                },
                0.4,
            )
            .with_arbiter(arbiter.clone());
            (
                tx,
                tokio::spawn(worker.run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                )),
            )
        });
        let count = warm_guard(&service, &workers, &names, 9).await;
        // Short voiced blocked wake in living, then 10 quiet frames to close the witness.
        frames(&workers[0].0, 2, 0.060).await;
        frames(&workers[0].0, 1, 0.060 + DELTA).await;
        frames(&workers[0].0, 2, 0.060).await;
        frames(&workers[0].0, 10, FLOOR).await;
        wait_for_input(&service, Some("living"), count + 15).await;
        // Wait past OVERLAP_WINDOW (1.5 s) while still inside MAX_CAPTURE (5 s).
        tokio::time::sleep(Duration::from_millis(1_650)).await;
        frames(&workers[1].0, 2, 0.060).await;
        frames(&workers[1].0, 1, 0.060 + DELTA).await;
        frames(&workers[1].0, 5, 0.060).await;
        frames(&workers[1].0, 12, FLOOR).await;
        wait_for_input(&service, Some("hall"), count + 20).await;
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.room_id, "hall");
        assert!(clip.uncontested_wake && !clip.ambiguous_source);
        stop.send_replace(true);
        for (_, w) in workers {
            w.await.unwrap().unwrap();
        }
    })
    .await
    .unwrap();
}
