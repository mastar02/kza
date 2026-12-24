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
