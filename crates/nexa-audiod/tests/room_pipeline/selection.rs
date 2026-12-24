//! Two synthetic capture streams with independent gains and a known source.

use super::*;
use nexa_audiod::arbiter::WakeArbiter;

#[path = "selection/floor_history.rs"]
mod floor_history;
#[path = "selection/guarded_peer.rs"]
mod guarded_peer;
#[path = "selection/rebound.rs"]
mod rebound;

// Drive the same detection regardless of gain, with enough quiet frames to
// measure each channel's own floor. Detector's VAD marks positive levels
// above 0.01 as speech. A negative pulse models an unvoiced impact.
#[derive(Default)]
struct FixedWake(usize);

impl WakeEngine for FixedWake {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        self.0 += 1;
        Ok(if self.0 == 17 { 0.72 } else { 0.0 })
    }
}

async fn select_room(
    gains: [f32; 2],
    impact: Option<(usize, usize, f32)>,
    trigger_first: usize,
    finish_first: usize,
    tied: bool,
) -> bool {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let names = if trigger_first == 0 {
        ["living", "hall"]
    } else {
        ["hall", "living"]
    };
    let workers = names.map(|id| {
        let (tx, rx) = mpsc::channel(32);
        let worker = RoomPipeline::new(
            &room(id),
            FrameSource(rx),
            Detector,
            FixedWake::default(),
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
    for i in [trigger_first, 1 - trigger_first] {
        let tx = &workers[i].0;
        frames(tx, 16, 0.002 * gains[i]).await;
        // Equal background before gain, sustained voice 30x and 12x above
        // it. Only the more distant microphone also catches an impact.
        let mut levels = [if tied { 0.06 } else { [0.060, 0.024][i] }; 6];
        if i == 1
            && let Some((offset, n, value)) = impact
        {
            levels[offset..offset + n].fill(value);
        }
        for level in levels {
            frames(tx, 1, level * gains[i]).await;
        }
        frames(tx, 1, 0.002 * gains[i]).await;
        wait_for_input(&service, Some(names[i]), 23).await;
    }
    for i in [finish_first, 1 - finish_first] {
        frames(&workers[i].0, 10, 0.002 * gains[i]).await;
        wait_for_input(&service, Some(names[i]), 33).await;
    }
    let clip = stream.next().await.unwrap().unwrap();
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(!clip.uncontested_wake && clip.follow_up_of.is_empty());
    assert_eq!(clip.ambiguous_source, tied);
    if tied {
        // No ambient subscriber. Speech without another wake after a tie
        // must not be promoted to an implicit local continuation.
        for (tx, _) in &workers {
            frames(tx, 8, 0.05).await;
            frames(tx, 16, 0.002).await;
        }
        for room in names {
            wait_for_input(&service, Some(room), 57).await;
        }
        assert_quiet(&mut stream).await;
    }
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mut selected = 0;
    for mic in snapshot.microphones {
        let wake = mic.wake.unwrap();
        assert_eq!(wake.detected, 1);
        selected += wake.selected;
    }
    assert_eq!(selected, 1);
    stop.send_replace(true);
    for (_, h) in workers {
        h.await.unwrap().unwrap();
    }
    clip.room_id == names[0]
}

#[tokio::test]
async fn an_ambiguous_winner_never_opens_an_acoustic_continuation() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for first in 0..2 {
            for finish in 0..2 {
                select_room([1., 1.], None, first, finish, true).await;
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn sustained_speech_beats_a_transient_across_gains_and_endpoint_orders() {
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut correct = 0;
        let mut count = 0;
        let mut first_error = None;
        for gains in [[1., 1.], [0.5, 2.], [2., 0.5]] {
            for impact in [
                None,
                Some((0, 1, 0.28)),
                Some((2, 1, 0.28)),
                Some((3, 1, -0.28)),
                Some((1, 2, 0.28)),
            ] {
                for trigger_first in 0..2 {
                    for finish_first in 0..2 {
                        count += 1;
                        if select_room(gains, impact, trigger_first, finish_first, false).await {
                            correct += 1;
                        } else {
                            first_error.get_or_insert((gains, impact, trigger_first, finish_first));
                        }
                    }
                }
            }
        }
        assert_eq!(
            correct, count,
            "selected clearer speech {correct}/{count}, first error {first_error:?}"
        );
    })
    .await
    .unwrap();
}

// AR17 uses the accelerated source only to check the subscriber path. The
// timing boundaries and the order of the two terminal calls are exercised
// with controlled clocks in arbiter::tests::closing_frame::ar17.
#[tokio::test]
async fn ar17_a_rejected_sustained_leader_never_upgrades_the_transient_to_an_ordinary_command() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for first in [0, 1] {
            let (_, service) = services();
            let (stop, shutdown) = watch::channel(false);
            let mut stream = service
                .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
                .await
                .unwrap()
                .into_inner();
            let arb = WakeArbiter::default();
            let rooms = ["hall", "living"];
            let workers = rooms.map(|id| {
                let (tx, rx) = mpsc::channel(16);
                let pipe = RoomPipeline::new(
                    &room(id),
                    FrameSource(rx),
                    Detector,
                    FixedWake::default(),
                    0.4,
                )
                .with_arbiter(arb.clone());
                let h = tokio::spawn(pipe.run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                ));
                (tx, h)
            });
            // W0 is frame 17. Keep the bursts smaller than the capture ring.
            for begin in (1..=79).step_by(10) {
                let end = (begin + 9).min(79);
                for i in [0, 1] {
                    for n in begin..=end {
                        let sample = match (i, n) {
                            (_, 1..=16) => 0.002,
                            (0, _) => 0.12,
                            (1, 23) => -0.26,
                            (1, 73..) => 0.002,
                            _ => 0.06,
                        };
                        frames(&workers[i].0, 1, sample).await;
                    }
                    wait_for_input(&service, Some(rooms[i]), end).await;
                }
            }
            // Frame 80 is the cap. Frame 81 proves the preceding frame was
            // consumed before allowing the other microphone to finish.
            for i in [first, 1 - first] {
                frames(&workers[i].0, 1, [0.12, 0.002][i]).await;
                frames(&workers[i].0, 1, 0.002).await;
                wait_for_input(&service, Some(rooms[i]), 81).await;
            }
            frames(&workers[1].0, 3, 0.002).await;
            wait_for_input(&service, Some(rooms[1]), 84).await;
            let clip = stream.next().await.unwrap().unwrap();
            assert_eq!(
                clip.kind(),
                UtteranceKind::RecoveredCommand,
                "first={first}"
            );
            assert_eq!(clip.room_id, "living");
            assert!(
                !clip.uncontested_wake && clip.ambiguous_source && clip.follow_up_of.is_empty()
            );
            let snapshot = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(snapshot.microphones.len(), 2);
            for mic in snapshot.microphones {
                let w = mic.wake.unwrap();
                let selected = u64::from(mic.room_id == "living");
                assert_eq!((w.detected, w.dropped, w.incomplete), (1, 0, 1 - selected));
                assert_eq!(
                    (w.selected, w.recovered, w.published),
                    (selected, selected, selected)
                );
            }
            stop.send_replace(true);
            for (_, worker) in workers {
                worker.await.unwrap().unwrap();
            }
            assert_quiet(&mut stream).await;
        }
    })
    .await
    .unwrap();
}
