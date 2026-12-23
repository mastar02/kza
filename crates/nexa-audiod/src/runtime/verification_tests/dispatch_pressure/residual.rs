//! CM1032. Independent rooms in successive synthetic replays share one
//! verifier. Closing the first room does not reclaim an in-flight model.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Wave {
    A,
    ContendedB,
    DrainedB,
    OverdueB,
}

struct Pair {
    shadow: SharedShadow<Reply>,
    entered: sync::Receiver<()>,
    release: sync::Sender<()>,
}

impl Pair {
    fn new() -> Self {
        let (started, entered) = sync::channel();
        let (release, wait) = sync::channel();
        Self {
            shadow: SharedShadow::new(Reply::Block(started, wait)),
            entered,
            release,
        }
    }

    async fn wave(&self, wave: Wave) {
        let log = Log::default();
        let _guard = log.listen();
        let (service, gate, stop) = setup();
        let epoch = gate.epoch().unwrap();
        let mut stream = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let arbiter = WakeArbiter::default();
        let clip = selected(&arbiter, epoch);
        let id = clip.id.to_string();
        let delivered = SecondaryDelivery::default();
        let (send, pending) = mpsc::channel(1);
        send.try_send(clip).unwrap();
        let publish = publish_utterances(
            &service,
            &self.shadow,
            pending,
            &delivered,
            gate,
            epoch,
            ROOM,
        );
        tokio::pin!(publish);
        let start = now();
        poll_pending(publish.as_mut()).await;
        if wave != Wave::ContendedB {
            self.entered.recv_timeout(HANG).unwrap();
        }
        time::advance(Duration::from_millis(1799)).await;
        poll_pending(publish.as_mut()).await;
        assert_eq!(counts(&service).await, (0, 0));
        assert_eq!(self.shadow.permit.available_permits(), 0);
        assert!(self.entered.try_recv().is_err());

        match wave {
            Wave::A | Wave::ContendedB => {
                time::advance(Duration::from_millis(2)).await;
                poll_pending(publish.as_mut()).await;
                assert_eq!(now() - start, Duration::from_millis(1801));
                assert_eq!(counts(&service).await, (1, 0));
                assert_eq!(self.shadow.permit.available_permits(), 0);
                // The first worker returns at 3602 ms in both schedules.
                // Keep B open to expose any late call or duplicate publication.
                if wave == Wave::ContendedB {
                    drain(self.release.clone());
                }
            }
            Wave::DrainedB | Wave::OverdueB => {
                if wave == Wave::OverdueB {
                    time::advance(Duration::from_millis(1)).await;
                }
                // Complete B at 1799 or exactly 1800 ms. Poll both at 1802.
                drain(self.release.clone());
                time::advance(start + Duration::from_millis(1802) - now()).await;
            }
        }
        poll_pending(publish.as_mut()).await;
        stop.send_replace(true);
        publish.await;
        if wave == Wave::DrainedB {
            assert_eq!(counts(&service).await, (0, 1));
            assert!(log.fields().iter().all(|e| e.get("wake_dropped").is_none()));
            let delivered = stream.next().now_or_never().unwrap().unwrap().unwrap();
            assert_eq!(delivered.utterance_id, id);
            assert_eq!(delivered.kind(), UtteranceKind::MultiRateWake);
            assert!(delivered.parakeet_shadow_text == MARKER);
        } else {
            assert_eq!(counts(&service).await, (1, 0));
            let cause = if wave == Wave::ContendedB {
                "permit_timeout"
            } else {
                "worker_timeout"
            };
            log.rejected("unavailable_or_timeout", cause);
        }
        assert!(stream.next().now_or_never().is_none());
        assert!(self.entered.try_recv().is_err());
        assert_eq!(
            self.shadow.permit.available_permits(),
            usize::from(wave != Wave::A)
        );
    }

    // As in lab_burst, wait outside the next independent case. Never move
    // the deadline of an already submitted recording.
    async fn drain_a(&self) {
        let permit = self.shadow.permit.acquire();
        tokio::pin!(permit);
        assert!(permit.as_mut().now_or_never().is_none());
        time::advance(Duration::from_millis(1801)).await;
        assert!(permit.as_mut().now_or_never().is_none());
        drain(self.release.clone());
        drop(permit.now_or_never().unwrap().unwrap());
        assert_eq!(self.shadow.permit.available_permits(), 1);
    }
}

#[test]
fn residual_worker_can_consume_the_next_waves_entire_budget() {
    runtime().block_on(async {
        for second in [Wave::ContendedB, Wave::DrainedB, Wave::OverdueB] {
            let pair = Pair::new();
            let start = now();
            pair.wave(Wave::A).await;
            if second != Wave::ContendedB {
                pair.drain_a().await;
            }
            let delay = if second == Wave::ContendedB {
                1801
            } else {
                3602
            };
            assert_eq!(now() - start, Duration::from_millis(delay));
            pair.wave(second).await;
        }
    });
}
