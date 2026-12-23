//! A secondary selected in one room can lose its publication when another
//! room crosses the primary threshold, even if that peer never finds speech.
//! Only the pulse and its ordering vary. Both PCM streams stay identical.
use super::*;
use tracing_subscriber::layer::SubscriberExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Timing {
    NoCrossing,
    StillOpen,
    AlreadySilent,
    AfterDelivery,
    EmptyRead,
}

struct Probe {
    wake: Wake,
    pulse: bool,
}

impl WakeEngine for Probe {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let frame = self.wake.next;
        // Also checks the provenance of every sample against the source.
        assert_eq!(self.wake.wake_score(samples)?, 0.);
        Ok(if self.pulse && frame == OPEN {
            0.93
        } else {
            0.
        })
    }

    fn additional_score(&self) -> Option<f32> {
        self.wake.additional_score()
    }
}

#[derive(Clone, Default)]
struct Losses(Arc<Mutex<Vec<[String; 3]>>>);

#[derive(Default)]
struct Fields([String; 3]);

impl tracing::field::Visit for Fields {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if let Some(i) = ["room_id", "stage", "cause"]
            .iter()
            .position(|n| *n == field.name())
        {
            self.0[i] = value.to_owned();
        }
    }

    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Losses {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event.metadata().fields().field("wake_dropped").is_some() {
            let mut fields = Fields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }
    }
}

async fn replay(timing: Timing, quiet: bool) {
    use Timing::*;
    // Other tests can register the same drop callsite without a subscriber.
    // Keep callsite interest mixed until the local dispatcher is dropped.
    let _off = tracing::Dispatch::new(
        tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
    );
    let trace = Losses::default();
    let _guard =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(trace.clone()));
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let entered = Arc::new(Notify::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let (allow, wait) = blocking::channel();
    let shadow = Arc::new(SharedShadow::new(Verify {
        calls: calls.clone(),
        entered: entered.clone(),
        blocked: Some(wait),
        empty: timing == EmptyRead,
    }));
    let (stop, shutdown) = watch::channel(false);
    let signals = [0, 1].map(|i| Signal {
        secondary: i == 0,
        // The peer's speech would start in the *next* episode.
        later: i == 1,
        stronger: false,
    });
    assert!((0..EPISODE).all(|i| signals[1].sample(i, 0) < 0.01));
    let [mut a, mut b] = [0, 1].map(|i| {
        let (input, rx) = mpsc::channel(1);
        let (steps, progress) = mpsc::unbounded_channel();
        let probe = Probe {
            wake: Wake {
                signal: signals[i],
                progress: steps,
                next: 0,
                blocked: None,
            },
            pulse: i == 1 && timing != NoCrossing,
        };
        let pipeline = RoomPipeline::new(
            &room(ROOMS[i]),
            Source(signals[i], rx),
            Detector,
            probe,
            0.4,
        )
        .with_arbiter(arbiter.clone());
        let pipeline = if quiet {
            pipeline.with_quiet_context()
        } else {
            pipeline
        };
        Mic {
            input,
            progress,
            sent: 0,
            seen: 0,
            task: tokio::spawn(pipeline.run(service.clone(), shadow.clone(), shutdown.clone())),
        }
    });

    a.advance(OPEN).await;
    b.advance(OPEN).await;
    a.advance(QUEUED).await;
    entered.notified().await;
    let [x, y] = counters(&service).await;
    assert_eq!(
        (x.selected, x.dropped, x.published, y.detected),
        (1, 0, 0, 0)
    );
    if timing != AfterDelivery {
        b.advance(QUEUED).await;
        let y = counters(&service).await[1];
        assert_eq!(
            (y.detected, y.no_speech),
            (u64::from(timing != NoCrossing), 0)
        );
        if timing == AlreadySilent {
            b.advance(EPISODE).await;
            assert_eq!(counters(&service).await[1].no_speech, 1);
        }
    }
    allow.send(()).unwrap();
    let [x, y] = loop {
        let row = counters(&service).await;
        if row[0].published + row[0].dropped != 0 {
            break row;
        }
        tokio::task::yield_now().await;
    };
    let sent = u64::from(matches!(timing, NoCrossing | AfterDelivery));
    assert_eq!((x.selected, x.published, x.dropped), (1, sent, 1 - sent));
    assert_eq!(y.no_speech, u64::from(timing == AlreadySilent));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    if timing == AfterDelivery {
        assert_eq!(y.detected, 0);
        b.advance(QUEUED).await;
    }
    a.advance(EPISODE).await;
    if timing != AlreadySilent {
        b.advance(EPISODE).await;
    }
    let [x, y] = counters(&service).await;
    assert_eq!(
        (x.detected, x.selected, x.published, x.dropped),
        (1, 1, sent, 1 - sent)
    );
    assert_eq!(
        (x.no_speech, x.incomplete, x.yielded, x.recovered),
        (0, 0, 0, 0)
    );
    assert_eq!(y.detected, u64::from(timing != NoCrossing));
    assert_eq!(y.no_speech, y.detected);
    assert_eq!(
        (
            y.incomplete,
            y.selected,
            y.dropped,
            y.published,
            y.yielded,
            y.recovered
        ),
        (0, 0, 0, 0, 0, 0)
    );
    if sent == 1 {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.room_id, ROOMS[0]);
        check_clip(&service, &clip, signals[0]).await;
    }
    stop.send_replace(true);
    a.task.await.unwrap().unwrap();
    b.task.await.unwrap().unwrap();
    drop(service);
    assert!(stream.next().await.is_none());
    let losses = trace.0.lock().unwrap();
    match timing {
        NoCrossing | AfterDelivery => assert!(losses.is_empty()),
        EmptyRead => assert_eq!(
            losses.as_slice(),
            [[ROOMS[0], "secondary_verification", "empty_text"]]
        ),
        StillOpen | AlreadySilent => assert_eq!(
            losses.as_slice(),
            [[ROOMS[0], "secondary_publication", "quiet_proof_invalid"]]
        ),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn the_primary_crossing_and_its_order_decide_a_silent_peers_veto() {
    use Timing::*;
    for quiet in [false, true] {
        for timing in [
            NoCrossing,
            StillOpen,
            AlreadySilent,
            AfterDelivery,
            EmptyRead,
        ] {
            eprintln!("silent peer {timing:?} quiet_context={quiet}");
            tokio::time::timeout(GUARD, replay(timing, quiet))
                .await
                .unwrap();
        }
    }
}
