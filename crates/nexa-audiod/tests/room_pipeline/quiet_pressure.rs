//! Synthetic primary scores, VAD and PCM. Real per-room capture, guard,
//! endpoint, arbitration and publication. Never sends anything to Brain.
use super::*;
use futures_util::FutureExt;
use nexa_proto::v1::WakeCounters;

const FLOOR: f32 = 0.40; // config/nexa/nexa.toml
const FIRST_SCORE: f32 = 0.53;
const PULSE: f32 = -0.001;
const UNVOICED: f32 = -0.002;
const ONSET: f32 = 0.061;
const BODY: f32 = 0.038;
const QUIET: f32 = 0.001;
const INTERVAL: usize = 52;
const HISTORY: usize = 9;
const TAIL: usize = 40;
const BYTES: usize = FRAME_SAMPLES * 4;

// Keep PCM byte-identical when switching the last 0, 3 or 9 prior
// detections on. Neither the pulses nor the room tone register with VAD.
struct Peaks {
    skip: usize,
    score: f32,
}

impl WakeEngine for Peaks {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0];
        Ok(if marker == PULSE {
            if self.skip > 0 {
                self.skip -= 1;
                0.
            } else {
                FIRST_SCORE
            }
        } else if marker == ONSET || marker == UNVOICED {
            self.score
        } else {
            0.
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Track {
    pulses: usize,
    gap: usize,
    score: f32,
    voice: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Publication {
    None,
    Previous,
    Own,
}

struct Trial {
    counts: WakeCounters,
    publication: Publication,
}

async fn counts(service: &AudioService<Ma1260, Simulation>) -> WakeCounters {
    loop {
        let mut mics = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let c = mics.microphones[0].wake.take().unwrap();
        assert_eq!(
            c.dropped + c.incomplete + c.yielded + c.playback_blocked_frames,
            0,
            "{c:?}"
        );
        if c.published == c.selected {
            return c;
        }
        tokio::task::yield_now().await;
    }
}

// The endpoint uses captured frames but the guard uses std::time::Instant.
// Maintain the real source, never jump the guard clock or restart the room.
async fn maintain(
    tx: &mpsc::Sender<Result<f32, AudioError>>,
    start: Instant,
    seconds: u64,
    refresh: bool,
) -> usize {
    let mut sent = 0;
    let mut pending = refresh;
    while start.elapsed() < Duration::from_secs(seconds) {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let level = if pending && start.elapsed() >= Duration::from_secs(60) {
            pending = false;
            UNVOICED
        } else {
            QUIET
        };
        frames(tx, 1, level).await;
        sent += 1;
    }
    assert!(!pending);
    sent
}

async fn run(track: Track, wait_s: u64, refresh: bool) -> Trial {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let (tx, receiver) = mpsc::channel(64);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            FrameSource(receiver),
            Detector,
            Peaks {
                skip: HISTORY - track.pulses,
                score: track.score,
            },
            FLOOR,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ),
    );

    frames(&tx, 24, QUIET).await;
    for _ in 1..HISTORY {
        frames(&tx, 1, PULSE).await;
        frames(&tx, INTERVAL - 1, QUIET).await;
    }
    let prior = 24 + (HISTORY - 1) * INTERVAL;
    if wait_s != 0 {
        wait_for_frames(&service, prior as u64).await;
    }
    let before = Instant::now();
    frames(&tx, 1, PULSE).await;
    frames(&tx, track.gap - 1, QUIET).await;
    let mut sent = prior + track.gap;
    if wait_s != 0 {
        wait_for_frames(&service, sent as u64).await;
        let c = counts(&service).await;
        assert_eq!(
            (c.no_speech, c.detected),
            (track.pulses as u64, track.pulses as u64)
        );
        let rejected_by = Instant::now();
        sent += maintain(&tx, rejected_by, wait_s, refresh).await;
        assert!(rejected_by.elapsed() >= Duration::from_secs(wait_s));
    }
    frames(&tx, 1, if track.voice { ONSET } else { UNVOICED }).await;
    frames(&tx, 6, if track.voice { BODY } else { QUIET }).await;
    frames(&tx, TAIL, QUIET).await;
    // Barrier well past both the quiet timeout and the end of a spoken
    // command. Read counters before draining exactly the published clips.
    wait_for_frames(&service, (sent + 7 + TAIL) as u64).await;
    let c = counts(&service).await;
    if wait_s != 0 {
        // A delayed machine must not report a false before/after timing.
        assert!(
            before.elapsed() < Duration::from_secs(wait_s + 1),
            "{track:?}: {:?}",
            before.elapsed()
        );
    }
    assert_eq!(c.detected, c.no_speech + c.published, "{track:?} {c:?}");
    assert!(c.published <= 1, "{track:?} {c:?}");
    let publication = if c.published == 0 {
        Publication::None
    } else {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        assert!(track.voice, "published without any speech: {track:?}");
        let (blocks, partial) = clip.pcm_f32le.as_chunks::<BYTES>();
        assert!(partial.is_empty());
        let marker = ONSET.to_le_bytes().repeat(FRAME_SAMPLES);
        let offsets: Vec<_> = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.as_slice() == marker.as_slice()).then_some(i))
            .collect();
        assert_eq!(offsets.len(), 1, "{track:?}");
        let from = (offsets[0] + 1) * BYTES;
        assert!(
            &clip.pcm_f32le[from..from + 6 * BYTES] == BODY.to_le_bytes().repeat(6 * FRAME_SAMPLES),
            "lost body: {track:?}"
        );
        if clip.wake_score == FIRST_SCORE {
            assert_eq!(offsets[0], 15 + track.gap, "{track:?}");
            Publication::Previous
        } else {
            assert_eq!(clip.wake_score, track.score, "{track:?}");
            assert!(offsets[0] <= 15, "{track:?}");
            Publication::Own
        }
    };
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none(), "extra publication");
    Trial {
        counts: c,
        publication,
    }
}

#[tokio::test]
#[ignore = "121 s of real monotonic time with simulated rooms and no hardware"]
async fn recovery_uses_real_quiet_time_and_a_weak_peak_can_postpone_it() {
    use Publication::{None, Own};
    let cases = [
        (9, 29, 0.84, false, None),
        (9, 31, 0.84, false, Own),
        (9, 31, 0.44, false, None),
        (3, 119, 0.44, false, None),
        (3, 121, 0.44, false, Own),
        (3, 121, 0.44, true, None),
        (9, 121, 0.40, false, Own),
    ];
    let lanes = cases.map(|(pulses, waited, score, refresh, expected)| async move {
        let track = Track { pulses, gap: 40, score, voice: true };
        let t = run(track, waited, refresh).await;
        eprintln!("quiet_recovery pulses={pulses} wait_s={waited} score={score} refresh={refresh} publication={:?} blocked={}", t.publication, t.counts.guard_blocked_frames);
        assert_eq!(t.publication, expected, "{track:?}");
        assert_eq!(t.counts.guard_blocked_frames,
            u64::from(refresh) + u64::from(expected == None));
    });
    let mut group = tokio::task::JoinSet::new();
    for lane in lanes {
        group.spawn(lane);
    }
    tokio::time::timeout(Duration::from_secs(130), async {
        while let Some(result) = group.join_next().await {
            result.unwrap();
        }
    })
    .await
    .unwrap();
}
