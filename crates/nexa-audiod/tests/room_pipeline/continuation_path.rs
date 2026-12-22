//! HF507. The first publication receives no response from Brain. Its name,
//! transcript and eventual acceptance are not observable by this pipeline.
use super::*;
use futures_util::FutureExt;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_proto::v1::UtteranceKind::{Command, FollowUp, MultiRateWake};

const DESK: &str = "escritorio";
const PEER: &str = "living";
const WINDOW: Duration = Duration::from_secs(30);
const QUIET: f32 = 0.001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Crossing {
    Main,
    Bank,
    Neither,
}

struct Wake {
    crossing: Crossing,
    bank: Option<f32>,
    desk: Arc<Mutex<Vec<(Instant, f32)>>>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0] == 0.3;
        if let Some(score) = &mut self.bank {
            self.desk.lock().unwrap().push((Instant::now(), samples[0]));
            *score = if marker && self.crossing == Crossing::Bank {
                0.81
            } else {
                0.
            };
        }
        if marker && self.crossing == Crossing::Main {
            Ok(0.9)
        } else {
            Detector.wake_score(samples)
        }
    }

    fn additional_score(&self) -> Option<f32> {
        self.bank
    }
}

fn voice(i: usize) -> f32 {
    match i {
        10 => 0.3,
        0..25 => 0.04,
        _ => QUIET,
    }
}

fn check_pcm(clip: &nexa_proto::v1::AudioUtterance) {
    let (frames, tail) = clip.pcm_f32le.as_chunks::<{ 4 * FRAME_SAMPLES }>();
    assert!(tail.is_empty());
    let onset = frames
        .iter()
        .position(|f| f[..4] == 0.04_f32.to_le_bytes())
        .unwrap();
    assert!(frames.len() >= onset + 25);
    if clip.kind() == FollowUp {
        assert_eq!((onset, frames.len()), (4, 29));
    }
    for (i, frame) in frames.iter().enumerate() {
        let expected = i.checked_sub(onset).map_or(QUIET, voice);
        assert!(
            frame
                .as_chunks::<4>()
                .0
                .iter()
                .all(|s| *s == expected.to_le_bytes())
        );
    }
}

// A zero gap selects the fast burst fixture. Only the paced version can
// disambiguate a continuation veto from the arbiter's recent-activity veto.
async fn replay(
    prior: Option<&str>,
    gap_s: u64,
    crossing: Crossing,
    expected: Option<UtteranceKind>,
) {
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let arbiter = WakeArbiter::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let shadow = Arc::new(SharedShadow::new(ExtraVerifier(calls.clone())));
    let desk = Arc::new(Mutex::new(Vec::new()));
    let workers = [DESK, PEER].map(|id| {
        let (tx, rx) = mpsc::channel(64);
        let wake = Wake {
            crossing,
            bank: (id == DESK).then_some(0.),
            desk: desk.clone(),
        };
        let pipeline = RoomPipeline::new(&room(id), FrameSource(rx), Detector, wake, 0.4)
            .with_arbiter(arbiter.clone())
            .with_quiet_context()
            .with_follow_up_window(WINDOW);
        (
            tx,
            tokio::spawn(pipeline.run(service.clone(), shadow.clone(), shutdown.clone())),
        )
    });
    let earliest = Instant::now();
    for ((tx, _), id) in workers.iter().zip([DESK, PEER]) {
        if Some(id) == prior {
            frames(tx, 1, 0.8).await;
            frames(tx, 4, 0.2).await;
            frames(tx, 11, QUIET).await;
        } else {
            frames(tx, 16, QUIET).await;
        }
    }
    let parent = if let Some(id) = prior {
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.room_id, id);
        assert_eq!(first.kind(), Command);
        assert!(first.uncontested_wake && !first.leading_speech_cut && !first.ambiguous_source);
        assert!(first.follow_up_of.is_empty() && !first.utterance_id.is_empty());
        assert!(first.parakeet_shadow_text.is_empty());
        first.utterance_id
    } else {
        String::new()
    };
    let start = Instant::now();
    let onset = if gap_s == 0 { 25 } else { gap_s * 1000 / 80 };
    // Same 25 voiced frames, one marker and 15 quiet frames in every replay.
    for tick in 1..onset + 40 {
        if gap_s != 0 {
            tokio::time::sleep_until((start + Duration::from_millis(80 * tick)).into()).await;
        }
        let sample = tick.checked_sub(onset).map_or(QUIET, |i| voice(i as usize));
        frames(&workers[0].0, 1, sample).await;
        frames(&workers[1].0, 1, QUIET).await;
    }
    for id in [DESK, PEER] {
        wait_for_input(&service, Some(id), 16 + onset + 39).await;
    }
    let linked = prior == Some(DESK) && gap_s < 30 && expected.is_some();
    if let Some(kind) = expected {
        let u = stream.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), kind, "{prior:?} {gap_s} {crossing:?}");
        assert_eq!(u.room_id, DESK);
        assert_eq!(u.follow_up_of, if linked { &parent } else { "" });
        assert_ne!(u.utterance_id, parent);
        assert!(!u.leading_speech_cut && !u.ambiguous_source);
        assert_eq!(u.uncontested_wake, kind != FollowUp);
        assert_eq!(
            u.wake_score,
            match kind {
                Command => 0.9,
                MultiRateWake => 0.81,
                _ => 0.,
            }
        );
        assert_eq!(
            u.parakeet_shadow_text,
            if kind == MultiRateWake {
                "verified"
            } else {
                ""
            }
        );
        check_pcm(&u);
    }
    assert_quiet(&mut stream).await;
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    for id in [DESK, PEER] {
        let mic = snapshot
            .microphones
            .iter()
            .find(|m| m.room_id == id)
            .unwrap();
        let n = u64::from(prior == Some(id))
            + u64::from(id == DESK && matches!(expected, Some(Command | MultiRateWake)));
        let w = mic.wake.as_ref().unwrap();
        assert_eq!((w.detected, w.selected, w.published), (n, n, n));
        assert_eq!(
            w.guard_normal_voice_frames,
            5 * u64::from(prior == Some(id)) + 25 * u64::from(id == DESK)
        );
        assert_eq!(
            (
                w.no_speech,
                w.incomplete,
                w.yielded,
                w.dropped,
                w.guard_blocked_frames
            ),
            (0, 0, 0, 0, 0)
        );
    }
    stop.send_replace(true);
    for (_tx, task) in workers {
        task.await.unwrap().unwrap();
    }
    assert_eq!(
        calls.load(Ordering::Relaxed),
        usize::from(expected == Some(MultiRateWake))
    );
    assert!(stream.next().now_or_never().is_none());
    let desk = desk.lock().unwrap();
    let second = &desk[16 + onset as usize - 1..];
    assert_eq!(second.len(), 40);
    for (i, &(at, sample)) in second.iter().enumerate() {
        assert_eq!(sample, voice(i));
        if gap_s > 0 {
            // Bracket the first endpoint between injection and receipt. Check
            // actual callbacks through the eighth quiet frame and beyond.
            let due = Duration::from_millis(gap_s * 1000 + i as u64 * 80);
            assert!(at.duration_since(start) >= due);
            assert!(at.duration_since(earliest) < due + Duration::from_millis(400));
        }
    }
    let elapsed = |i: usize| second[i].0.duration_since(start).as_millis();
    eprintln!(
        "prior={prior:?} gap_s={gap_s} input={crossing:?} marker_ms={} quiet8_ms={} result={expected:?} linked={linked}",
        elapsed(10),
        elapsed(32)
    );
}

#[tokio::test]
async fn identical_voice_only_the_primary_stays_a_command_during_follow_up() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for prior in [None, Some(DESK)] {
            replay(prior, 0, Crossing::Main, Some(Command)).await;
            replay(
                prior,
                0,
                Crossing::Bank,
                Some(if prior.is_some() {
                    FollowUp
                } else {
                    MultiRateWake
                }),
            )
            .await;
            replay(prior, 0, Crossing::Neither, prior.map(|_| FollowUp)).await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "HF507: uses a real 30-second listening window"]
async fn the_window_is_room_local_and_may_expire_before_follow_up_closes() {
    tokio::time::timeout(Duration::from_secs(43), async {
        let mut runs = tokio::task::JoinSet::new();
        for (gap_s, bank, absent) in [
            (2, Some(FollowUp), Some(FollowUp)),
            (26, Some(FollowUp), Some(FollowUp)),
            // The marker at 28.8 s is still inside. The eighth quiet
            // frame at 30.56 s would close a follow-up too late.
            (28, None, None),
            (30, Some(MultiRateWake), None),
        ] {
            for (prior, secondary, unmarked) in [
                (None, Some(MultiRateWake), None),
                (Some(PEER), Some(MultiRateWake), None),
                (Some(DESK), bank, absent),
            ] {
                runs.spawn(replay(prior, gap_s, Crossing::Main, Some(Command)));
                runs.spawn(replay(prior, gap_s, Crossing::Bank, secondary));
                runs.spawn(replay(prior, gap_s, Crossing::Neither, unmarked));
            }
        }
        while let Some(done) = runs.join_next().await {
            done.unwrap();
        }
    })
    .await
    .unwrap();
}
