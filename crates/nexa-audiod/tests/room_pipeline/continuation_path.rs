//! HF507 receives no response from Brain. AF509 supplies a synthetic rejection
//! receipt for comparison. Neither fixture tests recognition or admission.
use super::*;
use futures_util::FutureExt;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_proto::v1::UtteranceKind::{Command, FollowUp, MultiRateWake};

use nexa_proto::v1::{
    AudioUtterance, CommandTailState, ReleaseRejectedWakeRequest, WaitForCommandTailRequest,
};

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Receipt {
    Omitted,
    Exact,
    Pending,
    WrongId,
    WrongRoom,
    WrongEpoch,
    Late,
    Blank,
    Continued,
    LastOnset,
    Busy,
}

type Service = AudioService<Ma1260, Simulation>;

async fn reject(service: &Service, first: &AudioUtterance, receipt: Receipt) {
    let mut notice = ReleaseRejectedWakeRequest {
        utterance_id: first.utterance_id.clone(),
        room_id: first.room_id.clone(),
        capture_epoch: first.capture_epoch,
    };
    match receipt {
        Receipt::WrongId => {
            let id = uuid::Uuid::parse_str(&first.utterance_id).unwrap();
            notice.utterance_id = uuid::Uuid::from_u128(id.as_u128() ^ 1).to_string();
        }
        Receipt::WrongRoom => notice.room_id = PEER.into(),
        Receipt::WrongEpoch => notice.capture_epoch ^= 1,
        _ => (),
    }
    // Mismatches return exactly the same acknowledgement.
    let reply = service
        .release_rejected_wake(Request::new(notice))
        .await
        .unwrap();
    assert_eq!(reply.into_inner(), Empty {});
}

async fn tail(service: &Service, first: &AudioUtterance) -> CommandTailState {
    service
        .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
            utterance_id: first.utterance_id.clone(),
            room_id: first.room_id.clone(),
            capture_epoch: first.capture_epoch,
        }))
        .await
        .unwrap()
        .into_inner()
        .state()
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

fn check_pcm(clip: &AudioUtterance, busy: bool) {
    let (frames, tail) = clip.pcm_f32le.as_chunks::<{ 4 * FRAME_SAMPLES }>();
    assert!(tail.is_empty());
    let onset = frames
        .iter()
        .position(|f| f[..4] == 0.04_f32.to_le_bytes())
        .unwrap();
    assert!(frames.len() >= onset + 25);
    if clip.kind() == FollowUp {
        assert_eq!((onset, frames.len()), if busy { (6, 31) } else { (4, 29) });
    }
    for (i, frame) in frames.iter().enumerate() {
        let expected = if busy && i == 4 {
            0.05
        } else {
            i.checked_sub(onset).map_or(QUIET, voice)
        };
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
    measure(prior, gap_s, crossing, expected, None).await;
}

async fn measure(
    prior: Option<&str>,
    gap_s: u64,
    crossing: Crossing,
    expected: Option<UtteranceKind>,
    receipt: Option<Receipt>,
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
    // AF509 stops exactly at the first endpoint. HF507 retains its two
    // additional quiet frames and its original schedule.
    let initial = if receipt.is_some() { 14 } else { 16 };
    let earliest = Instant::now();
    for ((tx, _), id) in workers.iter().zip([DESK, PEER]) {
        if Some(id) == prior {
            frames(tx, 1, 0.8).await;
            frames(tx, 4, 0.2).await;
            frames(tx, initial - 5, QUIET).await;
        } else {
            frames(tx, initial, QUIET).await;
        }
    }
    let first = if let Some(id) = prior {
        let first = stream.next().await.unwrap().unwrap();
        assert_eq!(first.room_id, id);
        assert_eq!(first.kind(), Command);
        assert!(first.uncontested_wake && !first.leading_speech_cut && !first.ambiguous_source);
        assert!(first.follow_up_of.is_empty() && !first.utterance_id.is_empty());
        assert!(first.parakeet_shadow_text.is_empty());
        Some(first)
    } else {
        None
    };
    let start = Instant::now();
    let trial = receipt.map(|r| (r, first.as_ref().unwrap()));
    if let Some((r, first)) = trial {
        assert_eq!(first.room_id, DESK);
        assert_eq!(first.pcm_f32le.len(), initial * FRAME_SAMPLES * 4);
        if !matches!(r, Receipt::Omitted | Receipt::Pending | Receipt::Late) {
            reject(&service, first, r).await;
        }
    }
    let busy = receipt == Some(Receipt::Busy);
    let onset = match gap_s {
        0 if receipt == Some(Receipt::Continued) => 23,
        // The first 23 quiet frames alone must never release the parent.
        // Voice starting at 24 has no second vote in the tail window.
        0 if receipt == Some(Receipt::LastOnset) => 24,
        0 => 25,
        // The first complete 80 ms tick at or after 3 s is at 3.04 s.
        _ => (gap_s * 1000).div_ceil(80),
    };
    // Same 25 voiced frames, one marker and 15 quiet frames in every replay.
    for tick in 1..onset + 40 {
        if gap_s != 0 {
            tokio::time::sleep_until((start + Duration::from_millis(80 * tick)).into()).await;
        }
        let sample = match (receipt, tick) {
            (Some(Receipt::Blank), 8) => 0.,
            // One positive then one quiet gives Quiet but leaves an open
            // follow-up. Never release an opportunity already in use.
            (Some(Receipt::Busy), 23) => 0.05,
            _ => tick.checked_sub(onset).map_or(QUIET, |i| voice(i as usize)),
        };
        frames(&workers[0].0, 1, sample).await;
        frames(&workers[1].0, 1, QUIET).await;
        if let Some((r, first)) = trial {
            // Capture progress precedes inference. This poll only proves
            // the tail is pending before input 24. LastOnset independently
            // distinguishes 23 completed quiet frames from 24.
            if tick == 23 {
                wait_for_input(&service, Some(DESK), initial as u64 + tick).await;
                assert!(tail(&service, first).now_or_never().is_none());
                if r == Receipt::Pending {
                    reject(&service, first, r).await;
                }
            }
            if tick == 24 {
                let state = tail(&service, first).await;
                assert_eq!(
                    state,
                    match r {
                        Receipt::Continued => CommandTailState::Continued,
                        Receipt::Blank | Receipt::LastOnset => CommandTailState::Unspecified,
                        _ => CommandTailState::Quiet,
                    }
                );
                if r == Receipt::Late {
                    reject(&service, first, r).await;
                }
            }
        }
    }
    for id in [DESK, PEER] {
        wait_for_input(&service, Some(id), initial as u64 + onset + 39).await;
    }
    let parent = first.as_ref().map_or("", |u| u.utterance_id.as_str());
    let linked = prior == Some(DESK)
        && gap_s < 30
        && expected.is_some()
        && !matches!(receipt, Some(Receipt::Exact | Receipt::Pending));
    if let Some(kind) = expected {
        let u = stream.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), kind, "{prior:?} {gap_s} {crossing:?}");
        assert_eq!(u.room_id, DESK);
        assert_eq!(u.follow_up_of, if linked { parent } else { "" });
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
        check_pcm(&u, busy);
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
            5 * u64::from(prior == Some(id)) + (25 + u64::from(busy)) * u64::from(id == DESK)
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
    let second = &desk[initial + onset as usize - 1..];
    assert_eq!(second.len(), 40);
    for (i, &(at, sample)) in second.iter().enumerate() {
        assert_eq!(sample, voice(i));
        if gap_s > 0 {
            // Bracket the first endpoint between injection and receipt. Check
            // actual callbacks through the eighth quiet frame and beyond.
            let due = Duration::from_millis((onset + i as u64) * 80);
            assert!(at.duration_since(start) >= due);
            assert!(at.duration_since(earliest) < due + Duration::from_millis(400));
        }
    }
    let elapsed = |i: usize| second[i].0.duration_since(start).as_millis();
    eprintln!(
        "prior={prior:?} receipt={receipt:?} gap_s={gap_s} input={crossing:?} marker_ms={} quiet8_ms={} result={expected:?} linked={linked}",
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

// A burst cannot prove the secondary path: the shared arbiter can still
// veto that crossing due to recent activity. It can prove parent identity.
#[tokio::test]
async fn only_a_pending_exact_rejection_with_an_idle_quiet_tail_retires_the_parent() {
    use Receipt::*;
    tokio::time::timeout(Duration::from_secs(8), async {
        for receipt in [
            Omitted, Exact, Pending, WrongId, WrongRoom, WrongEpoch, Late, Blank, Continued,
            LastOnset, Busy,
        ] {
            let expected = (!matches!(receipt, Exact | Pending)).then_some(FollowUp);
            measure(Some(DESK), 0, Crossing::Neither, expected, Some(receipt)).await;
        }
        measure(Some(DESK), 0, Crossing::Main, Some(Command), Some(Exact)).await;
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "AF509: uses a real 30-second listening window"]
async fn rejected_primary_allows_a_later_independent_secondary_after_quiet() {
    use Receipt::*;
    tokio::time::timeout(Duration::from_secs(43), async {
        let mut runs = tokio::task::JoinSet::new();
        for (gap_s, unmarked, bank) in [
            (3, Some(FollowUp), Some(FollowUp)),
            (26, Some(FollowUp), Some(FollowUp)),
            (28, None, None),
            (30, None, Some(MultiRateWake)),
        ] {
            for (receipt, absent, secondary) in [
                (Omitted, unmarked, bank),
                (Exact, None, Some(MultiRateWake)),
            ] {
                for (crossing, expected) in [
                    (Crossing::Main, Some(Command)),
                    (Crossing::Bank, secondary),
                    (Crossing::Neither, absent),
                ] {
                    runs.spawn(measure(
                        Some(DESK),
                        gap_s,
                        crossing,
                        expected,
                        Some(receipt),
                    ));
                }
            }
        }
        for receipt in [WrongId, WrongRoom, WrongEpoch, Late, Blank] {
            runs.spawn(measure(
                Some(DESK),
                3,
                Crossing::Bank,
                Some(FollowUp),
                Some(receipt),
            ));
        }
        while let Some(done) = runs.join_next().await {
            done.unwrap();
        }
    })
    .await
    .unwrap();
}

#[path = "continuation_path/ambient.rs"]
mod ambient;

#[path = "continuation_path/boundary.rs"]
mod boundary;
