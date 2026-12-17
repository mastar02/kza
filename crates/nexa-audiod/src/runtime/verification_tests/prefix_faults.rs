//! VT4-D. Characterize lost synthetic publications, not admission or actions.
//! Two active rooms suffice. Their controller and secondary publisher are real.
//! Frame scores, verifier work and the arrival schedule are controlled inputs.

use super::*;
use futures_util::FutureExt;
use tokio::time;

const OTHER: &str = "peer";
const FRAME: Duration = Duration::from_millis(80);
const FLOOR: f32 = 0.002;
const QUIET: f32 = 0.001;

fn now() -> Instant {
    time::Instant::now().into_std()
}

fn at(t: Instant, epoch: u64) -> FrameTime {
    FrameTime::new(t, t).in_epoch(epoch)
}

// Same zero-based desk signal as VT4-A. The synthetic clip ends at now().
// Enforce the actual secondary delay, fresh onset and endpoint before testing
// a publication. A missing stamp or an impossible end would invalidate the test.
fn desk(arb: &WakeArbiter, epoch: u64) -> Recording {
    let last = now();
    let wall = unix_ms();
    let mut bank = SecondaryWake::default();
    let mut history = VecDeque::new();
    let mut times = prefix_time::VoiceTimes::default();
    let mut endpoint = PostWakeEndpoint::with_preroll_speech(FLOOR, true);
    let mut clip = Recording::new(UtteranceKind::MultiRateWake, 0.81);
    for i in 0_u32..=37 {
        let age = FRAME * (37 - i);
        let stamp = last - age;
        let ms = wall - age.as_millis() as u64;
        let origin = Some(FrameOrigin {
            index: u64::from(i) + 1,
            bound: AmbientStamp {
                at: stamp,
                unix_ms: ms,
                source_bound_ms: ms,
            },
            channels: None,
        });
        let voiced = (4..=28).contains(&i);
        let rms = if voiced { 0.125 } else { QUIET };
        let samples = [rms; FRAME_SAMPLES];
        clip.append_stamped(&samples, origin);
        if i <= 24 {
            let score = bank.update(true, Some(if i == 21 { 0.81 } else { 0. }), 0.40, &history);
            if i < 24 {
                assert!(score.is_none());
                history.push_back((samples, voiced, origin));
                times.push(voiced, stamp);
                continue;
            }
            assert_eq!(score, Some(clip.score));
            assert_eq!(bank.fresh_prefix_start(&history, FLOOR), Some(0));
            let prefix = times.retained(history.len()).unwrap();
            let proof = arb.quiet_proof(stamp, FRAME * 25).unwrap();
            clip.quiet_proof =
                Some(proof.with_capture(at(stamp, epoch).with_preroll(Some(prefix))));
            clip.time = ms;
        } else {
            clip.quiet_proof
                .as_mut()
                .unwrap()
                .extend_capture(at(stamp, epoch));
            let actual = endpoint.observe(rms, Some(if voiced { 0.9 } else { 0. }), FRAME);
            assert_eq!(
                actual,
                if i == 37 {
                    EndpointDecision::Complete
                } else {
                    EndpointDecision::Listening
                }
            );
        }
    }
    assert_eq!(clip.sample_span.unwrap().1.index, 38);
    clip.endpoint = Some(endpoint.telemetry());
    clip
}

#[derive(Clone, Copy)]
enum Scene {
    // Same false wake at 44. Vary only one sub-0.5 VAD estimate at 37.
    SilentPrimary { mark: bool },
    // No other wake. Vary only how long the synthetic worker stays busy.
    Verifier { frames: u32 },
}

async fn run(guarded: bool, scene: Scene) -> (u64, u64) {
    let log = Log::default();
    let _guard = log.listen();
    let (service, gate, _stop) = setup();
    let epoch = gate.epoch().unwrap();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arb = if guarded {
        WakeArbiter::synthetic_prefix_guard(&[ROOM, OTHER])
    } else {
        WakeArbiter::default()
    };
    let owner = arb.prefix_progress(ROOM, epoch);
    let peer = arb.prefix_progress(OTHER, epoch);
    let last = now();
    let update = |t, voiced| {
        if let Some(peer) = &peer {
            peer.resolved(Some(t), voiced);
        }
    };
    if let Some(owner) = &owner {
        owner.resolved(Some(last - FRAME * 14), true);
    }
    update(last - FRAME * 14, false);
    let clip = desk(&arb, epoch);
    let mut times = prefix_time::VoiceTimes::default();
    let mut marks = 0;
    for i in 24_u32..=37 {
        let arrived = last - FRAME * (37 - i);
        if let Some(owner) = &owner {
            owner.resolved(Some(arrived), i <= 28);
        }
        let vad = match (i, scene) {
            (37, Scene::SilentPrimary { mark: true }) => 0.36,
            (37, Scene::SilentPrimary { mark: false }) => 0.34,
            _ => 0.0,
        };
        let voiced = (PREROLL_VAD_THRESHOLD..=1.).contains(&vad);
        marks += usize::from(voiced);
        times.push(voiced, arrived);
        update(arrived, voiced);
    }
    let (entered, worker) = sync::channel();
    let (release, hold) = sync::channel();
    let shadow = SharedShadow::new(Reply::Block(entered, hold));
    let delivered = SecondaryDelivery::default();
    let (send, pending) = mpsc::channel(1);
    send.try_send(clip).unwrap();
    let publisher = publish_utterances(&service, &shadow, pending, &delivered, gate, epoch, ROOM);
    tokio::pin!(publisher);
    poll_pending(publisher.as_mut()).await;
    worker.recv_timeout(Duration::from_secs(5)).unwrap();
    let frames = match scene {
        Scene::SilentPrimary { .. } => 6, // frame 43, 20 ms after through()
        Scene::Verifier { frames } => frames,
    };
    for _ in 0..frames {
        time::advance(FRAME).await;
        if let Some(owner) = &owner {
            owner.resolved(Some(now()), false);
        }
        times.push(false, now());
        update(now(), false);
    }
    release.send(()).unwrap();
    // Keep the virtual clock still until the worker actually returns. The
    // real-time bound only catches a hung test, it does not schedule a wake.
    let limit = Instant::now() + Duration::from_secs(5);
    while counts(&service).await == (0, 0) && arb.synthetic_prefix_waits() == 0 {
        assert!(Instant::now() < limit);
        poll_pending(publisher.as_mut()).await;
        tokio::task::yield_now().await;
    }
    assert_eq!(now() - last, FRAME * frames);
    let waiting = guarded && matches!(scene, Scene::SilentPrimary { mark: true });
    assert_eq!(arb.synthetic_prefix_waits(), u64::from(waiting));
    if let Scene::SilentPrimary { mark } = scene {
        assert_eq!(
            counts(&service).await,
            if waiting { (0, 0) } else { (0, 1) }
        );
        assert_eq!(marks, usize::from(mark));
        assert_eq!(times.take(WAKE_PREROLL_FRAMES), None);
        time::advance(FRAME).await;
        assert_eq!(now() - last, FRAME * 7);
        assert!(AmbientGuard::default().allow_wake(now(), 0.43));
        let claim = arb.begin_with_lead(OTHER, at(now(), epoch), 0.43, QUIET, [0.; 2]);
        update(now(), false);
        poll_pending(publisher.as_mut()).await;
        // No later timeout can explain the loss already observed here.
        assert_eq!(
            counts(&service).await,
            if waiting { (1, 0) } else { (0, 1) }
        );
        let mut endpoint =
            PostWakeEndpoint::with_preroll_speech(FLOOR, marks >= PREROLL_MIN_VOICED_FRAMES)
                .with_late_onset_allowed(marks == 0);
        for n in 1..=32 {
            time::advance(FRAME).await;
            let stamp = at(now(), epoch);
            claim.observe_frame_at(QUIET, 0., endpoint.level_threshold(), Some(stamp));
            update(now(), false);
            let outcome = endpoint.observe_primary(QUIET, Some(0.), FRAME, true, || false);
            assert_eq!(
                outcome,
                if n == 32 {
                    EndpointDecision::NoSpeech
                } else {
                    EndpointDecision::Listening
                }
            );
        }
        assert!(endpoint.telemetry().peak_vad < 0.2);
        claim.reject_silence_at(Some(at(now(), epoch)));
        poll_pending(publisher.as_mut()).await;
    }
    let result = counts(&service).await;
    if result == (0, 1) {
        let event = time::timeout(FRAME, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(event.kind(), UtteranceKind::MultiRateWake);
        assert!(event.uncontested_wake && !event.ambiguous_source && !event.leading_speech_cut);
        assert!(event.follow_up_of.is_empty() && !event.parakeet_shadow_text.is_empty());
        assert_eq!(event.pcm_f32le.len(), 38 * FRAME_SAMPLES * 4);
        assert_eq!(delivered.0.load(Ordering::Acquire), 38);
    } else {
        assert_eq!(result, (1, 0));
        log.dropped(
            "secondary_publication",
            json!({
                "message":"verified clip superseded before publication",
                "cause":"quiet_proof_invalid"
            }),
        );
        assert_eq!(delivered.0.load(Ordering::Acquire), 0);
    }
    assert!(stream.next().now_or_never().is_none());
    result
}

#[tokio::test(start_paused = true)]
async fn one_soft_mark_and_a_late_no_speech_wake_can_lose_the_only_delivery() {
    for mark in [false, true] {
        let scene = Scene::SilentPrimary { mark };
        assert_eq!(run(false, scene).await, (0, 1));
        assert_eq!(run(true, scene).await, if mark { (1, 0) } else { (0, 1) });
    }
}

#[tokio::test(start_paused = true)]
async fn a_verified_clip_can_expire_even_with_no_contact_or_prefix_wait() {
    for frames in [15, 17] {
        let scene = Scene::Verifier { frames };
        assert_eq!(run(false, scene).await, (0, 1));
        assert_eq!(
            run(true, scene).await,
            if frames == 17 { (1, 0) } else { (0, 1) }
        );
    }
}
