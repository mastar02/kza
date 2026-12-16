//! QE1 exercises the public constructor used by LP1. Only synthetic scores
//! and constant 80 ms frames ever enter this in-memory service.
use super::*;
use futures_util::FutureExt;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_proto::v1::{AudioUtterance, WakeCounters};

const P: usize = 24;
const OLD: f32 = 0.99;
const NEXT: f32 = 0.68;
const QUIET: Frame = Frame {
    level: 0.001,
    vad: 0.,
    score: 0.,
    extra: None,
};
const WORD: Frame = Frame {
    level: 0.04,
    vad: 0.9,
    ..QUIET
};

fn active() -> bool {
    option_env!("KZA_VOICE_LAB_QE1") == Some("isolated")
}

#[derive(Clone, Copy, Debug)]
struct Frame {
    level: f32,
    vad: f32,
    score: f32,
    extra: Option<f32>,
}

#[derive(Clone)]
struct Engine(Vec<Frame>, usize);

impl Engine {
    fn take(&mut self, samples: &[f32]) -> Frame {
        let signal = self.0[self.1];
        self.1 += 1;
        assert!(
            samples
                .iter()
                .all(|s| s.to_bits() == signal.level.to_bits())
        );
        signal
    }
}

impl VadEngine for Engine {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(self.take(samples).vad)
    }
}

impl WakeEngine for Engine {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(self.take(samples).score)
    }
    fn additional_score(&self) -> Option<f32> {
        self.0[self.1 - 1].extra
    }
}

fn track(gap: usize, second: f32) -> Vec<Frame> {
    let mut input = vec![QUIET; P + gap + 7 + 40];
    input[P].score = OLD;
    input[P + gap..P + gap + 7].fill(WORD);
    input[P + gap].score = second;
    input
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Normal,
    Shared,
    Demand,
    Seeded,
    Settle,
}

struct Trial {
    wake: WakeCounters,
    clip: Option<AudioUtterance>,
}

impl Trial {
    fn sole(&self, score: f32) {
        let clip = self.clip.as_ref().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        assert_eq!(clip.wake_score, score);
        assert_eq!(self.wake.published, 1);
    }
}

async fn trial(input: Vec<Frame>, mode: Mode) -> Trial {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (_, service) = services();
        let mut events = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let _demand = if matches!(mode, Mode::Demand) {
            Some(
                service
                    .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                        include_ambient: true,
                    }))
                    .await
                    .unwrap()
                    .into_inner(),
            )
        } else {
            None
        };
        let (tx, rx) = mpsc::channel(64);
        let (stop, shutdown) = watch::channel(false);
        let engine = Engine(input.clone(), 0);
        let pipeline = RoomPipeline::new(
            &room("escritorio"),
            FrameSource(rx),
            engine.clone(),
            engine,
            0.40,
        )
        .with_follow_up_window(Duration::ZERO);
        let pipeline = match mode {
            Mode::Normal | Mode::Demand => pipeline,
            Mode::Shared => pipeline.with_arbiter(WakeArbiter::default()),
            Mode::Seeded => pipeline.with_lab_guard_rejections(3),
            Mode::Settle => pipeline.with_lab_settle_ms(720),
        };
        let worker = tokio::spawn(pipeline.run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ));
        for f in &input {
            frames(&tx, 1, f.level).await;
        }
        // Forty quiet frames after the last word. The last model call is
        // never needed to observe the decision itself.
        wait_for_frames(&service, input.len() as u64).await;
        let wake = loop {
            let mic = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert_eq!(mic.microphones[0].recoveries, 0);
            let w = mic.microphones[0].wake.unwrap();
            assert_eq!(w.dropped + w.incomplete + w.yielded, 0);
            if w.selected == w.published {
                break w;
            }
            tokio::task::yield_now().await;
        };
        assert_eq!(wake.detected, wake.no_speech + wake.published);
        assert!(wake.published <= 1);
        let clip = if wake.published == 1 {
            Some(events.next().await.unwrap().unwrap())
        } else {
            None
        };
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        assert!(events.next().now_or_never().is_none());
        Trial { wake, clip }
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn first_background_claim_expires_only_after_fifteen_full_quiet_frames() {
    assert_eq!(
        option_env!("KZA_VOICE_LAB_QE1"),
        std::env::var("KZA_VOICE_LAB_QE1").ok().as_deref(),
        "rebuild the lab and its canary with the same compile-time setting"
    );
    for gap in [14, 15, 16] {
        let t = trial(track(gap, NEXT), Mode::Normal).await;
        let expires = active() && gap == 16;
        assert_eq!(t.wake.no_speech, u64::from(expires), "gap={gap}");
        t.sole(if expires { NEXT } else { OLD });
        if expires {
            let pcm = &t.clip.unwrap().pcm_f32le;
            assert!(pcm.starts_with(&WORD.level.to_le_bytes().repeat(7 * FRAME_SAMPLES)));
        }
    }
}

#[tokio::test]
async fn independent_peak_recovers_at_deadline_and_keeps_a_real_two_frame_lead() {
    for gap in [31, 32] {
        let t = trial(track(gap, NEXT), Mode::Normal).await;
        assert_eq!(t.wake.no_speech, 1);
        if active() {
            t.sole(NEXT);
        } else {
            assert!(t.clip.is_none());
        }
    }
    let mut input = track(33, NEXT);
    input[P + 31..P + 33].fill(Frame {
        level: 0.026,
        ..WORD
    });
    let t = trial(input, Mode::Normal).await;
    t.sole(NEXT);
    let clip = t.clip.unwrap();
    let lead = 0.026_f32.to_le_bytes().repeat(FRAME_SAMPLES);
    assert_eq!(
        clip.pcm_f32le
            .as_chunks::<{ FRAME_SAMPLES * 4 }>()
            .0
            .iter()
            .filter(|block| block.as_slice() == lead.as_slice())
            .count(),
        if active() { 2 } else { 0 }
    );
}

#[tokio::test]
async fn ambiguous_pause_with_no_second_peak_is_a_measured_loss() {
    // No acoustic evidence of the preceding name and no new score.
    // The detector alone cannot distinguish a real delayed instruction
    // from a bystander's speech. Record this cost, never invent a trigger.
    for gap in [15, 16, 24, 30] {
        let t = trial(track(gap, 0.), Mode::Normal).await;
        if active() && gap > 15 {
            assert!(t.clip.is_none());
            assert_eq!(t.wake.no_speech, 1);
        } else {
            t.sole(OLD);
        }
    }
}

#[tokio::test]
async fn name_evidence_and_pauses_do_not_expire_a_real_opening() {
    for index in [P - 1, P, P + 1, P + 15] {
        let mut input = track(24, 0.);
        input[index].level = WORD.level;
        input[index].vad = WORD.vad;
        let t = trial(input, Mode::Normal).await;
        t.sole(OLD);
        assert_eq!(t.wake.no_speech, 0);
    }
}

#[tokio::test]
async fn incomplete_history_digital_blanks_and_thresholds_block_expiry() {
    let mut short = track(16, NEXT);
    short.remove(0);
    trial(short, Mode::Normal).await.sole(OLD);
    for index in [0, P - 1, P, P + 1, P + 15] {
        for marker in [
            Frame { level: 0., ..QUIET },
            Frame {
                level: 0.0021,
                ..QUIET
            },
            Frame { vad: 0.10, ..QUIET },
            Frame {
                extra: Some(0.15),
                ..QUIET
            },
        ] {
            let mut input = track(16, NEXT);
            input[index] = Frame {
                score: input[index].score,
                ..marker
            };
            trial(input, Mode::Normal).await.sole(OLD);
        }
    }
    for index in [P - 1, P + 15] {
        let mut input = track(16, NEXT);
        input[index].score = 0.15;
        trial(input, Mode::Normal).await.sole(OLD);
    }
    let mut above_local = track(16, NEXT);
    above_local[P + 15].level = 0.0019;
    trial(above_local, Mode::Normal).await.sole(OLD);
}

#[tokio::test]
async fn shared_arbiter_ambient_and_other_lab_modes_never_opt_in() {
    for mode in [Mode::Shared, Mode::Demand, Mode::Seeded, Mode::Settle] {
        let t = trial(track(16, NEXT), mode).await;
        t.sole(OLD);
        assert_eq!(t.wake.no_speech, 0, "{mode:?}");
    }
}

#[tokio::test]
async fn extra_rejection_can_bring_forward_the_normal_guard() {
    // Three quiet claims before a weak but voiced wake. Earlier release
    // exposes a second quiet hit and can advance the normal hysteresis.
    let mut input = track(100, 0.41);
    input[P + 16].score = 0.87;
    input[P + 58].score = 0.87;
    let t = trial(input, Mode::Normal).await;
    assert_eq!(t.wake.guard_strict_blocked_frames, u64::from(active()));
    if active() {
        assert_eq!(t.wake.no_speech, 3);
        assert!(t.clip.is_none());
    } else {
        assert_eq!(t.wake.no_speech, 2);
        t.sole(0.41);
    }
}
