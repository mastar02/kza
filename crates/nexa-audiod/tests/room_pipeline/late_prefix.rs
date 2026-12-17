//! LP5. Exercise the ordinary capture path, including the arbitration result,
//! published PCM, decision RMS and vetoes. No model or hardware is involved.
use super::*;
use nexa_audiod::dsp::frame_rms;

const BACKGROUND: f32 = 0.001;
const WEAK: f32 = 0.0056;
const WORD: f32 = 0.03125;
const TRIGGER: f32 = 0.125;
const BODY: f32 = 0.0625;
const UNKNOWN: f32 = -0.0025;
const BORDER: f32 = -0.0015;

const BANK: f32 = -0.03125;
const FAINT_VOICE: f32 = -0.003;

#[derive(Default)]
struct Scores {
    extra: f32,
}

struct ShadowLength(Arc<AtomicUsize>);

impl ShadowStt for ShadowLength {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.0.store(samples.len(), Ordering::Relaxed);
        Ok(String::new())
    }
}

impl WakeEngine for Scores {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.extra = if samples[0] == BANK { 0.95 } else { 0. };
        Ok(if samples[0] == TRIGGER { 0.9 } else { 0. })
    }

    fn additional_score(&self) -> Option<f32> {
        Some(self.extra)
    }
}

impl VadEngine for Scores {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(match samples[0] {
            UNKNOWN => f32::NAN,
            BORDER => 0.20,
            FAINT_VOICE => 0.35,
            WORD | BODY | TRIGGER | BANK => 0.9,
            WEAK => 0.13,
            _ => 0.01,
        })
    }
}

fn onset() -> [f32; 24] {
    let mut levels = [BACKGROUND; 24];
    levels[5..9].copy_from_slice(&[0.0005, 0.0011, 0.0018, 0.004]);
    levels[9..].fill(WORD);
    levels
}

async fn trial(history: &[f32], enabled: bool, kept: usize, marked: bool) {
    capture(history, enabled, kept, marked, [BODY; 6]).await;
}

async fn capture(history: &[f32], enabled: bool, kept: usize, marked: bool, body: [f32; 6]) {
    let (_, service) = services();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (tx, source) = mpsc::channel(16);
    let (stop, shutdown) = watch::channel(false);
    let pipeline = RoomPipeline::new(
        &room("living"),
        FrameSource(source),
        Scores::default(),
        Scores::default(),
        0.40,
    );
    let pipeline = if enabled {
        pipeline.with_lab_late_prefix()
    } else {
        pipeline
    };
    let observed = Arc::new(AtomicUsize::new(0));
    let task = tokio::spawn(pipeline.run(
        service.clone(),
        Arc::new(SharedShadow::new(ShadowLength(observed.clone()))),
        shutdown,
    ));
    let mut input = history.to_vec();
    input.push(TRIGGER);
    input.extend(body);
    let end = input.len() + 8;
    input.extend([BACKGROUND; 12]);
    let clip = tokio::time::timeout(Duration::from_secs(5), async {
        for &level in &input {
            frames(&tx, 1, level).await;
        }
        wait_for_frames(&service, input.len() as u64).await;
        events.next().await.unwrap().unwrap()
    })
    .await
    .unwrap();
    stop.send_replace(true);
    task.await.unwrap().unwrap();
    let mics = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let counts = mics.microphones[0].wake.unwrap();
    assert_eq!(
        (counts.detected, counts.selected, counts.published),
        (1, 1, 1)
    );
    assert_eq!(
        counts.incomplete + counts.dropped + counts.recovered + counts.yielded,
        0
    );
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert_eq!(clip.wake_score, 0.9);
    assert_eq!(clip.leading_speech_cut, marked);
    assert!(clip.audio_start_bound_unix_ms > 0);
    assert!(clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms);
    let baseline = if kept >= 20 { 20 } else { 15 };
    assert_eq!(
        observed.load(Ordering::Relaxed),
        (end - history.len() + baseline) * FRAME_SAMPLES
    );
    let expected: Vec<_> = input[history.len() - kept..end]
        .iter()
        .flat_map(|&level| std::iter::repeat_n(level, FRAME_SAMPLES))
        .collect();
    assert_eq!(
        clip.rms.to_bits(),
        frame_rms(&expected[(kept - 15) * FRAME_SAMPLES..]).to_bits()
    );
    assert_eq!(
        clip.pcm_f32le.len(),
        expected.len() * 4,
        "enabled={enabled}, kept={kept}"
    );
    assert!(
        clip.pcm_f32le
            .into_iter()
            .eq(expected.into_iter().flat_map(f32::to_le_bytes))
    );
}

#[tokio::test]
async fn preserve_earliest_quiet_and_weak_samples_before_the_normal_boundary() {
    let mut history = onset();
    trial(&history, false, 15, false).await;
    trial(&history, true, 19, false).await;
    history[8] = WEAK;
    trial(&history, true, 19, false).await;
}

#[tokio::test]
async fn extend_the_old_twenty_frame_fallback_without_exceeding_history() {
    let mut history = onset();
    // Three unvoiced frames then two voiced ones give the original 20.
    history[6] = WEAK;
    history[7..9].fill(WORD);
    trial(&history, false, 20, false).await;
    trial(&history, true, 24, false).await;
}

#[tokio::test]
async fn no_margin_across_uncertain_quiet_or_a_detached_weak_syllable() {
    for (index, level) in [
        (7, WEAK),
        (8, 0.006),
        (8, BORDER),
        (8, 0.),
        (8, UNKNOWN),
        (17, UNKNOWN),
        (11, BACKGROUND),
        (5, WORD),
        (6, FAINT_VOICE),
    ] {
        let mut history = onset();
        history[index] = level;
        trial(&history, true, 15, false).await;
    }
    let mut history = onset();
    history[7..9].fill(WEAK);
    trial(&history, true, 15, false).await;
    trial(&onset()[1..], true, 15, false).await;
}

#[tokio::test]
async fn a_marked_introduction_outside_the_pcm_ring_stays_marked_at_the_old_cut() {
    let mut history = vec![BODY; 4];
    history.extend(onset());
    for enabled in [false, true] {
        trial(&history, enabled, 15, true).await;
    }
}

#[tokio::test]
async fn preserve_the_original_if_a_bank_timer_is_cancelled_or_vad_fails_after_the_wake() {
    // Same voiced histories. Only the extra score one frame before W0 differs.
    let mut history = onset();
    history[23] = BANK;
    trial(&history, true, 15, false).await;
    let mut body = [BODY; 6];
    body[2] = UNKNOWN;
    capture(&onset(), true, 15, false, body).await;
}

#[tokio::test]
async fn the_first_voice_must_be_within_four_retained_frames() {
    let mut history = onset();
    history[9..12].fill(BACKGROUND);
    trial(&history, true, 19, false).await;
    history[12] = BACKGROUND;
    trial(&history, true, 15, false).await;
}
