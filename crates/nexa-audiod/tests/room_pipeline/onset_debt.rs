//! LP3. The additional veto must not reinsert a rejected frame or move a claim.
use super::*;

#[path = "onset_debt/paired.rs"]
mod paired;
#[path = "onset_debt/second_room.rs"]
mod second_room;

const QUIET: f32 = 0.001;
const PULSE: f32 = -QUIET;
const OLD: f32 = 0.03125;
const FRESH: f32 = 0.0625;
const OWN: f32 = 0.09375;
const PAUSED: f32 = -0.0015;
const BODY: f32 = 0.125;

struct Scores;

impl WakeEngine for Scores {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(match samples[0] {
            PULSE => 0.99,
            OWN | PAUSED => 0.90,
            _ => 0.,
        })
    }
}

impl VadEngine for Scores {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] >= 0.005 { 0.90 } else { 0. })
    }
}

fn signal(old: &[f32], fresh: &[f32], peak: f32) -> (Vec<f32>, usize, usize) {
    let mut input = vec![QUIET; 20];
    input.push(PULSE);
    input.extend(std::iter::repeat_n(QUIET, 32 - old.len()));
    input.extend_from_slice(old);
    let start = input.len();
    input.extend_from_slice(fresh);
    input.push(peak);
    input.extend([BODY; 6]);
    // The simultaneous VAD and level drop meets the 600 ms AGC rule
    // after eight frames, earlier than the 650 ms level-only deadline.
    let end = input.len() + 8;
    input.extend([QUIET; 36]);
    (input, start, end)
}

async fn trial(old: &[f32], fresh: &[f32], peak: f32) -> bool {
    let (_, service) = services();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (tx, source) = mpsc::channel(16);
    let (stop, shutdown) = watch::channel(false);
    let task = tokio::spawn(
        RoomPipeline::new(&room("living"), FrameSource(source), Scores, Scores, 0.40).run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ),
    );
    let (input, start, end) = signal(old, fresh, peak);
    for &sample in &input {
        frames(&tx, 1, sample).await;
    }
    wait_for_frames(&service, input.len() as u64).await;
    let clip = events.next().await.unwrap().unwrap();
    stop.send_replace(true);
    task.await.unwrap().unwrap();
    let mics = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let counts = mics.microphones[0].wake.unwrap();
    assert_eq!(counts.detected, 2);
    assert_eq!(
        (counts.no_speech, counts.selected, counts.published),
        (1, 1, 1)
    );
    assert_eq!(
        counts.recovered + counts.yielded + counts.incomplete + counts.dropped,
        0
    );
    assert_eq!(counts.guard_blocked_frames, 0);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert_eq!(clip.wake_score, 0.90);
    let expected: Vec<_> = input[start..end]
        .iter()
        .flat_map(|&level| std::iter::repeat_n(level, FRAME_SAMPLES))
        .collect();
    assert_eq!(clip.rms, nexa_audiod::dsp::frame_rms(&expected));
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.into_iter().flat_map(f32::to_le_bytes))
    );
    clip.leading_speech_cut
}

#[tokio::test]
async fn mark_only_the_cut_for_one_or_two_missing_frames_including_a_late_quiet_peak() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for n in 1..=2 {
            let old = &[OLD; 2][..n];
            assert!(trial(old, &[FRESH; 4], OWN).await);
            assert!(trial(old, &[FRESH, FRESH, FRESH, FRESH, QUIET], PAUSED).await);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn no_veto_on_quiet_low_energy_noise_or_an_independent_restart() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for old in [&[][..], &[0.005], &[-OLD], &[OLD, QUIET]] {
            assert!(!trial(old, &[FRESH; 4], OWN).await);
        }
        let restart = [FRESH, FRESH, QUIET, FRESH, FRESH];
        assert!(!trial(&[OLD], &restart, OWN).await);
        let late = [FRESH, FRESH, FRESH, FRESH, QUIET, QUIET];
        assert!(!trial(&[OLD], &late, PAUSED).await);
    })
    .await
    .unwrap();
}
