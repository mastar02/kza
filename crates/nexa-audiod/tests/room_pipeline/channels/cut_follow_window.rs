//! HF31. A cropped parent cannot lend context to a later utterance.
//! Check audiod publication only. Brain admission remains independent.
//! A real monotonic window, synthetic stereo samples and independent rooms.

use super::*;
use UtteranceKind::{Ambient, Command, FollowUp, MultiRateWake};
use futures_util::FutureExt;
use nexa_proto::v1::AudioUtterance;

const QUIET: i16 = 32;
const FIRST: i16 = 6144;
const SECOND: i16 = 8192;
const PULSE: i16 = -QUIET;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Prior {
    Absent,
    Intact,
    Cut,
    LateCut,
    LateIntact,
    // Identical to Cut except for a 120 ms test window, shorter than either gap.
    ShortWindow,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Hit {
    Neither,
    Below,
    Secondary,
    Primary,
}

struct Scores(Hit, f32);

impl WakeEngine for Scores {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let level = (samples[0] * 32768.) as i16;
        self.1 = if level == SECOND && matches!(self.0, Hit::Secondary | Hit::Primary) {
            0.95
        } else {
            0.
        };
        Ok(match level {
            PULSE => 0.99,
            FIRST => 0.55,
            SECOND if self.0 == Hit::Primary => 0.55,
            SECOND if matches!(self.0, Hit::Below | Hit::Secondary) => 0.39,
            _ => 0.,
        })
    }

    fn additional_score(&self) -> Option<f32> {
        Some(self.1)
    }
}

struct Verifier(Arc<AtomicUsize>);

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, _: &[f32]) -> Result<String, AudioError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok("verified".into())
    }
}

fn check_pcm(u: &mut AudioUtterance, paired: Option<usize>, levels: &[i16]) {
    assert_eq!(u.capture_epoch, 0);
    assert_eq!(u.sample_rate, 16_000);
    assert_eq!(u.room_id, "escritorio");
    assert!(!u.utterance_id.is_empty());
    assert_eq!(u.pcm_f32le.len(), levels.len() * FRAME_SAMPLES * 4);
    assert!(
        u.pcm_f32le.iter().copied().eq(levels
            .iter()
            .flat_map(|&v| (f32::from(v) / 32768.).to_le_bytes().repeat(FRAME_SAMPLES)))
    );
    let Some(active) = paired else {
        assert!(u.channels.is_none());
        return;
    };
    let channels = u.channels.take().unwrap();
    assert_eq!(channels.live_channel, Some(active as u32));
    let n = FRAME_SAMPLES as u64;
    let quiet = levels.iter().filter(|&&v| v == QUIET).count();
    let voice = levels.len() - quiet;
    assert_eq!(channels.voice_frames, voice as u32);
    assert_eq!(channels.background_frames, quiet as u32);
    let energy = levels
        .iter()
        .filter(|&&v| v != QUIET)
        .map(|&v| (v as u64).pow(2))
        .sum::<u64>();
    assert_eq!(channels.voice_energy[active], n * energy);
    assert_eq!(
        channels.background_energy[active],
        n * quiet as u64 * 32 * 32
    );
    assert_eq!(
        channels.voice_energy[1 - active],
        n * voice as u64 * 64 * 64
    );
    assert_eq!(
        channels.background_energy[1 - active],
        n * quiet as u64 * 64 * 64
    );
}

async fn run(
    prior: Prior,
    hit: Hit,
    gap: usize,
    active: usize,
    expected: UtteranceKind,
    ambient: bool,
) {
    let cut = matches!(prior, Prior::Cut | Prior::ShortWindow | Prior::LateCut);
    let late = matches!(prior, Prior::LateCut | Prior::LateIntact);
    let (held, trigger) = if late { (53, 57) } else { (17, 32) };
    let close = trigger + 1 + 6 + 8;
    let mut input = vec![QUIET; close + gap];
    if prior != Prior::Absent {
        if late {
            // LP3. The quiet false wake closes as NoSpeech after 32 frames.
            // A voiced final frame is lost. Only onset_debt::mark sees it.
            input[20] = PULSE;
            if cut {
                input[52] = 1024;
            }
        } else if cut {
            // Same 15 retained frames as Intact. Only the nine excluded
            // frames distinguish continuous speech from quiet.
            input[8..held].fill(3072);
        }
        input[held..trigger].fill(2048);
        input[trigger] = FIRST;
        input[trigger + 1..trigger + 7].fill(1536);
    }
    let start = input.len();
    input.extend([2048; 10]);
    input.push(SECOND);
    input.extend([2560; 8]);
    let end = input.len();
    // Eight quiet frames close non-wake speech. A secondary maturing on
    // frame 19 needs 1.2 s of quiet after it. Allow two more frames to drain.
    input.extend([QUIET; 17]);

    let (_, service) = services();
    let mut commands = subscribe(&service, false).await;
    let mut review = subscribe(&service, ambient).await;
    let paired = ambient.then_some(active);
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(4);
    let calls = Arc::new(AtomicUsize::new(0));
    let mut definition = room("escritorio");
    definition.mic_channel = active as u8;
    let mut pipeline = RoomPipeline::new(
        &definition,
        StereoSource { active, blocks },
        Detector,
        Scores(hit, 0.),
        0.4,
    );
    if prior == Prior::ShortWindow {
        pipeline = pipeline.with_follow_up_window(Duration::from_millis(120));
    }
    let worker = tokio::spawn(pipeline.run(
        service.clone(),
        Arc::new(SharedShadow::new(Verifier(calls.clone()))),
        shutdown,
    ));
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    for &v in &input {
        tick.tick().await;
        tx.send(([v, 64], 1)).await.unwrap();
    }
    wait_for_frames(&service, input.len() as u64).await;
    let mut parent = String::new();
    if prior != Prior::Absent {
        let mut first = review.next().await.unwrap().unwrap();
        assert_eq!(first.kind(), Command);
        assert_eq!(first.leading_speech_cut, cut);
        assert!(first.uncontested_wake && !first.ambiguous_source);
        assert!(first.follow_up_of.is_empty() && !first.utterance_id.is_empty());
        assert_eq!(first.wake_score, 0.55);
        check_pcm(&mut first, paired, &input[held..close]);
        assert!(commands.next().await.unwrap().unwrap() == first);
        parent = first.utterance_id;
    }
    if ambient || expected != Ambient {
        let mut u = review.next().await.unwrap().unwrap();
        let frames = u.pcm_f32le.len() / (4 * FRAME_SAMPLES);
        println!(
            "HF31 {prior:?}/{hit:?} gap={gap} ch={active} ambient={ambient} cut={cut} second={:?} frames={frames} linked={} verified={}",
            u.kind(),
            !u.follow_up_of.is_empty(),
            calls.load(Ordering::Relaxed)
        );
        assert_eq!(u.kind(), expected, "{prior:?}/{hit:?} gap={gap}");
        assert!(!u.leading_speech_cut && !u.ambiguous_source);
        assert_eq!(
            u.uncontested_wake,
            matches!(expected, Command | MultiRateWake)
        );
        assert_ne!(u.utterance_id, parent);
        let (prefix, tail, score, link) = match expected {
            Command if cut => (5, 8, 0.55, ""),
            Command => (5, 8, 0.55, parent.as_str()),
            MultiRateWake => (6, 15, 0.95, ""),
            FollowUp => (4, 0, 0., parent.as_str()),
            Ambient => (6, 0, 0., ""),
            _ => unreachable!(),
        };
        assert!(
            u.follow_up_of == link,
            "{prior:?}/{hit:?} gap={gap} wrong parent"
        );
        assert_eq!(u.wake_score, score);
        assert_eq!(
            u.parakeet_shadow_text,
            if expected == MultiRateWake {
                "verified"
            } else {
                ""
            }
        );
        check_pcm(&mut u, paired, &input[start - prefix..end + tail]);
        if expected != Ambient {
            assert!(commands.next().await.unwrap().unwrap() == u);
        }
    }
    let microphones = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = microphones.microphones[0].wake.as_ref().unwrap();
    let hits =
        u64::from(prior != Prior::Absent) + u64::from(matches!(expected, Command | MultiRateWake));
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (hits + u64::from(late), hits, hits, 0)
    );
    assert_eq!(
        (
            wake.no_speech,
            wake.incomplete,
            wake.yielded,
            wake.recovered
        ),
        (u64::from(late), 0, 0, 0)
    );
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(
        calls.load(Ordering::Relaxed),
        usize::from(expected == MultiRateWake)
    );
    assert!(
        commands.next().now_or_never().is_none(),
        "{prior:?}/{hit:?} gap={gap} unexpected ordinary publication"
    );
    assert!(review.next().now_or_never().is_none());
    if !ambient && expected == Ambient {
        println!(
            "HF31 {prior:?}/{hit:?} gap={gap} ch={active} ambient=false cut={cut} second=none"
        );
    }
}

#[tokio::test]
async fn hf31_cropped_wake_leaves_the_next_utterance_independent() {
    use Hit::*;
    use Prior::*;
    tokio::time::timeout(Duration::from_secs(16), async {
        let mut tasks = tokio::task::JoinSet::new();
        for (active, gap) in [(0, 8), (1, 12)] {
            for (prior, hit, expected) in [
                (Absent, Secondary, MultiRateWake),
                // A fresh hit must still pass the ordinary wake route. Without
                // one, only ambient subscribers may receive the second clip.
                (Cut, Secondary, MultiRateWake),
                (Intact, Secondary, FollowUp),
                (LateCut, Secondary, MultiRateWake),
                (LateIntact, Secondary, FollowUp),
                (ShortWindow, Secondary, MultiRateWake),
                (Cut, Primary, Command),
                (Intact, Primary, Command),
                (LateCut, Primary, Command),
                (LateIntact, Primary, Command),
                // Same subthreshold primary score (0.39), no secondary hit.
                (Absent, Below, Ambient),
                (Cut, Below, Ambient),
                (LateCut, Below, Ambient),
                (LateIntact, Below, FollowUp),
                (Absent, Neither, Ambient),
                (Cut, Neither, Ambient),
                (Intact, Neither, FollowUp),
                (ShortWindow, Neither, Ambient),
            ] {
                tasks.spawn(run(prior, hit, gap, active, expected, true));
            }
            // No ambient demand. Ordinary subscribers never receive Ambient.
            for (prior, expected) in [
                (Absent, Ambient),
                (Cut, Ambient),
                (Intact, FollowUp),
                (ShortWindow, Ambient),
            ] {
                tasks.spawn(run(prior, Neither, gap, active, expected, false));
            }
        }
        let mut failures = 0;
        while let Some(result) = tasks.join_next().await {
            failures += usize::from(result.is_err());
        }
        assert_eq!(failures, 0);
    })
    .await
    .unwrap();
}

#[tokio::test]
#[ignore = "HF31 real 12 s follow-up expiry at 80 ms per synthetic frame"]
async fn hf31_secondary_returns_after_the_default_window_expires() {
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(
            run(Prior::Cut, Hit::Secondary, 160, 0, MultiRateWake, true),
            run(Prior::Cut, Hit::Neither, 160, 1, Ambient, true),
        );
    })
    .await
    .unwrap();
}

#[path = "cut_follow_window/handoff.rs"]
mod handoff;
