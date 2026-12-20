//! LP154-N. Exercise the real room state machine with synthetic FT97 input.
//! Replays do not estimate latency, recognition or real microphone quality.
//! A successful comparison also requires independent validation of both
//! orders and of each slot digest by the caller.
use super::*;
use futures_util::FutureExt;
use nexa_proto::v1::AudioUtterance;
use serde_json::{Value, json};

#[path = "frozen_levels/protocol.rs"]
mod protocol;
#[path = "frozen_levels/tests.rs"]
mod tests;
use protocol::{Bank, Slot};

struct Feed(Arc<Slot>);
impl CaptureSource for Feed {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        for frame in self.0.pcm.as_chunks::<FRAME_SAMPLES>().0 {
            producer
                .push(frame)
                .await
                .map_err(|_| AudioError::Unavailable)?;
        }
        // Closing here would cancel the endpoint under measurement.
        std::future::pending().await
    }
    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Frozen {
    slot: Arc<Slot>,
    index: usize,
    completed: Arc<AtomicUsize>,
}

impl Frozen {
    fn advance(&mut self, samples: &[f32]) -> [f32; 4] {
        let start = self.index * FRAME_SAMPLES;
        assert!(
            self.slot.pcm.get(start..start + FRAME_SAMPLES) == Some(samples),
            "inference input misaligned"
        );
        let score = self.slot.scores[self.index];
        self.index += 1;
        score
    }
}
impl VadEngine for Frozen {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let vad = self.advance(samples)[0];
        self.completed.store(self.index, Ordering::Release);
        Ok(vad)
    }
}
impl WakeEngine for Frozen {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(self.advance(samples)[2])
    }
    fn additional_score(&self) -> Option<f32> {
        let index = self.index.checked_sub(1).unwrap();
        assert_eq!(self.completed.fetch_add(1, Ordering::AcqRel), index);
        // FT97 recorded a zero for a missing reading. Never infer that a
        // zero proves a model ran, or use this stub for runtime estimates.
        Some(self.slot.scores[index][3])
    }
}

struct Observer(Arc<Slot>);
impl ShadowStt for Observer {
    fn additional_only(&self) -> bool {
        true
    }
    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        // Only the verifier sees 320 ms of silence on either side. Bind
        // its unpadded input to the exact interval on the public stream.
        const PAD: usize = 4 * FRAME_SAMPLES;
        assert!(samples.len() > 2 * PAD);
        assert!(
            samples[..PAD]
                .iter()
                .chain(&samples[samples.len() - PAD..])
                .all(|v| v.to_bits() == 0)
        );
        let body = &samples[PAD..samples.len() - PAD];
        let Some(start) = position(&self.0, body) else {
            panic!("unbound secondary");
        };
        Ok(format!("synthetic {start} {}", start + body.len()))
    }
}

fn position(slot: &Slot, samples: &[f32]) -> Option<usize> {
    // The five-second cap can end 40 ms into the last 80 ms frame.
    // Only the start must be a frame boundary. Bind every final sample.
    if samples.is_empty() || !samples.len().is_multiple_of(FRAME_SAMPLES / 2) {
        return None;
    }
    let mut hits = (0..=slot.pcm.len().checked_sub(samples.len())?)
        .step_by(FRAME_SAMPLES)
        .filter(|&n| slot.pcm[n..n + samples.len()] == *samples);
    let first = hits.next()?;
    hits.next().is_none().then_some(first)
}

fn interval(slot: &Slot, u: &AudioUtterance) -> (usize, usize) {
    assert_eq!(u.sample_rate, 16_000);
    assert!(u.pcm_f32le.len().is_multiple_of(4));
    let samples: Vec<_> = u
        .pcm_f32le
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let Some(start) = position(slot, &samples) else {
        panic!("missing or ambiguous interval");
    };
    (start, start + samples.len())
}

fn clip(slot: &Slot, u: AudioUtterance) -> Value {
    let (start, end) = interval(slot, &u);
    match u.kind() {
        UtteranceKind::Command => assert!(u.parakeet_shadow_text.is_empty()),
        UtteranceKind::MultiRateWake => {
            assert!(u.parakeet_shadow_text == format!("synthetic {start} {end}"))
        }
        _ => panic!("unexpected kind"),
    }
    assert!(u.follow_up_of.is_empty());
    json!({
        "start":start, "end":end, "matches":1,
        "kind":u.kind, "score":u.wake_score, "rms":u.rms,
        "solo":u.uncontested_wake, "ambiguous":u.ambiguous_source,
        "leading_speech_cut":u.leading_speech_cut,
    })
}

async fn run(slot: Arc<Slot>, enabled: bool) -> Value {
    let (_, service) = services();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: false,
        }))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let frames = slot.scores.len();
    let complete = [Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0))];
    let [vad, bank] = complete.clone().map(|completed| Frozen {
        slot: slot.clone(),
        index: 0,
        completed,
    });
    let pipe = RoomPipeline::new(&room("escritorio"), Feed(slot.clone()), vad, bank, 0.4);
    let pipe = if enabled {
        pipe.with_quiet_context()
    } else {
        pipe
    };
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(Observer(slot.clone()))),
        shutdown,
    ));
    let mut clips = vec![];
    let mut settled = false;
    let mut followups = 0;
    let mut parents = std::collections::HashSet::new();
    let mut disputed_since = None;
    let counts = loop {
        assert!(!worker.is_finished(), "early shutdown");
        let state = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        if let Some(r) = state.microphones.first() {
            assert_eq!(r.recoveries, 0);
            if let Some(w) = r.wake {
                let complete = r.frames_captured as usize == frames
                    && complete.iter().all(|v| v.load(Ordering::Acquire) == frames)
                    && w.selected <= w.published + w.dropped
                    && w.published as usize == clips.len();
                // A drop can precede selection. Allow a final verification
                // (1.8 s) and quiet proof (1.5 s) to finish when in doubt.
                // A publication of either kind must have been selected.
                let done = if complete && w.selected > w.published {
                    disputed_since.get_or_insert_with(Instant::now).elapsed()
                        >= Duration::from_millis(3500)
                } else {
                    disputed_since = None;
                    complete && w.selected == w.published
                };
                if done && settled {
                    break w;
                }
                settled = done;
            }
        }
        tokio::select! {
            event=events.next()=>{
                let u=event.unwrap().unwrap();
                if u.kind()==UtteranceKind::FollowUp{
                    assert!(!u.follow_up_of.is_empty() && parents.remove(&u.follow_up_of));
                    assert!(u.parakeet_shadow_text.is_empty());
                    interval(&slot,&u);
                    followups+=1;
                }
                else {
                    if u.kind()==UtteranceKind::Command{
                        assert!(!u.utterance_id.is_empty() && parents.insert(u.utterance_id.clone()));
                    }
                    clips.push(clip(&slot,u));
                }
                settled=false;
            }
            _=tokio::time::sleep(Duration::from_millis(2))=>{}
        }
    };
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(complete.iter().all(|v| v.load(Ordering::Acquire) == frames));
    assert!(events.next().now_or_never().is_none(), "late delivery");
    let after = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let r = &after.microphones[0];
    assert_eq!(r.recoveries, 0);
    assert_eq!(r.frames_captured as usize, frames);
    // The last guard observation is published on drop if there is no next
    // frame. Include it in coverage, but reject any late routing decision.
    let closed = r.wake.unwrap();
    let guard_total = |w: nexa_proto::v1::WakeCounters| {
        w.guard_normal_frames + w.guard_strict_frames + w.guard_cooldown_frames
    };
    assert_eq!(guard_total(closed), frames as u64);
    assert!(guard_total(closed) - guard_total(counts) <= 1);
    let voice = closed.guard_normal_voice_frames
        + closed.guard_strict_voice_frames
        + closed.guard_cooldown_voice_frames;
    assert_eq!(
        voice as usize,
        slot.scores.iter().filter(|row| row[0] >= 0.5).count()
    );
    let mut expected = counts;
    expected.guard_normal_frames = closed.guard_normal_frames;
    expected.guard_strict_frames = closed.guard_strict_frames;
    expected.guard_cooldown_frames = closed.guard_cooldown_frames;
    expected.guard_normal_voice_frames = closed.guard_normal_voice_frames;
    expected.guard_strict_voice_frames = closed.guard_strict_voice_frames;
    expected.guard_cooldown_voice_frames = closed.guard_cooldown_voice_frames;
    assert_eq!(closed, expected, "late decision");
    json!({
        "enabled":enabled,
        "detected":counts.detected, "selected":counts.selected, "published":counts.published,
        "dropped":counts.dropped,"no_speech":counts.no_speech, "incomplete":counts.incomplete,
        "guard":counts.guard_blocked_frames,"followups":followups,"clips":clips,
    })
}

#[tokio::test]
#[ignore = "LP154: sealed synthetic FT97 stream only"]
async fn frozen_bank() {
    let order = match std::env::var("NEXA_LP154_ORDER").as_deref() {
        Ok("ab") => [false, true],
        Ok("ba") => [true, false],
        _ => panic!("missing LP154 order"),
    };
    let (bytes, receipt) = protocol::verified(std::io::stdin().lock()).unwrap();
    let mut input = bytes.as_slice();
    println!(
        "\nLP154 SOURCE {receipt} {}",
        std::env::var("NEXA_LP154_ORDER").unwrap()
    );
    let mut bank = Bank::open(&mut input).unwrap();
    let mut n = 0;
    while let Some(slot) = bank.next(&mut input).unwrap() {
        let mut arms = vec![];
        for enabled in order {
            let result = tokio::time::timeout(Duration::from_secs(15), run(slot.clone(), enabled))
                .await
                .unwrap();
            arms.push(result);
        }
        let row =
            json!({"i":slot.index,"bytes_sha256":slot.seal,"frames":slot.scores.len(),"arms":arms});
        println!("\nLP154 {row}");
        n += 1;
    }
    println!("LP154 END {n}");
}
