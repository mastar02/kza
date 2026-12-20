//! FT56-H. Keep the same mono PCM and move a single primary crossing.
//! Real ring, endpoint, election and subscriber. Synthetic VAD and wake
//! scores only. A publication says nothing about recognition or admission.

use super::*;
use futures_util::FutureExt;
use nexa_audiod::dsp::frame_rms;
use nexa_audiod::traits::DisabledShadow;

const FIRST: usize = 30; // 2.4 s of background in the clean control
const END: usize = FIRST + 25;
const CLOSE: usize = END + 8;
const FRAMES: usize = CLOSE + 3;
const QUIET: f32 = 32. / 32768.;
const HALF: usize = FRAME_SAMPLES / 2;

struct Input(Arc<[f32]>);

impl CaptureSource for Input {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut tick = tokio::time::interval(Duration::from_millis(80));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        for frame in self.0.as_chunks::<FRAME_SAMPLES>().0 {
            tick.tick().await;
            producer.push(frame).await.unwrap();
        }
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Crossing {
    input: Arc<[f32]>,
    index: usize,
    at: usize,
    score: f32,
}

impl WakeEngine for Crossing {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // Prove that even the subsequently omitted samples reached inference.
        let index = self.index;
        self.index += 1;
        let start = index * FRAME_SAMPLES;
        assert_eq!(samples, &self.input[start..start + FRAME_SAMPLES]);
        Ok(if index == self.at { self.score } else { 0. })
    }
}

struct Voice {
    lag: bool,
}

impl VadEngine for Voice {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // The half-frame attack can be marked immediately or one frame late.
        let at = if self.lag { 0 } else { FRAME_SAMPLES - 1 };
        Ok(if samples[at] > 0.01 { 0.95 } else { 0.02 })
    }
}

fn waveform(offset: usize, prior: &[usize]) -> Arc<[f32]> {
    let mut pcm = vec![QUIET; FRAMES * FRAME_SAMPLES];
    for &i in prior {
        pcm[i * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES].fill(0.0625);
    }
    for i in FIRST..END {
        // A distinct S16 code per frame makes each retained interval unique.
        let level = (1024 + i as i16) as f32 / 32768.;
        pcm[i * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES].fill(level);
    }
    pcm[FIRST * FRAME_SAMPLES..FIRST * FRAME_SAMPLES + offset].fill(QUIET);
    pcm.into()
}

async fn observe(
    pcm: &Arc<[f32]>,
    before: usize,
    lag: bool,
    score: f32,
    expected: Option<(usize, bool)>,
) {
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let at = FIRST + before;
    let worker = RoomPipeline::new(
        &room("escritorio"),
        Input(pcm.clone()),
        Voice { lag },
        Crossing {
            input: pcm.clone(),
            index: 0,
            at,
            score,
        },
        0.40,
    );
    let task = tokio::spawn(worker.run(
        service.clone(),
        Arc::new(SharedShadow::new(DisabledShadow)),
        shutdown,
    ));
    wait_for_frames(&service, FRAMES as u64).await;
    let state = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &state.microphones[0];
    assert_eq!((mic.frames_captured, mic.recoveries), (FRAMES as u64, 0));
    let counts = mic.wake.as_ref().unwrap();
    let n = u64::from(expected.is_some());
    assert_eq!(
        (counts.detected, counts.selected, counts.published),
        (n, n, n)
    );
    assert_eq!(
        counts.incomplete + counts.dropped + counts.recovered + counts.yielded,
        0
    );
    if let Some((kept, cut)) = expected {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert_eq!(clip.wake_score, score);
        assert!(clip.uncontested_wake && !clip.ambiguous_source);
        assert!(clip.follow_up_of.is_empty() && clip.channels.is_none());
        assert!(clip.audio_start_bound_unix_ms > 0);
        assert_eq!(clip.leading_speech_cut, cut);
        let from = (at - kept) * FRAME_SAMPLES;
        let through = CLOSE * FRAME_SAMPLES;
        assert!(
            clip.pcm_f32le.iter().copied().eq(pcm[from..through]
                .iter()
                .copied()
                .flat_map(f32::to_le_bytes)),
            "before={before} lag={lag} kept={kept}"
        );
        let attack = FIRST * FRAME_SAMPLES;
        let offset = pcm[attack..].iter().position(|x| *x > QUIET).unwrap();
        let lost = from.saturating_sub(attack + offset);
        let prior = pcm[..attack].iter().any(|x| *x > QUIET);
        println!(
            "FT56-H prior={prior} offset={offset} lag={lag} before={before} kept={kept} lost={lost} cut={cut}"
        );
        let decision = &pcm[(at - 15) * FRAME_SAMPLES..through];
        assert_eq!(clip.rms.to_bits(), frame_rms(decision).to_bits());
    }
    stop.send_replace(true);
    task.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none());
}

#[tokio::test]
async fn a_single_voiced_frame_before_the_ordinary_boundary_is_lost_without_a_cut_mark() {
    let full = waveform(0, &[]);
    let half = waveform(HALF, &[]);
    // Crossing 15 keeps the attack. At 16 only one voiced frame precedes
    // the boundary, and the quiet frame before it defeats the two-loud-frame
    // bridge. At 17 two voiced frames qualify, plus four quiet frames.
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(
            observe(&full, 15, false, 0.55, Some((15, false))),
            observe(&full, 16, false, 0.55, Some((15, false))),
            observe(&full, 17, false, 0.55, Some((21, false))),
            observe(&half, 15, false, 0.55, Some((15, false))),
            observe(&half, 16, false, 0.55, Some((15, false))),
            observe(&half, 17, false, 0.55, Some((21, false))),
            observe(&half, 16, true, 0.55, Some((15, false))),
            observe(&half, 17, true, 0.55, Some((21, false))),
            observe(&half, 16, false, 0.39, None),
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn shifting_the_same_boundary_can_also_change_a_conversation_veto() {
    // A prior clause outside the entire 24-frame PCM history still vetoes.
    let clause = waveform(HALF, &[12, 13, 14, 15]);
    // One quiet frame interrupts a burst. At 16, the three omitted voiced
    // frames veto the crop. Recomputing the guard at a one-frame earlier
    // boundary would see only two and erase the original veto.
    let burst = waveform(0, &[FIRST - 4, FIRST - 2, FIRST - 1]);
    tokio::time::timeout(Duration::from_secs(15), async {
        tokio::join!(
            observe(&clause, 16, false, 0.55, Some((15, true))),
            observe(&burst, 15, false, 0.55, Some((15, false))),
            observe(&burst, 16, false, 0.55, Some((15, true))),
        );
    })
    .await
    .unwrap();
}
