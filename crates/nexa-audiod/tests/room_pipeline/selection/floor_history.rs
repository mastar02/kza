//! AR22: take the synthetic AR21 histories through both recording and delivery.
//! Only the input, wake, VAD and shadow are doubles. The room label belongs
//! to the generator. No device response or physical command is inferred.
use super::*;
use nexa_audiod::dsp::frame_rms;
use nexa_proto::v1::AudioUtterance;
use tokio::time::advance;

const ROOMS: [&str; 2] = ["living", "hall"];
const W0: usize = 131;
const END: usize = W0 + 17; // exclusive: 8 voiced and 8 quiet after W0
const TOTAL: usize = END + 3; // fence, poll a standby, fence again

#[derive(Clone, Copy, Debug)]
enum Change {
    Step,
    Ramp,
}

impl Change {
    fn pair(self, speaker: usize, stale: bool) -> [Option<Signal>; 2] {
        let distant = match self {
            Self::Step => 4,
            Self::Ramp => 8,
        };
        [0, 1].map(|i| {
            Some(Signal {
                ratio: if i == speaker { 15 } else { distant },
                history: (stale && i != speaker).then_some(self),
            })
        })
    }
}

#[derive(Clone, Copy)]
struct Signal {
    ratio: i32,
    history: Option<Change>,
}

impl Signal {
    // Same orthogonal S16 probe and sign sequence as AR21 at unit gain.
    // Every difference ends before frame 33; the retained clip starts at 116.
    fn frame(self, i: usize) -> [f32; FRAME_SAMPLES] {
        let noise = match self.history {
            Some(Change::Step) if i < 26 => 24,
            Some(Change::Ramp) if i < 26 => 64,
            Some(Change::Ramp) if i < 33 => 64 + 16 * i32::try_from(i - 25).unwrap(),
            _ => 192,
        };
        let voiced = (W0 - 8..W0 - 2).contains(&i) || (W0..=W0 + 8).contains(&i);
        let tone = if voiced { self.ratio * 192 } else { 0 };
        let mut state = u32::try_from(i + 1).unwrap();
        let mut pcm = [0.; FRAME_SAMPLES];
        for (j, pair) in pcm.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let n = if state >> 31 == 0 { noise } else { -noise };
            let v = if j % 20 < 10 { tone } else { -tone };
            for (slot, sample) in pair.iter_mut().zip([v + n, v - n]) {
                *slot = f32::from(i16::try_from(sample).unwrap()) / 32768.;
            }
        }
        pcm
    }
}

struct Feed(Signal, mpsc::Receiver<usize>);

impl CaptureSource for Feed {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut next = 0;
        while let Some(end) = self.1.recv().await {
            assert!((next + 1..=next + 2).contains(&end));
            for i in next..end {
                sink.push(&self.0.frame(i)).await.unwrap();
            }
            next = end;
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Voice;
impl VadEngine for Voice {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame_rms(samples) > 0.01 { 0.9 } else { 0.02 })
    }
}

struct Trigger(Arc<AtomicUsize>);
impl WakeEngine for Trigger {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let i = self.0.fetch_add(1, Ordering::Release);
        Ok(if i == W0 { 0.8 } else { 0. })
    }
}

async fn play(signals: [Option<Signal>; 2], first: usize, closing: usize) -> AudioUtterance {
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let shared = WakeArbiter::default();
    let n = signals.iter().flatten().count();
    let workers = [0, 1].map(|i| {
        signals[i].map(|signal| {
            let (tx, rx) = mpsc::channel(1);
            let seen = Arc::new(AtomicUsize::new(0));
            let pipe = RoomPipeline::new(
                &room(ROOMS[i]),
                Feed(signal, rx),
                Voice,
                Trigger(seen.clone()),
                0.4,
            )
            .with_arbiter(shared.clone());
            let task = tokio::spawn(pipe.run(
                service.clone(),
                Arc::new(SharedShadow::new(SilentShadowStub)),
                shutdown.clone(),
            ));
            (tx, seen, task)
        })
    });

    // Frames 131,147 each start a two-frame batch. Entry into inference for
    // the second proves the first was fully processed before releasing its
    // peer. The PCM and virtual cadence never change with the processing order.
    // The native arrival/decision clocks still run on accelerated wall time.
    let start = tokio::time::Instant::now();
    let guard = Instant::now() + Duration::from_secs(8);
    for end in (1..=TOTAL).step_by(2) {
        advance(Duration::from_millis(if end == 1 { 80 } else { 160 })).await;
        let leader = if end > END { closing } else { first };
        for i in [leader, 1 - leader] {
            let Some((tx, seen, _)) = &workers[i] else {
                continue;
            };
            tx.send(end).await.unwrap();
            while seen.load(Ordering::Acquire) < end {
                assert!(Instant::now() < guard, "inference stalled at {end}");
                tokio::task::yield_now().await;
            }
        }
    }
    assert_eq!(start.elapsed(), Duration::from_millis(80 * TOTAL as u64));
    let snapshot = loop {
        let status = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(status.microphones.len(), n);
        if status.microphones.iter().all(|m| {
            let w = m.wake.as_ref().unwrap();
            w.yielded + w.published + w.dropped + w.no_speech + w.incomplete > 0
        }) {
            break status;
        }
        assert!(Instant::now() < guard, "pending disposition");
        tokio::task::yield_now().await;
    };
    assert_eq!(
        snapshot
            .microphones
            .iter()
            .map(|m| m.wake.as_ref().unwrap().published)
            .sum::<u64>(),
        1
    );
    let clip = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let selected = ROOMS.iter().position(|id| *id == clip.room_id).unwrap();
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.uncontested_wake, n == 1);
    assert!(clip.follow_up_of.is_empty() && !clip.leading_speech_cut);
    assert_eq!(
        (clip.sample_rate, clip.capture_epoch, clip.wake_score),
        (16_000, 0, 0.80)
    );
    assert_eq!(clip.pcm_f32le.len(), 32 * FRAME_SAMPLES * 4);
    // Require the exact stationary clip for the selected physical microphone,
    // including both boundaries. Different microphones have different PCM.
    let expected = Signal {
        history: None,
        ..signals[selected].unwrap()
    };
    assert!(
        clip.pcm_f32le.iter().copied().eq((W0 - 15..END)
            .flat_map(|i| expected.frame(i))
            .flat_map(f32::to_le_bytes))
    );
    for mic in snapshot.microphones {
        let w = mic.wake.unwrap();
        let won = u64::from(mic.room_id == clip.room_id);
        assert_eq!((mic.frames_captured, mic.recoveries), (TOTAL as u64, 0));
        assert_eq!(
            (w.detected, w.selected, w.published, w.yielded),
            (1, won, won, 1 - won)
        );
        assert_eq!(
            (w.dropped, w.no_speech, w.incomplete, w.recovered),
            (0, 0, 0, 0)
        );
    }
    stop.send_replace(true);
    for (_, _, handle) in workers.into_iter().flatten() {
        handle.await.unwrap().unwrap();
    }
    assert_quiet(&mut stream).await;
    clip
}

#[tokio::test(start_paused = true)]
async fn absent_peer_exposes_the_same_clip_from_each_history() {
    for change in [Change::Step, Change::Ramp] {
        for speaker in 0..2 {
            let single = |stale| {
                let mut pair = change.pair(speaker, stale);
                pair[speaker] = None;
                play(pair, 0, 1)
            };
            let stable = single(false).await;
            let stale = single(true).await;
            assert_eq!(stable.room_id, ROOMS[1 - speaker]);
            assert_eq!(stale.room_id, stable.room_id);
            assert!(stale.pcm_f32le == stable.pcm_f32le);
            assert!(!stale.ambiguous_source && !stable.ambiguous_source);
        }
    }
}

async fn matrix(change: Change, stale: bool) -> (usize, usize, usize) {
    let (mut near, mut uncertain, mut wrong) = (0, 0, 0);
    for (speaker, id) in ROOMS.iter().enumerate() {
        for first in 0..2 {
            for closing in 0..2 {
                let clip = play(change.pair(speaker, stale), first, closing).await;
                if clip.ambiguous_source {
                    uncertain += 1;
                } else if clip.room_id == *id {
                    near += 1;
                } else {
                    wrong += 1;
                }
            }
        }
    }
    eprintln!("AR22 {change:?} stale={stale} near={near} ambiguous={uncertain} wrong={wrong}");
    (near, uncertain, wrong)
}

#[tokio::test(start_paused = true)]
async fn both_stationary_contrasts_keep_a_clear_speaker_in_either_room() {
    for change in [Change::Step, Change::Ramp] {
        assert_eq!(matrix(change, false).await, (8, 0, 0));
    }
}

// Every run must still publish exactly one intact primary. Either select
// the known speaker or preserve the utterance with an ambiguous origin.
#[tokio::test(start_paused = true)]
async fn the_step_cannot_give_the_distant_microphone_a_clear_origin() {
    assert_eq!(matrix(Change::Step, true).await, (0, 8, 0));
}

#[tokio::test(start_paused = true)]
async fn the_ramp_cannot_give_the_distant_microphone_a_clear_origin() {
    assert_eq!(matrix(Change::Ramp, true).await, (0, 8, 0));
}
