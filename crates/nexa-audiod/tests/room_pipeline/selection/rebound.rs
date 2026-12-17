//! AR23. A short drop in the background during the body of a synthetic
//! command is invisible to both pre-trigger floors. Compare two mixtures
//! with identical per-frame energy but opposite best signal/noise ratios.
//! No claim about a physical AGC, VAD, distance or downstream action.
use super::*;
use nexa_audiod::dsp::{NoiseFloorTracker, frame_rms};
use nexa_audiod::endpoint::PostWakeEndpoint;

const ROOMS: [&str; 2] = ["living", "hall"];
const W0: usize = 128;
const BODY: usize = 20;
const CLOSE: usize = W0 + BODY + 8;
const TOTAL: usize = CLOSE + 4; // include the standby poll and its fence

#[derive(Debug, Clone, Copy)]
enum Mix {
    Rebound,
    Held,
    Peer,
}

impl Mix {
    // (probe, background) in S16 units. There are exactly 93 low + 32 high
    // idle observations in A before W0. No quiet sample exposes the dip.
    fn components(self, i: usize) -> (i32, i32) {
        let voiced = (W0 - 5..W0 - 2).contains(&i) || (W0..=W0 + BODY).contains(&i);
        match self {
            Self::Peer => (if voiced { 672 } else { 0 }, 168),
            Self::Rebound if (W0 + 1..=W0 + BODY).contains(&i) => (696, 32),
            _ => (if voiced { 648 } else { 0 }, if i < 93 { 32 } else { 256 }),
        }
    }

    fn pcm(self) -> Arc<[f32]> {
        let mut pcm = Vec::with_capacity(TOTAL * FRAME_SAMPLES);
        let mut seed = 73_u32;
        for i in 0..TOTAL {
            let (tone, noise) = self.components(i);
            for j in 0..FRAME_SAMPLES / 2 {
                // Opposite signs make each pair's cross term exactly zero.
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let v = if j % 20 < 10 { tone } else { -tone };
                let n = if seed & 1 == 0 { noise } else { -noise };
                for x in [v + n, v - n] {
                    pcm.push(f32::from(i16::try_from(x).unwrap()) / 32768.);
                }
            }
        }
        pcm.into()
    }

    // Ratio of summed powers for ALL 24 voiced blocks, including the
    // shared name and W0. An oracle that knows the generated components.
    fn snr(self) -> f64 {
        let mut voice = 0;
        let mut noise = 0;
        for (v, n) in (0..TOTAL)
            .map(|i| self.components(i))
            .filter(|(v, _)| *v > 0)
        {
            voice += v * v;
            noise += n * n;
        }
        f64::from(voice) / f64::from(noise)
    }
}

fn metric(pcm: &[f32]) -> (f32, f32) {
    let frames = pcm.as_chunks::<FRAME_SAMPLES>().0;
    let mut tracker = NoiseFloorTracker::default();
    let mut idle = Vec::new();
    let peaks = frames
        .iter()
        .enumerate()
        .filter_map(|(i, f)| (Vad.speech_probability(f).unwrap() > 0.5).then_some(i));
    assert!(peaks.eq((W0 - 5..W0 - 2).chain(W0..=W0 + BODY)));
    for frame in &frames[..W0] {
        let rms = frame_rms(frame);
        if rms <= 0.01 {
            tracker.observe(rms);
            idle.push(rms);
        }
    }
    assert_eq!(idle.len(), 125);
    let floor = tracker.floor();
    assert!(idle[..93].iter().all(|r| *r == floor));
    let recent = idle[93];
    assert!(idle[93..].iter().all(|r| *r == recent));
    // W0 through the end of speech have a single, sustained RMS. Compare
    // using the present denominator and the hypothetical recent one. These
    // fixture calculations never enter the black-box RoomPipeline.
    let rms = frame_rms(&frames[W0]);
    assert!(frames[W0..=W0 + BODY].iter().all(|f| frame_rms(f) == rms));
    let level = rms / PostWakeEndpoint::new(floor).level_threshold();
    (level, level * (floor / recent))
}

#[test]
fn the_two_floor_metrics_cannot_distinguish_the_better_recording() {
    let [rebound, held, peer] = [Mix::Rebound, Mix::Held, Mix::Peer].map(Mix::pcm);
    for (i, (a, b)) in rebound
        .as_chunks::<FRAME_SAMPLES>()
        .0
        .iter()
        .zip(held.as_chunks::<FRAME_SAMPLES>().0)
        .enumerate()
    {
        assert_eq!(a != b, (W0 + 1..=W0 + BODY).contains(&i));
        assert_eq!(frame_rms(a), frame_rms(b));
    }
    let (old, recent) = metric(&rebound);
    let (other, unchanged) = metric(&peer);
    assert_eq!(metric(&held), (old, recent));
    assert_eq!(old, 8. * recent);
    assert_eq!(other, unchanged);
    assert!(old > std::f32::consts::SQRT_2 * other);
    assert!(other > std::f32::consts::SQRT_2 * recent);
    assert!(Mix::Rebound.snr() > 2. * Mix::Peer.snr());
    assert!(Mix::Peer.snr() > 2. * Mix::Held.snr());
    eprintln!(
        "AR23 old={old} recent={recent} peer={other} power_snr={:?}",
        [Mix::Rebound, Mix::Held, Mix::Peer].map(Mix::snr)
    );
}

struct Source(Arc<[f32]>, mpsc::Receiver<usize>);

impl CaptureSource for Source {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut sink: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(i) = self.1.recv().await {
            for frame in [i, i + 1] {
                sink.push(&self.0[frame * FRAME_SAMPLES..(frame + 1) * FRAME_SAMPLES])
                    .await
                    .unwrap();
            }
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Vad;
impl VadEngine for Vad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame_rms(samples) > 0.01 { 0.9 } else { 0.02 })
    }
}

struct Wake(Arc<AtomicUsize>);
impl WakeEngine for Wake {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        Ok(if self.0.fetch_add(1, Ordering::Release) == W0 {
            0.8
        } else {
            0.
        })
    }
}

async fn play(waves: [Arc<[f32]>; 2], first: usize, last: usize) -> (usize, bool) {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let workers = [0, 1].map(|slot| {
        let (tx, rx) = mpsc::channel(1);
        let seen = Arc::new(AtomicUsize::new(0));
        let pipe = RoomPipeline::new(
            &room(ROOMS[slot]),
            Source(waves[slot].clone(), rx),
            Vad,
            Wake(seen.clone()),
            0.4,
        )
        .with_arbiter(arbiter.clone());
        let task = tokio::spawn(pipe.run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown.clone(),
        ));
        (tx, seen, task)
    });
    // W0 and CLOSE are even. Entry to the next inference fences each
    // decision before the peer sees its batch. Only Tokio time is virtual.
    let guard = Instant::now() + Duration::from_secs(8);
    for i in (0..TOTAL).step_by(2) {
        tokio::time::advance(Duration::from_millis(160)).await;
        let next = if i < CLOSE { first } else { last };
        for slot in [next, 1 - next] {
            let (tx, seen, _) = &workers[slot];
            tx.send(i).await.unwrap();
            while seen.load(Ordering::Acquire) < i + 2 {
                assert!(Instant::now() < guard);
                tokio::task::yield_now().await;
            }
        }
    }
    let status = loop {
        let snapshot = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(snapshot.microphones.len(), 2);
        if snapshot.microphones.iter().all(|m| {
            let w = m.wake.as_ref().unwrap();
            w.published + w.yielded + w.no_speech + w.incomplete + w.dropped > 0
        }) {
            break snapshot;
        }
        assert!(Instant::now() < guard);
        tokio::task::yield_now().await;
    };
    let clip = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(!clip.uncontested_wake && !clip.leading_speech_cut && clip.follow_up_of.is_empty());
    assert_eq!(
        (clip.wake_score, clip.sample_rate, clip.capture_epoch),
        (0.8, 16000, 0)
    );
    let selected = ROOMS.iter().position(|id| *id == clip.room_id).unwrap();
    let expected = &waves[selected][(W0 - 15) * FRAME_SAMPLES..(CLOSE + 1) * FRAME_SAMPLES];
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.iter().copied().flat_map(f32::to_le_bytes))
    );
    for mic in status.microphones {
        let w = mic.wake.unwrap();
        let won = u64::from(mic.room_id == clip.room_id);
        assert_eq!((mic.frames_captured, mic.recoveries), (TOTAL as u64, 0));
        assert_eq!(
            (w.detected, w.selected, w.published, w.yielded),
            (1, won, won, 1 - won)
        );
        assert_eq!(
            (w.no_speech, w.incomplete, w.dropped, w.recovered),
            (0, 0, 0, 0)
        );
    }
    stop.send_replace(true);
    for (_, _, h) in workers {
        h.await.unwrap().unwrap();
    }
    assert_quiet(&mut stream).await;
    (selected, clip.ambiguous_source)
}

#[tokio::test(start_paused = true)]
async fn a_rebound_preserves_the_stronger_audio_without_assigning_the_room() {
    for mix in [Mix::Rebound, Mix::Held] {
        let a = mix.pcm();
        let b = Mix::Peer.pcm();
        let (mut chose_a, mut clear) = (0, 0);
        for slot in [0, 1] {
            for first in [0, 1] {
                for last in [0, 1] {
                    let waves = [0, 1].map(|i| if i == slot { a.clone() } else { b.clone() });
                    let (selected, ambiguous) = play(waves, first, last).await;
                    chose_a += usize::from(selected == slot);
                    clear += usize::from(!ambiguous);
                }
            }
        }
        eprintln!(
            "AR23 {mix:?} trials=8 chose_a={chose_a} chose_b={} clear={clear}",
            8 - chose_a
        );
        assert_eq!(clear, 0);
        if matches!(mix, Mix::Rebound) {
            assert_eq!(chose_a, 8);
        }
    }
}
