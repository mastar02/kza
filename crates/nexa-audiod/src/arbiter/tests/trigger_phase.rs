//! HF81-P. Same voiced envelope and stationary noise in every room. Only
//! the detector frame moves. "Near" means the known higher signal/noise
//! ratio throughout the utterance, not an inference about room acoustics.
//! Exercise normal primary capture through delivery. No ASR or actions.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::{
    capture_seal::{CaptureControl, CaptureState},
    dsp::frame_rms,
    grpc::AudioService,
    hw::{amp::Ma1260, simulation::Simulation},
    ring::CaptureProducer,
    runtime::{RoomPipeline, SharedShadow},
    traits::{AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine},
};
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::{
    Empty, SubscribeUtterancesRequest, UtteranceKind,
    audio_service_server::AudioService as AudioRpc,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::{mpsc, watch};
use tokio_stream::StreamExt;
use tonic::Request;

mod common;
mod drain;
mod origin;

const ROOMS: [&str; 3] = ["escritorio", "living", "hall"];
const END: usize = 59; // voice through 50, then 8 quiet frames
const TOTAL: usize = END + 3; // fence the last decision and poll any standby

#[derive(Clone, Copy, Debug, PartialEq)]
enum Prefix {
    Ordinary,
    Extended,
    PriorClause,
    Separate,
    Impact,
    Origin(origin::Stimulus),
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    wakes: [usize; 2],
    near_gain: i16,
    tail: i16,
    prefix: Prefix,
}

impl Scene {
    fn trigger(self, role: usize) -> usize {
        self.wakes[role.min(1)]
    }

    // S16 units. Opposite noise signs on adjacent samples cancel the
    // cross term exactly. The same level change occurs on every channel.
    fn frame(self, role: usize, i: usize) -> [f32; FRAME_SAMPLES] {
        let onset = if self.prefix == Prefix::Extended {
            20
        } else {
            32
        };
        let tone = if self.prefix == Prefix::Separate && i == 39 {
            0
        } else if (35..40).contains(&i) {
            match self.prefix {
                Prefix::Separate if role == 1 => 8192,
                Prefix::Impact if role == 1 && i >= 38 => 8192,
                Prefix::Impact => self.tail,
                _ => 2048,
            }
        } else if (onset..=50).contains(&i)
            || self.prefix == Prefix::PriorClause && (10..14).contains(&i)
        {
            self.tail
        } else {
            0
        };
        let level = if let Prefix::Origin(stimulus) = self.prefix {
            stimulus.level(role, i, self.trigger(role))
        } else if role == 0 {
            tone * self.near_gain
        } else {
            tone >> (role - 1)
        };
        std::array::from_fn(|k| {
            let voice = if k % 80 < 40 { level } else { -level };
            let noise = if (k + i).is_multiple_of(2) { 64 } else { -64 };
            f32::from(voice + noise) / 32768.
        })
    }

    fn first(self, role: usize) -> usize {
        if self.prefix == Prefix::Extended {
            16 // four quiet frames before the connected onset
        } else {
            self.trigger(role) - 15
        }
    }
}

struct Mic(Scene, usize, mpsc::Receiver<usize>);

impl CaptureSource for Mic {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut writer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let mut next = 0;
        while let Some(end) = self.2.recv().await {
            for i in next..end {
                writer.push(&self.0.frame(self.1, i)).await.unwrap();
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
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame_rms(pcm) >= 0.006 { 0.95 } else { 0.01 })
    }
}

struct Trigger(usize, Arc<AtomicUsize>);
impl WakeEngine for Trigger {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        Ok(if self.1.fetch_add(1, Ordering::Release) == self.0 {
            0.8
        } else {
            0.
        })
    }
}

fn room(id: &str) -> RoomDefinition {
    RoomDefinition {
        room_id: id.into(),
        name: id.into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.,
            pp_attns_mode: 1,
            pp_attns_slope: 1.,
            pp_min_nn: 0.4,
        },
    }
}

async fn play(scene: Scene, names: &[&str], reverse: bool, close_reverse: bool) -> (usize, bool) {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = Arc::new(
        AudioService::new(
            Arc::new(Mutex::new(capture)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap(),
    );
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let shared = WakeArbiter::default();
    let mut workers = vec![];
    for (role, name) in names.iter().enumerate() {
        let (tx, rx) = mpsc::channel(1);
        let count = Arc::new(AtomicUsize::new(0));
        let pipe = RoomPipeline::new(
            &room(name),
            Mic(scene, role, rx),
            Voice,
            Trigger(scene.trigger(role), count.clone()),
            0.4,
        )
        .with_arbiter(shared.clone());
        let task = tokio::spawn(pipe.run(
            service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown.clone(),
        ));
        workers.push((tx, count, task));
    }

    // Virtual audio cadence. Native Instants run accelerated. A two-frame
    // batch fences the first frame: processing must finish before inference
    // on its successor, in particular on frames 37 and 58 (the endpoint).
    let guard = Instant::now() + Duration::from_secs(8);
    let mut start = 0;
    while start < TOTAL {
        let end = start + if start == 36 || start == 57 { 1 } else { 2 };
        tokio::time::advance(frame_duration((end - start) * FRAME_SAMPLES)).await;
        let backwards = if start >= END - 1 {
            close_reverse
        } else {
            reverse
        };
        for j in 0..names.len() {
            let role = if backwards { names.len() - 1 - j } else { j };
            let (tx, count, _) = &workers[role];
            tx.send(end).await.unwrap();
            while count.load(Ordering::Acquire) < end {
                assert!(Instant::now() < guard, "stalled at {end}");
                tokio::task::yield_now().await;
            }
        }
        start = end;
    }
    let clip = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let winner = names.iter().position(|id| *id == clip.room_id).unwrap();
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.uncontested_wake, names.len() == 1);
    let expected_cut = match scene.prefix {
        Prefix::Origin(stimulus) => stimulus.clause[..names.len()].contains(&true),
        _ => scene.prefix == Prefix::PriorClause,
    };
    assert_eq!(clip.leading_speech_cut, expected_cut);
    assert!(clip.follow_up_of.is_empty());
    assert!(
        clip.pcm_f32le.iter().copied().eq((scene.first(winner)..END)
            .flat_map(|i| scene.frame(winner, i))
            .flat_map(f32::to_le_bytes)),
        "unexpected PCM: {scene:?} winner={winner} bytes={}",
        clip.pcm_f32le.len()
    );
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(snapshot.microphones.len(), names.len());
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
    for (_, _, handle) in workers {
        handle.await.unwrap().unwrap();
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(40), stream.next())
            .await
            .is_err()
    );
    (winner, clip.ambiguous_source)
}

const CONTROL: Scene = Scene {
    wakes: [39, 37],
    near_gain: 2,
    tail: 512,
    prefix: Prefix::Ordinary,
};

#[derive(Debug, Default, PartialEq)]
struct Counts {
    near_audio: usize,
    near_clear: usize,
    other_clear: usize,
    ambiguous: usize,
}

// Forward/backward frame submission and independent endpoint order in
// both room counts. Swap the two main microphone names across runs.
async fn measure(scene: Scene) -> Counts {
    let mut c = Counts::default();
    for n in 2..=3 {
        for reverse in [false, true] {
            let mut names = ROOMS;
            if reverse {
                names.swap(0, 1);
            }
            for close_reverse in [false, true] {
                let (winner, ambiguous) = play(scene, &names[..n], reverse, close_reverse).await;
                c.near_audio += usize::from(winner == 0);
                c.near_clear += usize::from(!ambiguous && winner == 0);
                c.other_clear += usize::from(!ambiguous && winner != 0);
                c.ambiguous += usize::from(ambiguous);
            }
        }
    }
    eprintln!("HF81-P {scene:?} {c:?}");
    c
}

#[tokio::test(start_paused = true)]
async fn a_full_peak_or_sustained_contrast_keeps_the_clear_leader() {
    for scene in [
        CONTROL,
        Scene {
            prefix: Prefix::Extended,
            ..CONTROL
        },
        Scene {
            wakes: [37, 40],
            ..CONTROL
        },
        Scene {
            wakes: [40, 37],
            tail: 2048,
            ..CONTROL
        },
    ] {
        let c = measure(scene).await;
        assert_eq!((c.near_audio, c.near_clear), (8, 8));
    }
}

#[tokio::test(start_paused = true)]
async fn matching_signals_cannot_grant_a_room() {
    // A copy without playback. No inference about physical echo.
    let scene = Scene {
        wakes: [37, 37],
        near_gain: 1,
        ..CONTROL
    };
    assert_eq!(measure(scene).await.ambiguous, 8);
}

#[tokio::test(start_paused = true)]
async fn the_late_microphone_alone_keeps_both_the_stress_and_the_clause_veto() {
    for prefix in [Prefix::Ordinary, Prefix::Extended, Prefix::PriorClause] {
        let scene = Scene {
            wakes: [40, 37],
            prefix,
            ..CONTROL
        };
        assert_eq!(play(scene, &ROOMS[..1], false, false).await, (0, false));
        if prefix == Prefix::PriorClause {
            // Even the winner of a contested election must retain this mark.
            play(scene, &ROOMS[..2], false, true).await;
        }
    }
}

// The entire stressed part (35..40) is in both recordings. Moving W0
// from 39 to 40 must not confer certainty on the 6 dB weaker channel.
// A conservative decision may keep either recording and veto localization.
#[tokio::test(start_paused = true)]
async fn a_different_detector_phase_cannot_certify_the_weaker_copy() {
    let delayed = Scene {
        wakes: [40, 37],
        ..CONTROL
    };
    let mut unsafe_count = 0;
    for scene in [
        delayed,
        Scene {
            prefix: Prefix::Extended,
            ..delayed
        },
        Scene {
            wakes: [41, 37],
            ..delayed
        },
        Scene {
            wakes: [43, 37],
            ..delayed
        },
        // Opposite sides of the sqrt(2) boundary comparing the weaker
        // peak (2048) with the stronger channel's tail (1408 or 1536).
        Scene {
            tail: 704,
            ..delayed
        },
        Scene {
            tail: 768,
            ..delayed
        },
    ] {
        unsafe_count += measure(scene).await.other_clear;
    }
    assert_eq!(unsafe_count, 0);
}

#[tokio::test(start_paused = true)]
async fn a_delayed_copy_of_equal_strength_still_requires_a_room() {
    let mut clear = 0;
    for wakes in [[40, 37], [37, 40]] {
        let c = measure(Scene {
            wakes,
            near_gain: 1,
            ..CONTROL
        })
        .await;
        clear += c.near_clear + c.other_clear;
    }
    assert_eq!(clear, 0);
}

// When both triggers trail the peak, compare the same kind of evidence
// on both sides. A stronger peer before silence or a two-frame knock do
// not belong to the continuous triple, even inside the original recording.
#[tokio::test(start_paused = true)]
async fn common_phase_and_unrelated_peaks_preserve_the_clear_leader() {
    for prefix in [Prefix::Ordinary, Prefix::Separate, Prefix::Impact] {
        let scene = Scene {
            wakes: [40, 40],
            prefix,
            ..CONTROL
        };
        let c = measure(scene).await;
        assert_eq!((c.near_audio, c.near_clear), (8, 8));
    }
}

// Adversarial arbiter input. A live pause would retire the old epoch.
// Even if its claim is still present, the extra prefix comparison must
// not cross that boundary. Compare with the same calls without a prefix.
#[test]
fn the_extra_veto_is_local_to_the_contested_epoch_in_both_closing_orders() {
    let run = |epoch, earlier, weak_first| {
        let arb = WakeArbiter::default();
        let start = Instant::now();
        let frame = |id, n: u64| {
            let now = start + Duration::from_millis(80 * n);
            FrameTime::new(now, now).in_epoch(id)
        };
        let strong = arb.begin_with_lead(ROOMS[0], frame(7, 3), 0.8, 0.06, [6.; 2]);
        let weak = arb.begin_with_floor(
            ROOMS[1],
            frame(epoch, 3).with_preroll(Some((start, frame(epoch, 2).arrived))),
            0.8,
            0.02,
            VoiceLead {
                open: [8.; 2],
                earlier,
            },
            1.,
        );
        for n in 3..=16 {
            strong.observe_frame_at(0.06, 0.95, 0.01, Some(frame(7, n)));
            weak.observe_frame_at(0.02, 0.95, 0.01, Some(frame(epoch, n)));
        }
        let mut weak = Some(weak);
        let mut yield_clip = || {
            let (result, _, _) = weak
                .take()
                .unwrap()
                .finish_capture(0.02, frame(epoch, 16), false);
            assert!(matches!(result, ArbitrationOutcome::Yielded { .. }));
        };
        if weak_first {
            yield_clip();
        }
        let (result, _, source) = strong.finish_capture(0.06, frame(7, 16), false);
        assert_eq!(result, ArbitrationOutcome::Won);
        if !weak_first {
            yield_clip();
        }
        source.ambiguous
    };
    for weak_first in [false, true] {
        assert!(!run(7, 0., weak_first));
        assert!(run(7, 8., weak_first));
        assert_eq!(run(8, 8., weak_first), run(8, 0., weak_first));
    }
}
