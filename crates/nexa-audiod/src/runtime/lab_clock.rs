//! AR413. Passive, per-room timing of the synthetic primary lane.
use std::time::Instant;

use tokio::sync::mpsc;

use super::PrimaryStep;

/// One completed primary observation. Sequence follows the room counter,
/// including any gaps. All times are on the same process monotonic clock.
#[derive(Debug, Clone, Copy)]
pub struct LabClockFrame {
    pub epoch: u64,
    pub sequence: u64,
    /// Original queue stamp, absent if alignment was lost.
    pub queued_at: Option<Instant>,
    /// Post-inference observation used for this frame's decision.
    pub observed_at: Instant,
    pub rms: f32,
    pub vad: f32,
    pub score: f32,
    pub speaking: bool,
    /// Primary endpoint dispatch before arbitration. Publication may still fail.
    pub dispatch_at: Option<Instant>,
}

impl LabClockFrame {
    pub(super) fn observe(mut self, tx: &mpsc::Sender<Self>, step: PrimaryStep) {
        self.dispatch_at =
            matches!(step, PrimaryStep::Capture(d) if d.dispatches()).then(Instant::now);
        let _ = tx.try_send(self);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::{
        capture_seal::{CaptureControl, CaptureState},
        dsp::FRAME_SAMPLES,
        endpoint::EndpointDecision,
        grpc::AudioService,
        hw::{amp::Ma1260, simulation::Simulation},
        ring::CaptureProducer,
        runtime::{RoomPipeline, SharedShadow},
        traits::{
            AudioError, CaptureCounters, CaptureSource, DisabledShadow, VadEngine, WakeEngine,
        },
    };
    use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
    use tokio::sync::watch;

    fn unqueued(sequence: u64) -> LabClockFrame {
        LabClockFrame {
            epoch: 7,
            sequence,
            queued_at: None,
            observed_at: Instant::now(),
            rms: 0.1,
            vad: 0.8,
            score: 0.6,
            speaking: true,
            dispatch_at: None,
        }
    }

    #[test]
    fn only_a_dispatch_marks_the_clock_and_missing_arrival_stays_missing() {
        let (tx, mut rx) = mpsc::channel(1);
        for step in [
            PrimaryStep::Idle,
            PrimaryStep::Started,
            PrimaryStep::Capture(EndpointDecision::Listening),
            PrimaryStep::Capture(EndpointDecision::NoSpeech),
            PrimaryStep::Capture(EndpointDecision::IncompleteAtMax),
            PrimaryStep::Capture(EndpointDecision::Complete),
        ] {
            let input = unqueued(91);
            input.observe(&tx, step);
            let end = Instant::now();
            let event = rx.try_recv().unwrap();
            assert_eq!((event.epoch, event.sequence), (7, 91));
            assert_eq!(event.observed_at, input.observed_at);
            assert_eq!(event.queued_at, None);
            assert!(event.speaking);
            if matches!(step, PrimaryStep::Capture(EndpointDecision::Complete)) {
                assert!((input.observed_at..=end).contains(&event.dispatch_at.unwrap()));
            } else {
                assert_eq!(event.dispatch_at, None);
            }
        }
    }

    #[test]
    fn saturated_channel_drops_without_retry_or_renumbering() {
        let (tx, mut rx) = mpsc::channel(1);
        unqueued(1).observe(&tx, PrimaryStep::Idle);
        unqueued(2).observe(&tx, PrimaryStep::Capture(EndpointDecision::Complete));
        assert_eq!(rx.try_recv().unwrap().sequence, 1);
        unqueued(3).observe(&tx, PrimaryStep::Started);
        assert_eq!(rx.try_recv().unwrap().sequence, 3);
        drop(rx);
        unqueued(4).observe(&tx, PrimaryStep::Idle);
    }

    // One idle frame, one trigger, six voiced frames, eight quiet frames
    // to dispatch, then one idle frame to fence the preceding observation.
    const LEVELS: [f32; 17] = [
        0., 0.125, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0., 0., 0., 0., 0., 0., 0., 0.,
        0.,
    ];

    struct Script;

    impl CaptureSource for Script {
        async fn start(&mut self) -> Result<(), AudioError> {
            Ok(())
        }

        async fn run(
            &mut self,
            mut producer: CaptureProducer,
            _: Arc<CaptureCounters>,
        ) -> Result<(), AudioError> {
            // One write dates every completed frame with the same arrival.
            let samples: Vec<_> = LEVELS
                .into_iter()
                .flat_map(|x| std::iter::repeat_n(x, FRAME_SAMPLES))
                .collect();
            producer.try_push(&samples).unwrap();
            drop(samples);
            std::future::pending().await
        }

        async fn stop(&mut self) -> Result<(), AudioError> {
            Ok(())
        }
    }

    impl VadEngine for Script {
        fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
            Ok(if pcm[0] > 0. { 0.95 } else { 0.01 })
        }
    }

    impl WakeEngine for Script {
        fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
            Ok(if pcm[0] == 0.125 { 0.8 } else { 0.02 })
        }
    }

    #[tokio::test]
    async fn primary_lane_reports_each_completed_frame_with_the_original_clocks() {
        let room = RoomDefinition {
            room_id: "lab".into(),
            name: "lab".into(),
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
        };
        let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
        control.acknowledge_resumed(0).unwrap();
        let epoch = control.running_epoch().unwrap();
        let service = AudioService::new(
            Arc::new(Mutex::new(control)),
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [],
        )
        .unwrap();
        let (stop, shutdown) = watch::channel(false);
        let (tx, mut rx) = mpsc::channel(LEVELS.len());
        let pipeline = RoomPipeline::new(&room, Script, Script, Script, 0.4);
        assert!(pipeline.processor.lab_clock.is_none());
        let start = Instant::now();
        let worker = tokio::spawn(pipeline.with_lab_clock(tx).run(
            Arc::new(service),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ));
        tokio::time::timeout(Duration::from_secs(5), async {
            let mut batch = None;
            for (i, level) in LEVELS.into_iter().enumerate() {
                let frame = rx.recv().await.unwrap();
                assert_eq!((frame.epoch, frame.sequence), (epoch, i as u64 + 1));
                let arrival = frame.queued_at.unwrap();
                assert_eq!(*batch.get_or_insert(arrival), arrival);
                assert!((start..=frame.observed_at).contains(&arrival));
                assert!(frame.observed_at <= Instant::now());
                assert_eq!(frame.rms, level);
                assert_eq!(frame.vad, if (1..=7).contains(&i) { 0.95 } else { 0.01 });
                assert_eq!(frame.score, if i == 1 { 0.8 } else { 0.02 });
                assert!(!frame.speaking);
                if i == 15 {
                    assert!(
                        (frame.observed_at..=Instant::now()).contains(&frame.dispatch_at.unwrap())
                    );
                } else {
                    assert_eq!(frame.dispatch_at, None);
                }
            }
            stop.send_replace(true);
            worker.await.unwrap().unwrap();
            assert!(rx.recv().await.is_none());
        })
        .await
        .unwrap();
    }
}
