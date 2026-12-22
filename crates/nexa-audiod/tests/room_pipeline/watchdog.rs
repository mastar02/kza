//! Synthetic XVF capture. No ALSA, USB, speaker or on-disk samples.

use super::*;
use std::sync::atomic::AtomicBool;

#[path = "watchdog/held_read.rs"]
mod held_read;
#[path = "watchdog/twins.rs"]
mod twins;

#[derive(Default)]
pub(super) struct Events {
    starts: AtomicUsize,
    stops: AtomicUsize,
    pub(super) reboots: AtomicUsize,
    allow_recovery: AtomicBool,
    pub(super) checks: AtomicUsize,
    veto_first: AtomicUsize,
    held: Mutex<Option<held_read::Pins>>,
    attempts: Mutex<Vec<tokio::time::Instant>>,
}

impl Events {
    pub(super) fn unmuted() -> Self {
        Self {
            allow_recovery: AtomicBool::new(true),
            ..Self::default()
        }
    }
}

#[tonic::async_trait]
impl DspProbe for Events {
    async fn read_azimuth(&self) -> Option<f32> {
        None
    }

    async fn unmuted_for_recovery(&self) -> bool {
        self.checks.fetch_add(1, Ordering::Relaxed);
        let held = self.held.lock().unwrap().take();
        if let Some(pins) = held {
            pins.answer().await;
        }
        self.allow_recovery.load(Ordering::Relaxed)
    }
}

pub(super) struct Mic<S>(pub(super) S, pub(super) Arc<Events>);

impl<S: CaptureSource> CaptureSource for Mic<S> {
    async fn start(&mut self) -> Result<(), AudioError> {
        self.1.starts.fetch_add(1, Ordering::Relaxed);
        self.0.start().await
    }

    async fn run(
        &mut self,
        producer: CaptureProducer,
        counters: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        self.0.run(producer, counters).await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        self.0.stop().await?;
        self.1.stops.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn supports_dead_isoch_watchdog(&self) -> bool {
        true
    }

    fn dsp_probe(&self) -> Option<Arc<dyn DspProbe>> {
        Some(self.1.clone())
    }

    async fn reboot(&mut self, permit: RecoveryPermit) -> Result<bool, AudioError> {
        assert!(permit());
        assert_eq!(
            self.1.starts.load(Ordering::Relaxed),
            self.1.stops.load(Ordering::Relaxed)
        );
        let mut attempts = self.1.attempts.lock().unwrap();
        attempts.push(tokio::time::Instant::now());
        if attempts.len() <= self.1.veto_first.load(Ordering::Relaxed) {
            return Ok(false);
        }
        self.1.reboots.fetch_add(1, Ordering::Relaxed);
        Ok(true)
    }
}

#[derive(Debug, Copy, Clone)]
enum Wave {
    Dc(f32),
    Fragment(f32, usize),
    Repeated,
    Quiet,
    Clipping,
    TwinTone(bool),
}

impl Wave {
    fn frame(self, i: usize) -> [f32; FRAME_SAMPLES] {
        let mut block = match self {
            Self::Dc(value) | Self::Fragment(value, _) => return [value; FRAME_SAMPLES],
            Self::TwinTone(shifted) => return twins::tone(shifted),
            Self::Repeated => return std::array::from_fn(|j| (j % 13) as f32 * 0.001 - 0.006),
            Self::Quiet => [0.; FRAME_SAMPLES],
            Self::Clipping => std::array::from_fn(|j| if j % 17 < 9 { 0.999 } else { -1. }),
        };
        // Same RMS, one varying bit in the very last sample. Even the
        // quietest non-zero 16-bit signal must break a repetition streak.
        block[FRAME_SAMPLES - 1] = (if i.is_multiple_of(2) { 1. } else { -1. }) / 32768.;
        block
    }
}

struct Frames(mpsc::Receiver<Option<(Wave, usize)>>);

impl CaptureSource for Frames {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some(input) = self.0.recv().await {
            let (wave, frames) = input.ok_or(AudioError::Unavailable)?;
            for i in 0..frames {
                let block = wave.frame(i);
                if let Wave::Fragment(_, samples) = wave {
                    assert!((1..FRAME_SAMPLES).contains(&samples));
                    producer.try_push(&block[..samples]).unwrap();
                    continue;
                }
                // Different boundaries in successive frames, with a
                // one-sample tail and wraparound of the SPSC queue.
                for chunk in block.chunks(if i.is_multiple_of(2) { 319 } else { 1279 }) {
                    producer
                        .push(chunk)
                        .await
                        .map_err(|_| AudioError::Unavailable)?;
                    tokio::task::yield_now().await;
                }
            }
        }
        Ok(())
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Rig {
    service: Arc<AudioService<Ma1260, Simulation>>,
    control: Arc<Mutex<CaptureControl>>,
    tx: mpsc::Sender<Option<(Wave, usize)>>,
    events: Arc<Events>,
    stop: watch::Sender<bool>,
    workers: tokio::task::JoinHandle<()>,
}

impl Rig {
    fn start(vad: impl VadEngine + 'static, wake: impl WakeEngine + 'static) -> Self {
        let (control, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (tx, rx) = mpsc::channel(4);
        let events = Arc::new(Events::unmuted());
        let mic = Mic(Frames(rx), events.clone());
        let worker = RoomPipeline::new(&room("living"), mic, vad, wake, 0.4);
        let handle = tokio::spawn(worker.run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown.clone(),
        ));
        let coordinator = tokio::spawn(run_capture_control(control.clone(), shutdown));
        let workers = tokio::spawn(async {
            handle.await.unwrap().unwrap();
            coordinator.await.unwrap().unwrap();
        });
        Self {
            service,
            control,
            tx,
            events,
            stop,
            workers,
        }
    }

    async fn send(&self, wave: Wave, count: usize) {
        self.tx.send(Some((wave, count))).await.unwrap();
    }

    async fn status(&self) -> nexa_proto::v1::MicrophoneRoomStatus {
        self.service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones
            .remove(0)
    }

    async fn health(&self) -> String {
        self.service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .detail
    }

    async fn stop(self) {
        self.stop.send_replace(true);
        self.workers.await.unwrap();
    }
}

#[tokio::test]
async fn a_live_muted_or_unverified_stream_must_not_be_closed_reset_or_polled_repeatedly() {
    tokio::time::timeout(Duration::from_secs(7), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.events.allow_recovery.store(false, Ordering::Relaxed);
        let mut stream = rig
            .service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
                include_ambient: true,
            }))
            .await
            .unwrap()
            .into_inner();
        for (i, wave) in [Wave::Dc(0.), Wave::Dc(1. / 32768.), Wave::Repeated]
            .into_iter()
            .enumerate()
        {
            rig.send(wave, 160).await;
            wait_for_frames(&rig.service, i as u64 * 160 + 1).await;
            while rig.events.reboots.load(Ordering::Relaxed) == 0
                && rig.status().await.frames_captured < (i as u64 + 1) * 160
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0, "{wave:?}");
            assert_eq!(rig.events.stops.load(Ordering::Relaxed), 0, "{wave:?}");
        }
        rig.send(Wave::Quiet, 12).await;
        wait_for_frames(&rig.service, 492).await;
        let faults = rig.status().await.signal_faults.unwrap();
        // Three distinct frozen runs. Zero and +1 LSB share one near-zero run.
        assert_eq!(faults.frozen, 3 * (160 - 74));
        assert_eq!(faults.near_zero, 320 - 74);
        assert_eq!(faults.clipping, 0);
        assert_eq!(rig.events.starts.load(Ordering::Relaxed), 1);
        assert_eq!(rig.events.checks.load(Ordering::Relaxed), 3);
        let health = rig.health().await;
        for field in [
            "capture_zero_runs=1",
            "capture_dc_runs=1",
            "capture_repeated_runs=1",
            "watchdog_reboots=0",
        ] {
            assert!(health.contains(field), "{health}");
        }
        assert_quiet(&mut stream).await;
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_changed_block_discards_an_already_successful_freeze_check() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.send(Wave::Repeated, 75).await;
        while rig.events.checks.load(Ordering::Relaxed) == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        rig.send(Wave::Quiet, 80).await;
        wait_for_frames(&rig.service, 155).await;
        assert_eq!(rig.events.checks.load(Ordering::Relaxed), 1);
        assert_eq!(rig.events.stops.load(Ordering::Relaxed), 0);
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn receiving_complete_silent_frames_is_not_a_failed_start() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Simulation, Simulation);
        for i in 1..=3 {
            rig.send(Wave::Dc(0.), 2).await;
            wait_for_frames(&rig.service, i * 2).await;
            rig.tx.send(None).await.unwrap();
            while rig.events.starts.load(Ordering::Relaxed) <= i as usize {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
        // An input which disconnects immediately after a silent burst
        // still reopens. It can recover without a hardware operation.
        rig.send(Wave::Quiet, 12).await;
        wait_for_frames(&rig.service, 18).await;
        assert_eq!(rig.events.starts.load(Ordering::Relaxed), 4);
        assert_eq!(rig.events.checks.load(Ordering::Relaxed), 0);
        assert!(rig.events.attempts.lock().unwrap().is_empty());
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn transport_loss_after_silent_frames_counts_only_disconnected_sessions() {
    tokio::time::timeout(Duration::from_secs(12), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.send(Wave::Dc(0.), 2).await;
        wait_for_frames(&rig.service, 2).await;
        for i in 1..=4 {
            // End the first silent stream, then tear down three streams
            // without a single completed frame.
            rig.tx.send(None).await.unwrap();
            while rig.events.starts.load(Ordering::Relaxed) <= i {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(
                rig.events.reboots.load(Ordering::Relaxed),
                usize::from(i == 4)
            );
        }
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test(start_paused = true)]
async fn persistent_start_failures_report_the_full_budget_once() {
    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Log {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let entries = Log::default();
    let sink = entries.clone();
    let reporter = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || sink.clone())
        .finish();
    let _guard = tracing::subscriber::set_default(reporter);
    tokio::time::timeout(Duration::from_secs(240), async {
        let rig = Rig::start(Simulation, Simulation);
        for _ in 0..33 {
            rig.tx.send(None).await.unwrap();
        }
        while rig.events.starts.load(Ordering::Relaxed) < 34 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 4);
        rig.stop().await;
    })
    .await
    .unwrap();
    let bytes = entries.0.lock().unwrap();
    let warnings = std::str::from_utf8(&bytes)
        .unwrap()
        .matches("watchdog reboot rate limit reached")
        .count();
    assert_eq!(warnings, 1);
}

#[tokio::test(start_paused = true)]
async fn vetoed_reboots_back_off_without_spending_the_hardware_budget() {
    tokio::time::timeout(Duration::from_secs(300), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.events.veto_first.store(4, Ordering::Relaxed);
        // Generate absent transports, not zero PCM. The first four positive
        // diagnoses fail their last pin check, then the interlock clears.
        for _ in 0..40 {
            rig.tx.send(None).await.unwrap();
        }
        while rig.events.starts.load(Ordering::Relaxed) < 41 {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let attempts = rig.events.attempts.lock().unwrap().clone();
        assert_eq!(attempts.len(), 8, "{attempts:?}");
        eprintln!(
            "probe_offsets_ms={:?}",
            attempts
                .iter()
                .map(|at| (*at - attempts[0]).as_millis())
                .collect::<Vec<_>>()
        );
        for (window, minimum) in attempts.windows(2).zip([5, 10, 20, 40]) {
            assert!(window[1] - window[0] >= Duration::from_secs(minimum));
        }
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 4);
        assert!(rig.health().await.contains("watchdog_reboots=4"));
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn repeated_pcm_or_nonzero_dc_reboot_after_75_whole_frames() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for (wave, detail) in [
            (Wave::Dc(1. / 32768.), "capture_dc_runs=1"),
            (Wave::Dc(-0.0625), "capture_dc_runs=1"),
            (Wave::Repeated, "capture_repeated_runs=1"),
        ] {
            let rig = Rig::start(Simulation, Simulation);
            rig.send(wave, 74).await;
            wait_for_frames(&rig.service, 74).await;
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
            rig.send(wave, 1).await;
            while rig.events.checks.load(Ordering::Relaxed) == 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            assert_eq!(rig.status().await.frames_captured, 75);
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
            // The read-only preflight cannot authorize itself. A further
            // identical block is required before leaving the PCM stream.
            rig.send(wave, 1).await;
            while rig.events.starts.load(Ordering::Relaxed) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            rig.send(Wave::Quiet, 80).await;
            wait_for_frames(&rig.service, 156).await;
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 1);
            assert_eq!(rig.status().await.recoveries, 1);
            let health = rig.health().await;
            assert!(
                health.contains(detail) && health.contains("watchdog_reboots=1"),
                "{health}"
            );
            rig.stop().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn brief_repetitions_variable_clipping_and_quiet_pcm_never_reboot() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Simulation, Simulation);
        for (wave, n) in [
            (Wave::Quiet, 160),
            (Wave::Repeated, 74),
            (Wave::Dc(0.002), 74),
            (Wave::Repeated, 74),
            (Wave::Clipping, 160),
        ] {
            rig.send(wave, n).await;
        }
        wait_for_frames(&rig.service, 542).await;
        let faults = rig.status().await.signal_faults.unwrap();
        assert_eq!(faults.clipping, 160 - 74);
        assert_eq!(faults.near_zero, 160 - 74);
        assert_eq!(faults.frozen, 0);
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
        assert_eq!(rig.status().await.recoveries, 0);
        let health = rig.health().await;
        assert!(health.contains("capture_clipping_runs=1"), "{health}");
        assert!(health.contains("capture_repeated_runs=0") && health.contains("capture_dc_runs=0"));
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn signal_faults_survive_reopen_and_mute_without_inheriting_streaks() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.send(Wave::Clipping, 74).await;
        wait_for_frames(&rig.service, 74).await;
        assert_eq!(rig.status().await.signal_faults, Some(Default::default()));
        rig.send(Wave::Clipping, 1).await;
        wait_for_frames(&rig.service, 75).await;
        let first = rig.status().await;
        assert_eq!(first.frames_captured, 75);
        assert_eq!(first.signal_faults.unwrap().clipping, 1);

        rig.tx.send(None).await.unwrap();
        rig.send(Wave::Clipping, 74).await;
        wait_for_frames(&rig.service, 149).await;
        let reopened = rig.status().await;
        assert_eq!(reopened.recoveries, 1);
        assert_eq!(reopened.signal_faults, first.signal_faults);

        rig.control.lock().unwrap().set_muted(true, 0).unwrap();
        while !rig.control.lock().unwrap().status().total_mute_confirmed {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let muted = rig.status().await;
        assert_eq!(muted.frames_captured, 149);
        assert_eq!(muted.signal_faults, first.signal_faults);
        rig.control.lock().unwrap().set_muted(false, 1).unwrap();
        rig.send(Wave::Clipping, 75).await;
        wait_for_frames(&rig.service, 224).await;
        let resumed = rig.status().await;
        assert_eq!(resumed.frames_captured, 224);
        assert_eq!(resumed.signal_faults.unwrap().clipping, 2);
        assert_eq!(resumed.recoveries, 1);
        assert_eq!(rig.events.checks.load(Ordering::Relaxed), 0);
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn mute_and_shutdown_retire_pending_freeze_evidence() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Simulation, Simulation);
        rig.send(Wave::Repeated, 74).await;
        wait_for_frames(&rig.service, 74).await;
        rig.control.lock().unwrap().set_muted(true, 0).unwrap();
        while !rig.control.lock().unwrap().status().total_mute_confirmed {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        rig.control.lock().unwrap().set_muted(false, 1).unwrap();
        rig.send(Wave::Repeated, 74).await;
        wait_for_frames(&rig.service, 148).await;
        assert_eq!(rig.events.starts.load(Ordering::Relaxed), 2);
        let events = rig.events.clone();
        rig.stop().await;
        assert_eq!(events.reboots.load(Ordering::Relaxed), 0);
        assert_eq!(events.stops.load(Ordering::Relaxed), 2);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn all_freeze_types_share_the_same_room_reboot_budget() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let rig = Rig::start(Simulation, Simulation);
        for (i, wave) in [
            Wave::Dc(-1.),
            Wave::Repeated,
            Wave::Dc(0.),
            Wave::Repeated,
            Wave::Dc(0.003),
        ]
        .into_iter()
        .enumerate()
        {
            rig.send(wave, 80).await;
            while rig.events.starts.load(Ordering::Relaxed) < (i + 2).min(5) {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), (i + 1).min(4));
        }
        while !rig.health().await.contains("capture_dc_runs=2") {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        assert_eq!(rig.events.checks.load(Ordering::Relaxed), 4);
        assert_eq!(rig.events.starts.load(Ordering::Relaxed), 5);
        let health = rig.health().await;
        for detail in [
            "capture_zero_runs=1",
            "capture_dc_runs=2",
            "capture_repeated_runs=2",
            "capture_clipping_runs=1",
            "watchdog_reboots=4",
        ] {
            assert!(health.contains(detail), "{health}");
        }
        rig.stop().await;
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_busy_turn_defers_recovery_and_a_changed_signal_cancels_it() {
    struct WakeAt(usize);
    impl WakeEngine for WakeAt {
        fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
            self.0 += 1;
            Ok(if self.0 == 70 { 0.9 } else { 0. })
        }
    }

    tokio::time::timeout(Duration::from_secs(5), async {
        let rig = Rig::start(Detector, WakeAt(0));
        rig.send(Wave::Dc(0.02), 82).await;
        wait_for_frames(&rig.service, 82).await;
        assert_eq!(rig.status().await.wake.unwrap().detected, 1);
        assert!(rig.health().await.contains("capture_dc_runs=1"));
        rig.send(Wave::Quiet, 32).await;
        wait_for_frames(&rig.service, 114).await;
        assert_eq!(rig.events.reboots.load(Ordering::Relaxed), 0);
        assert_eq!(rig.events.starts.load(Ordering::Relaxed), 1);
        rig.stop().await;
    })
    .await
    .unwrap();
}
