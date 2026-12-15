//! Synthetic XVF capture. No ALSA, USB, speaker or on-disk samples.

use super::*;

#[derive(Default)]
pub(super) struct Events {
    starts: AtomicUsize,
    stops: AtomicUsize,
    pub(super) reboots: AtomicUsize,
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

    async fn reboot(&mut self) -> Result<(), AudioError> {
        assert_eq!(
            self.1.starts.load(Ordering::Relaxed),
            self.1.stops.load(Ordering::Relaxed)
        );
        self.1.reboots.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

#[derive(Debug, Copy, Clone)]
enum Wave {
    Dc(f32),
    Repeated,
    Quiet,
    Clipping,
}

impl Wave {
    fn frame(self, i: usize) -> [f32; FRAME_SAMPLES] {
        let mut block = match self {
            Self::Dc(value) => return [value; FRAME_SAMPLES],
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

struct Frames(mpsc::Receiver<(Wave, usize)>);

impl CaptureSource for Frames {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        while let Some((wave, frames)) = self.0.recv().await {
            for i in 0..frames {
                let block = wave.frame(i);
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
    tx: mpsc::Sender<(Wave, usize)>,
    events: Arc<Events>,
    stop: watch::Sender<bool>,
    workers: tokio::task::JoinHandle<()>,
}

impl Rig {
    fn start(vad: impl VadEngine + 'static, wake: impl WakeEngine + 'static) -> Self {
        let (control, service) = services();
        let (stop, shutdown) = watch::channel(false);
        let (tx, rx) = mpsc::channel(4);
        let events = Arc::new(Events::default());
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
        self.tx.send((wave, count)).await.unwrap();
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
            rig.send(wave, 2).await;
            while rig.events.reboots.load(Ordering::Relaxed) == 0 {
                assert!(
                    rig.status().await.frames_captured < 76,
                    "missed frozen input {wave:?}"
                );
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            assert_eq!(rig.status().await.frames_captured, 75);
            while rig.events.starts.load(Ordering::Relaxed) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            rig.send(Wave::Quiet, 80).await;
            wait_for_frames(&rig.service, 155).await;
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
            rig.send(wave, 75).await;
            while rig.events.starts.load(Ordering::Relaxed) < i + 2 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(rig.events.reboots.load(Ordering::Relaxed), (i + 1).min(4));
        }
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
