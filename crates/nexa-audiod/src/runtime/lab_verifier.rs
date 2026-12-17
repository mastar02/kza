//! VT2. Synthetic contention on one lab-owned verifier, without publication.

use super::*;
use crate::capture_seal::{CaptureControl, CaptureState};

/// Wall time covers one resolve, including queueing, but not the final drain.
/// Only a completed verification has text and a worker measurement.
pub struct LabBurst {
    pub elapsed_ns: u64,
    pub outcome: &'static str,
    pub text: String,
    pub worker_ms: Option<u32>,
}

impl std::fmt::Debug for LabBurst {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LabBurst")
            .field("elapsed_ns", &self.elapsed_ns)
            .field("outcome", &self.outcome)
            .field("worker_ms", &self.worker_ms)
            .finish_non_exhaustive()
    }
}

impl<S: ShadowStt + 'static> SharedShadow<S> {
    /// Supply four unpadded synthetic cuts in polling order. Call sequentially
    /// on a dedicated instance. No device, persisted gate or subscriber exists.
    pub async fn lab_burst(&self, samples: [Vec<f32>; 4]) -> Result<[LabBurst; 4], AudioError> {
        if samples
            .iter()
            .any(|s| s.is_empty() || !s.iter().all(|x| x.is_finite()))
        {
            return Err(AudioError::Rejected);
        }
        let mut control = CaptureControl::restore(CaptureState::default(), true)
            .map_err(|_| AudioError::Unavailable)?;
        control
            .acknowledge_resumed(0)
            .map_err(|_| AudioError::Unavailable)?;
        let (_open, shutdown) = watch::channel(false);
        let gate = CaptureGate {
            status: control.watch_status(),
            control: Arc::new(Mutex::new(control)),
            room_closed: shutdown.clone(),
            shutdown,
        };
        let epoch = gate.epoch().ok_or(AudioError::Unavailable)?;

        // Quiet arbitration is outside the verifier budget. Each synthetic
        // recording has its own idle arbiter and an already elapsed horizon.
        let now = Instant::now();
        let past = now
            .checked_sub(Duration::from_secs(2))
            .ok_or(AudioError::Unavailable)?;
        let mut recordings = samples.map(|samples| {
            let mut rec = Recording::new(UtteranceKind::MultiRateWake, 0.9);
            rec.samples = samples;
            rec
        });
        for rec in &mut recordings {
            let proof = WakeArbiter::default()
                .quiet_proof(past, Duration::ZERO)
                .filter(|proof| proof.through() <= now)
                .ok_or(AudioError::Unavailable)?;
            rec.quiet_proof = Some(proof);
        }
        let [a, b, c, d] = recordings;
        let call = |rec| self.lab_resolve(gate.clone(), epoch, rec);
        let (a, b, c, d) = tokio::join!(biased; call(a), call(b), call(c), call(d));
        // resolve may drop the blocking task's waiter at the deadline.
        // The worker itself keeps this single permit until it actually ends.
        // Drain even on an invalid result before propagating any errors.
        drop(
            self.permit
                .acquire()
                .await
                .map_err(|_| AudioError::Unavailable)?,
        );
        Ok([a?, b?, c?, d?])
    }

    async fn lab_resolve(
        &self,
        gate: CaptureGate,
        epoch: u64,
        recording: Recording,
    ) -> Result<LabBurst, AudioError> {
        let started = Instant::now();
        let result = self.resolve(gate, epoch, recording).await;
        let elapsed_ns =
            u64::try_from(started.elapsed().as_nanos()).map_err(|_| AudioError::Unavailable)?;
        let (outcome, text, worker_ms) = match result {
            Ok(Some(done)) => (
                "ok",
                done.text.map_err(|_| AudioError::Unavailable)?,
                Some(done.latency_ms),
            ),
            Err(failure @ (ShadowFailure::PermitTimeout | ShadowFailure::WorkerTimeout)) => {
                (failure.cause(), String::new(), None)
            }
            _ => return Err(AudioError::Unavailable),
        };
        Ok(LabBurst {
            elapsed_ns,
            outcome,
            text,
            worker_ms,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::traits::DisabledShadow;
    use std::sync::mpsc as sync;

    fn cuts() -> [Vec<f32>; 4] {
        [0.125, 0.25, 0.375, 0.5].map(|value| vec![value; FRAME_SAMPLES])
    }

    #[derive(Default)]
    struct Recorder(Vec<Vec<f32>>);

    impl ShadowStt for Recorder {
        fn additional_only(&self) -> bool {
            true
        }

        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            self.0.push(samples.to_vec());
            Ok(format!(" synthetic {} ", self.0.len()))
        }
    }

    #[tokio::test]
    async fn burst_preserves_order_and_applies_only_the_native_padding() {
        let shadow = SharedShadow::new(Recorder::default());
        let batch = shadow.lab_burst(cuts()).await.unwrap();
        let model = shadow.model.lock().unwrap();
        assert_eq!(model.0.len(), 4);
        for (i, (result, raw)) in batch.iter().zip(cuts()).enumerate() {
            let mut expected = vec![0.; 5120];
            expected.extend(raw);
            expected.resize(expected.len() + 5120, 0.);
            assert_eq!(model.0[i], expected);
            assert_eq!(result.outcome, "ok");
            assert_eq!(result.text, format!(" synthetic {} ", i + 1));
            assert!(!format!("{result:?}").contains("synthetic"));
            assert!(result.elapsed_ns > 0);
            assert!(result.elapsed_ns >= u64::from(result.worker_ms.unwrap()) * 1_000_000);
        }
        assert_eq!(shadow.permit.available_permits(), 1);
    }

    struct Block {
        started: sync::Sender<f32>,
        release: sync::Receiver<()>,
    }

    impl ShadowStt for Block {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            self.started.send(samples[5120]).unwrap();
            self.release.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok("too late".into())
        }
    }

    async fn pending(mut task: std::pin::Pin<&mut impl Future>) {
        std::future::poll_fn(|cx| {
            assert!(task.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await
    }

    #[tokio::test(start_paused = true)]
    async fn burst_charges_queue_time_and_drains_the_worker_after_timeout() {
        let (started, entered) = sync::channel();
        let (release, wait) = sync::channel();
        let shadow = SharedShadow::new(Block {
            started,
            release: wait,
        });
        let held = shadow.permit.try_acquire().unwrap();
        let batch = shadow.lab_burst(cuts());
        tokio::pin!(batch);
        pending(batch.as_mut()).await;
        tokio::time::advance(Duration::from_millis(1799)).await;
        pending(batch.as_mut()).await;
        assert!(entered.try_recv().is_err());
        drop(held);
        pending(batch.as_mut()).await;
        assert_eq!(entered.recv_timeout(Duration::from_secs(5)).unwrap(), 0.125);

        // Only 1ms of the original budget remains. All four resolves finish
        // before the worker does; the burst must still wait for the permit.
        tokio::time::advance(Duration::from_millis(2)).await;
        pending(batch.as_mut()).await;
        assert_eq!(shadow.permit.available_permits(), 0);
        release.send(()).unwrap();
        drop(release);
        let results = batch.await.unwrap();
        assert_eq!(
            results.each_ref().map(|r| r.outcome),
            [
                "worker_timeout",
                "permit_timeout",
                "permit_timeout",
                "permit_timeout"
            ]
        );
        assert!(
            results
                .iter()
                .all(|r| r.text.is_empty() && r.worker_ms.is_none())
        );
        assert!(entered.try_recv().is_err());
        assert_eq!(shadow.permit.available_permits(), 1);
    }

    struct Bad(bool);

    impl ShadowStt for Bad {
        fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
            if samples[5120] != 0.5 {
                return Ok("valid".into());
            }
            if self.0 {
                return Ok("  ".into());
            }
            Err(AudioError::Adapter("synthetic marker".into()))
        }
    }

    #[tokio::test]
    async fn no_partial_batch_or_timeout_for_other_failures() {
        for blank in [false, true] {
            let shadow = SharedShadow::new(Bad(blank));
            assert!(matches!(
                shadow.lab_burst(cuts()).await,
                Err(AudioError::Unavailable)
            ));
            assert_eq!(shadow.permit.available_permits(), 1);
        }
        let disabled = SharedShadow::new(DisabledShadow);
        assert!(disabled.lab_burst(cuts()).await.is_err());
        let shadow = SharedShadow::new(Recorder::default());
        let mut invalid = cuts();
        invalid[3][0] = f32::NAN;
        assert!(shadow.lab_burst(invalid).await.is_err());
        shadow.permit.close();
        assert!(shadow.lab_burst(cuts()).await.is_err());
        assert!(shadow.model.lock().unwrap().0.is_empty());
    }
}
