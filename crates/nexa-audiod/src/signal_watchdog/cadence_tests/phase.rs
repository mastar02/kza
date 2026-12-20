//! HF65. Observe FreezeCheck only. A witness still requires the room, output
//! and hardware checks. No USB operation, recovery permit or restart here.
//! hw/alsa.rs requests 20 ms periods but forwards each nonempty read as-is.
//! These are possible synthetic read sizes, not measurements of an XVF.

use super::*;
use crate::channel_comparison::Floor;
use crate::ring::{CaptureConsumer, CaptureProducer};

const N: usize = FRAME_SAMPLES;
const PERIOD: usize = 320;
const MINUTE: usize = 750;

struct Reply {
    muted: bool,
    done: Notify,
}

#[tonic::async_trait]
impl DspProbe for Reply {
    async fn read_azimuth(&self) -> Option<f32> {
        None
    }

    async fn unmuted_for_recovery(&self) -> bool {
        self.done.notify_one();
        !self.muted
    }
}

struct Stream {
    tx: CaptureProducer,
    rx: CaptureConsumer,
    probe: Arc<Reply>,
    check: FreezeCheck,
    watch: SignalWatchdog,
    totals: SignalFaultFrames,
    read_at: Instant,
    frame: [f32; N],
    filled: usize,
    pending_at_frame: usize,
    compare: bool,
    idle: bool,
    frames: usize,
    pairs: usize,
    calls: Vec<usize>,
    witness: Option<usize>,
}

impl Stream {
    fn new(muted: bool) -> Self {
        let (tx, rx) = capture_ring_with_frames(24);
        let probe = Arc::new(Reply {
            muted,
            done: Notify::new(),
        });
        Self {
            tx,
            rx,
            check: FreezeCheck::new(Some(probe.clone())),
            probe,
            watch: SignalWatchdog::default(),
            totals: SignalFaultFrames::default(),
            read_at: Instant::now(),
            frame: [0.; N],
            filled: 0,
            pending_at_frame: 0,
            compare: false,
            idle: true,
            frames: 0,
            pairs: 0,
            calls: Vec::new(),
            witness: None,
        }
    }

    // Preserve the producer's clock. The consumer spends 1 ms on each
    // complete frame and always drains the ring before the next write.
    async fn push(&mut self, samples: usize, last: i16) {
        assert!(self.witness.is_none());
        assert!((1..=N).contains(&samples));
        self.read_at += Duration::from_secs(1) / SAMPLE_RATE * samples as u32;
        advance(self.read_at - Instant::now()).await;
        let mut raw = [[0_i16, 512_i16]; N];
        raw[samples - 1][0] = last;
        let mut mono = [0.; N];
        mono[samples - 1] = f32::from(last) / 32768.;
        let before = self.tx.stereo_snapshot(Some(401));
        self.tx
            .try_push_compared(&mono[..samples], raw[..samples].as_flattened(), 0, before)
            .unwrap();

        // process_frames services reads before GPIO. It cannot take a
        // completion while filling a partial frame, even on an empty ring.
        while self.rx.pending_samples() > 0 {
            let (n, same) = self
                .rx
                .read_comparing(&mut self.frame[self.filled..], self.compare)
                .await;
            assert!(n > 0);
            self.compare = same;
            self.filled += n;
            if self.rx.discard_if_discontinuous().unwrap().is_some() {
                self.check.clear();
                self.watch = SignalWatchdog::default();
                self.filled = 0;
                self.compare = false;
                continue;
            }
            if self.filled < N {
                continue;
            }
            self.filled = 0;
            self.compare = true;
            self.frames += 1;
            self.pending_at_frame = self.rx.pending_samples();
            assert!(self.rx.take_arrival().is_some());
            let pair = self.rx.take_channels(self.tx.comparison_generation());
            let frozen = self
                .watch
                .capture(&self.frame, same, &mut self.totals, true);
            if let Some(pair) = pair {
                assert_eq!(pair.floor(self.watch.at_floor()), Floor::StrongPeer);
                self.pairs += 1;
            }
            if let Some(signal) = frozen {
                assert_eq!(signal, FrozenSignal::Zeros);
                let start = self.check.task.is_empty();
                let pending = self
                    .check
                    .on_capture(signal, self.idle, &mut self.rx, &self.frame);
                if let Some(count) = pending {
                    assert!(self.rx.live_at(count));
                    self.witness = Some(self.frames);
                    return;
                }
                if start && !self.check.task.is_empty() {
                    self.calls.push(self.frames);
                    // Fence a prompt synthetic answer before the next write.
                    // Only the real watchdog can consume it.
                    self.probe.done.notified().await;
                    assert_eq!(Instant::now(), self.read_at);
                }
            } else {
                self.check.clear();
            }
            advance(Duration::from_millis(1)).await;
        }
        if self.filled == 0 {
            assert!(self.rx.between_live_frames());
            assert!(
                FreezeCheck::completed(Some(&mut self.check))
                    .await
                    .is_none()
            );
        }
    }

    // Only the final read is shorter. Never discard the pending prefix.
    async fn align(&mut self, width: usize) {
        let last = width - self.filled;
        for _ in 1..N / width {
            self.push(width, 0).await;
        }
        self.push(last, 0).await;
        assert_eq!((self.filled, self.pending_at_frame), (0, 0));
    }

    async fn frames(&mut self, count: usize, width: usize) {
        assert!(N.is_multiple_of(width));
        let phase = self.filled;
        for _ in 0..count {
            let before = self.frames;
            for _ in 0..N / width {
                self.push(width, 0).await;
            }
            assert_eq!(self.frames, before + 1);
            assert_eq!(self.pending_at_frame, phase);
            // Recovery leaves the complete, verified tail on the ring.
            if self.witness.is_some() {
                assert_eq!(self.filled, 0);
                assert_eq!(self.rx.pending_samples(), phase);
            } else {
                assert_eq!(self.filled, phase);
                assert_eq!(self.rx.pending_samples(), 0);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn a_persistent_offset_is_checked_after_two_whole_shifted_periods() {
    assert_eq!((RUN_FRAMES, N, SAMPLE_RATE), (75, 1280, 16_000));
    for (width, offset) in [
        (320, 0),
        (320, 1),
        (320, 16),
        (320, 319),
        (640, 320),
        (1280, 960),
        (1280, 0),
    ] {
        let mut s = Stream::new(false);
        let start = s.read_at;
        if offset > 0 {
            s.push(offset, 0).await;
        }
        if offset == 0 {
            s.frames(76, width).await;
            assert_eq!((s.calls.as_slice(), s.witness), (&[75][..], Some(76)));
        } else {
            s.frames(76, width).await;
            assert_eq!(s.witness, None);
            assert!(s.check.corroborated.is_none());
            assert!(!s.check.retry.ready());
            assert_eq!(s.check.task.len(), 1);
            assert_eq!(s.calls, [75]);
            s.frames(1, width).await;
            assert_eq!(s.witness, Some(77));
            assert_eq!(s.frames, 77);
            assert_eq!((s.totals.frozen, s.totals.near_zero), (3, 3));
            assert!(s.check.task.is_empty());
            assert_eq!(s.calls, [75]);
            assert_eq!(
                s.read_at - start,
                Duration::from_millis(6160) + Duration::from_nanos(62_500 * offset as u64)
            );
        }
        eprintln!(
            "HF65 width={width} offset={offset} checks={:?} witness={} elapsed_ms={}",
            s.calls,
            s.witness.unwrap(),
            (s.read_at - start).as_millis()
        );
    }
}

// The previous observer consumed a retry when the 1 ms slip ended at
// frame 79 instead of 78. Early realignment keeps the aligned fast path.
#[tokio::test(start_paused = true)]
async fn a_temporary_offset_can_finish_before_the_first_backoff() {
    for (aligned, age_ms, first) in [(76, 79, 76), (77, 159, 77), (78, 160, 77), (79, 160, 77)] {
        let mut s = Stream::new(false);
        let start = s.read_at;
        s.frames(74, PERIOD).await;
        s.push(16, 0).await;
        s.frames(1, PERIOD).await;
        assert_eq!(s.calls, [75]);
        let issued = s.read_at;
        s.frames((aligned - 76).min(2), PERIOD).await;
        if aligned < 78 {
            s.align(PERIOD).await;
        }
        assert_eq!(s.read_at - issued, Duration::from_millis(age_ms));
        assert_eq!(s.calls, [75]);
        assert_eq!(s.witness, Some(first));
        eprintln!(
            "HF65 planned_alignment={aligned} age_ms={age_ms} witness={first} elapsed_ms={}",
            (s.read_at - start).as_millis()
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_new_sample_inside_the_partial_tail_or_a_busy_room_vetoes_a_fresh_reply() {
    for (changed, idle) in [(false, true), (true, true), (false, false)] {
        let mut s = Stream::new(false);
        s.push(PERIOD, 0).await;
        s.frames(75, N).await;
        s.push(N, i16::from(changed)).await;
        assert_eq!(s.filled, PERIOD);
        assert_eq!(s.witness, None);
        // Age 140 ms. The changed sample was the last in the residual
        // quarter frame. The new three quarters are completely silent.
        s.idle = idle;
        s.push(N - PERIOD, 0).await;
        assert_eq!(s.calls, [75]);
        assert_eq!(s.witness, (idle && !changed).then_some(77));
        assert_eq!(s.totals.near_zero, 3);
        assert_eq!(s.totals.frozen, if changed { 2 } else { 3 });
        assert!(s.check.task.is_empty());
    }
}

#[tokio::test(start_paused = true)]
async fn mute_and_varying_quiet_input_cannot_turn_diagnostics_into_recovery() {
    let mut muted = Stream::new(true);
    muted.frames(MINUTE, PERIOD).await;
    assert_eq!(muted.calls, [75, 138, 263, 513]);
    assert_eq!(muted.totals.frozen, 676);
    assert_eq!(muted.witness, None);
    let mut shifted_mute = Stream::new(true);
    shifted_mute.push(16, 0).await;
    shifted_mute.frames(MINUTE, PERIOD).await;
    assert_eq!(shifted_mute.calls, muted.calls);
    assert_eq!(shifted_mute.witness, None);
    assert_eq!(shifted_mute.totals.frozen, 676);
    let mut quiet = Stream::new(false);
    for i in 0..150 {
        quiet.push(N, if i % 2 == 0 { 1 } else { -1 }).await;
    }
    assert_eq!((quiet.totals.frozen, quiet.totals.near_zero), (0, 76));
    assert!(quiet.calls.is_empty());
    assert_eq!(quiet.witness, None);
}

#[tokio::test(start_paused = true)]
async fn private_comparison_pauses_do_not_bridge_pairs_or_interrupt_the_live_mono_clock() {
    let mut s = Stream::new(false);
    s.rx.compare_during(Some(1));
    s.push(PERIOD, 0).await;
    s.frames(74, N).await;
    assert_eq!(s.pairs, 74);
    s.rx.compare_during(None);
    s.frames(1, N).await;
    assert_eq!(s.calls, [75]);
    s.rx.compare_during(Some(2));
    s.frames(1, N).await;
    assert_eq!(s.pairs, 74);
    assert_eq!(s.witness, None);
    s.push(N - PERIOD, 0).await;
    assert_eq!(s.pairs, 75);
    assert_eq!(s.witness, Some(77));

    let mut lost = Stream::new(false);
    lost.push(PERIOD, 0).await;
    lost.frames(75, N).await;
    lost.tx.mark_discontinuity();
    lost.push(N, 0).await;
    assert_eq!(lost.filled, 0);
    assert!(lost.check.task.is_empty());
    lost.frames(74, N).await;
    assert_eq!(lost.calls, [75]);
    assert_eq!(lost.totals.frozen, 1);
    lost.frames(2, N).await;
    assert_eq!(lost.calls, [75, 150]);
    assert_eq!(lost.witness, Some(151));
}
