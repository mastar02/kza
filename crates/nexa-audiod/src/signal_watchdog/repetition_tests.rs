//! Local, synthetic XVF-format samples and a private subscriber. Exercise the
//! observable event and the existing recovery API independently.
use super::*;
use crate::ring::capture_ring_with_frames;
use std::sync::atomic::{AtomicUsize, Ordering};
use tracing::{
    Event, Level, Subscriber,
    field::{Field, Visit},
};
use tracing_subscriber::{Layer, layer::Context, prelude::*};

mod boundary;

type Block = [f32; FRAME_SAMPLES];

#[derive(Clone, Default)]
struct Reports(Arc<AtomicUsize>);

impl Visit for Reports {
    fn record_u64(&mut self, field: &Field, value: u64) {
        assert_eq!(field.name(), "period_frames");
        assert!((2..=8).contains(&value));
        self.0.fetch_add(value as usize, Ordering::Relaxed);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        assert_eq!(field.name(), "message");
        assert_eq!(format!("{value:?}"), "short periodic frame repetition");
    }
}

impl<S: Subscriber> Layer<S> for Reports {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if event.metadata().target() == "nexa_audiod::signal_watchdog::repetition" {
            assert_eq!(*event.metadata().level(), Level::DEBUG);
            event.record(&mut self.clone());
        }
    }
}

impl Reports {
    fn sum(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }

    #[must_use = "keep the listener alive throughout the episode"]
    fn listen(&self) -> impl Sized + use<> {
        // With a sole dispatch, tracing-core 0.1.36 can cache "never" for
        // the DEBUG gate when an unobserved thread reaches it first. Keep
        // an OFF dispatch registered alongside ours so interest is computed
        // for both and enabled is checked on the emitting thread. Never
        // install the OFF dispatch as a thread or process default.
        let off = tracing::Dispatch::new(
            tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
        );
        let guard =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(self.clone()));
        // Opaque to callers. Drop the thread guard before deregistering OFF.
        (guard, off)
    }
}

fn blocks(n: usize, mut source: impl FnMut(usize) -> f32) -> Vec<Block> {
    (0..n)
        .map(|block| {
            std::array::from_fn(|i| {
                // Exactly representable i16 mono, as in hw/alsa.rs.
                (source(block * FRAME_SAMPLES + i) * 32_768.).round() / 32_768.
            })
        })
        .collect()
}

fn microphone(n: usize) -> Vec<Block> {
    let mut seed = 0x5ef6_a217_u32;
    let mut filtered = 0.;
    blocks(n, |i| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        filtered = 0.6 * filtered + 0.02 * (seed as i32 as f32 / i32::MAX as f32);
        let t = std::f32::consts::TAU * i as f32 / SAMPLE_RATE as f32;
        filtered + (0.05 + 0.04 * (3.1 * t).cos()) * (173. * t).sin()
    })
}

fn feed(watch: &mut SignalWatchdog, input: &[Block], count: usize) {
    for block in input.iter().cycle().take(count) {
        assert_eq!(watch.observe(block, false), None);
        assert!(!watch.freeze_started());
    }
}

#[test]
fn another_thread_reaches_the_debug_gate_first() {
    // Even in the full suite, start with a new callsite cache for each order.
    // A successful --exact that matched zero tests must not count as a pass.
    const CHILD: &str = "NEXA_TEST_REPETITION_ORDER";
    const ORDERS: [&str; 2] = ["listener-first", "worker-first"];
    let Some(order) = std::env::var_os(CHILD) else {
        let (_, module) = module_path!().split_once("::").unwrap();
        let case = format!("{module}::another_thread_reaches_the_debug_gate_first");
        for order in ORDERS {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .env_clear()
                .env(CHILD, order)
                .args(["--exact", &case, "--nocapture"])
                .output()
                .unwrap();
            let done = format!("{CHILD}={order}");
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .lines()
                        .any(|line| line == done),
                "{order}: {output:?}"
            );
        }
        return;
    };
    let order = order.to_str().unwrap();
    assert!(ORDERS.contains(&order));
    let input = microphone(2);
    let reports = Reports::default();
    let episode = || feed(&mut SignalWatchdog::default(), &input, 2 + RUN_FRAMES);
    let unobserved = || {
        std::thread::scope(|scope| {
            scope.spawn(episode);
        })
    };
    if order == "worker-first" {
        unobserved();
    }
    {
        let _listener = reports.listen();
        if order == "listener-first" {
            unobserved();
        }
        assert_eq!(reports.sum(), 0);
        episode();
        assert_eq!(reports.sum(), 2);
        unobserved();
        assert_eq!(reports.sum(), 2);
    }
    episode();
    assert_eq!(reports.sum(), 2);
    println!("\n{CHILD}={order}");
}

#[test]
fn a_sustained_rotating_buffer_has_one_passive_event_at_its_fundamental_period() {
    for period in 2..=8 {
        let reports = Reports::default();
        let _listener = reports.listen();
        let input = microphone(period);
        let mut watch = SignalWatchdog::default();
        feed(&mut watch, &input, period + RUN_FRAMES - 1);
        assert_eq!(reports.sum(), 0);
        feed(&mut watch, &input[(RUN_FRAMES - 1) % period..], 1);
        assert_eq!(reports.sum(), period, "unreported period {period}");
        for block in input
            .iter()
            .cycle()
            .skip(RUN_FRAMES % period)
            .take(RUN_FRAMES * 2)
        {
            assert_eq!(watch.observe(block, false), None);
        }
        assert_eq!(reports.sum(), period, "more than one report per episode");
        feed(&mut watch, &microphone(12), 12);
        feed(&mut watch, &input, period + RUN_FRAMES);
        assert_eq!(reports.sum(), 2 * period);
    }
}

#[test]
fn ordinary_noise_music_periodic_tones_constant_blocks_and_clipped_signals_are_excluded() {
    let reports = Reports::default();
    let _listener = reports.listen();
    let count = RUN_FRAMES * 2;
    let tau = std::f32::consts::TAU / SAMPLE_RATE as f32;
    let mut watch = SignalWatchdog::default();
    feed(&mut watch, &microphone(count), count);
    feed(
        &mut watch,
        &blocks(count, |i| {
            let t = i as f32 * tau;
            (0.15 + 0.10 * (2.01 * t).sin()) * ((220. * t).sin() + (329.63 * t).cos())
        }),
        count,
    );
    for (period, cycles) in [(2, 87), (3, 35), (5, 176), (8, 2237)] {
        let frequency = SAMPLE_RATE as f32 * cycles as f32 / (period * FRAME_SAMPLES) as f32;
        let tone = blocks(period, |i| 0.25 * (frequency * tau * i as f32).sin());
        feed(&mut watch, &tone, count);
    }
    feed(
        &mut watch,
        &[[0.0; FRAME_SAMPLES], [0.001; FRAME_SAMPLES]],
        count,
    );
    let mut clipped = microphone(3);
    for block in &mut clipped {
        block[..30].fill(-1.);
    }
    feed(&mut watch, &clipped, count);
    // A single repeated block is the existing supervisor's responsibility.
    for (block, expected) in [
        ([0.; FRAME_SAMPLES], FrozenSignal::Zeros),
        ([0.002; FRAME_SAMPLES], FrozenSignal::Dc),
        (microphone(1)[0], FrozenSignal::Repeated),
    ] {
        let mut watch = SignalWatchdog::default();
        for i in 0..count {
            let result = watch.observe(&block, i > 0);
            assert_eq!(result, (i + 1 >= RUN_FRAMES).then_some(expected));
        }
    }
    assert_eq!(reports.sum(), 0);
}

#[test]
fn tiny_changes_anywhere_and_short_bursts_cannot_accumulate_evidence() {
    let reports = Reports::default();
    let _listener = reports.listen();
    for changed in [0, 631, FRAME_SAMPLES - 1] {
        let input = microphone(4);
        let mut watch = SignalWatchdog::default();
        for (i, block) in input.iter().cycle().take(4 * RUN_FRAMES).enumerate() {
            let mut frame = *block;
            if (i + 1).is_multiple_of(RUN_FRAMES - 1) {
                frame[changed] += 1. / 32_768.;
            }
            assert_eq!(watch.observe(&frame, false), None);
        }
    }
    assert_eq!(reports.sum(), 0);
}

#[tokio::test]
async fn ring_loss_and_partial_reads_cannot_bridge_a_gap() {
    let reports = Reports::default();
    let _listener = reports.listen();
    let input = microphone(3);
    let mut watch = SignalWatchdog::default();
    let (mut producer, mut consumer) = capture_ring_with_frames(2);
    let mut actual = [0.; FRAME_SAMPLES];
    for epoch in 0..2 {
        for (i, block) in input.iter().cycle().take(RUN_FRAMES + 2).enumerate() {
            let mut same = i != 0;
            let split = 1 + i * 13 % (FRAME_SAMPLES - 1);
            for (from, to) in [(0, split), (split, FRAME_SAMPLES)] {
                assert!(producer.try_push(&block[from..to]).is_ok());
                let (n, compared) = consumer.read_comparing(&mut actual[from..], same).await;
                same = compared;
                assert_eq!(n, to - from);
                assert!(matches!(consumer.discard_if_discontinuous(), Ok(None)));
            }
            assert!(!same);
            assert_eq!(watch.observe(&actual, same), None);
        }
        assert_eq!(reports.sum(), 0);
        if epoch == 0 {
            assert!(producer.try_push(&input[2][..51]).is_ok());
            producer.mark_discontinuity();
            assert!(matches!(consumer.discard_if_discontinuous(), Ok(Some(51))));
            // Same reset as runtime on discarded samples or a new PCM owner.
            watch = SignalWatchdog::default();
        }
    }
    assert_eq!(watch.observe(&input[2], false), None);
    assert_eq!(reports.sum(), 3);
}

fn ordinary_level() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_max_level(Level::INFO)
            .finish(),
    )
}

#[test]
fn disabled_observation_forgets_a_partial_episode() {
    let reports = Reports::default();
    let _listener = reports.listen();
    let input = microphone(4);
    let mut watch = SignalWatchdog::default();
    feed(&mut watch, &input, 76);
    {
        let _quiet = ordinary_level();
        feed(&mut watch, &input, 4);
    }
    feed(&mut watch, &input, 4);
    assert_eq!(reports.sum(), 0);
    feed(&mut watch, &input, RUN_FRAMES);
    assert_eq!(reports.sum(), 4);
}

/// Measure whole-watchdog cost on identical rotated blocks with a new
/// disruption after every event. No wall-clock threshold in automation.
#[test]
fn profile_watchdog_on_exact_loops_with_and_without_debug() {
    const PERIOD: usize = 8;
    const BURSTS: usize = 32;
    let input = microphone(PERIOD + 10);
    let _quiet = ordinary_level();
    for enabled in [false, true] {
        let reports = Reports::default();
        let _listener = enabled.then(|| reports.listen());
        let mut watch = SignalWatchdog::default();
        let mut times = Vec::new();
        for _ in 0..BURSTS {
            let blocks = input[..PERIOD]
                .iter()
                .cycle()
                .take(RUN_FRAMES + PERIOD)
                .chain(&input[PERIOD..]);
            for block in blocks {
                let start = std::time::Instant::now();
                let outcome = watch.observe(std::hint::black_box(block), false);
                times.push(start.elapsed().as_nanos());
                assert!(outcome.is_none());
            }
        }
        assert_eq!(reports.sum(), usize::from(enabled) * BURSTS * PERIOD);
        times.sort_unstable();
        let n = times.len();
        let percentile = |p: usize| times[(n * p).div_ceil(100) - 1];
        eprintln!(
            "repetition debug={enabled} state_bytes={} frames={n} ns_p50={} ns_p95={} ns_p99={} ns_max={}",
            std::mem::size_of::<SignalWatchdog>(),
            percentile(50),
            percentile(95),
            percentile(99),
            percentile(100)
        );
    }
}
