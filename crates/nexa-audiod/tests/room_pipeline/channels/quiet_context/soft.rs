//! LP278. A soft first VAD vote on a rising 80 ms frame, followed by
//! three strong votes. Keep endpoint, wake and review evidence separate.
use super::*;

const PERIOD: usize = FRAME_SAMPLES / 4;
const WIDE: usize = BASE - 3;
const _: () = assert!(PERIOD == 320 && WIDE == 6 && BASE == 9 && W0 == 24);

#[derive(Clone, Copy)]
struct Block {
    live: [i16; 4],
    other: i16,
    vad: f32,
}

fn timeline(offset: usize, frames: usize) -> Vec<Block> {
    let first = BASE + offset;
    let end = BASE + frames;
    (0..end + 4)
        .map(|i| {
            // W−24 alone sets the floor to 72 S16. The intermediate
            // threshold is 108 and the strong threshold is 216. The
            // four-period attack averages ~144 RMS, between .004 and .006.
            let (live, vad) = match i {
                0 => ([72; 4], 0.09),
                _ if i == first => ([60, 108, 144, 216], 0.35),
                _ if (first + 1..=first + 3).contains(&i) => ([252; 4], 0.50),
                W0 => ([24576; 4], 0.9),
                _ if (first + 4..end - 8).contains(&i) => ([4096 + i as i16; 4], 0.9),
                _ => ([32 + (i % 32) as i16; 4], 0.09),
            };
            // Only a widened crop contains these two inactive-side markers.
            let other = match i {
                WIDE => i16::MIN,
                7 => 0,
                _ => 88 + i as i16,
            };
            Block { live, other, vad }
        })
        .collect()
}

// Unlike StereoSource's constant frames, push the actual four 20 ms reads.
struct Input(mpsc::UnboundedSender<CaptureProducer>);

impl CaptureSource for Input {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        self.0.send(producer).unwrap();
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Votes(std::vec::IntoIter<Block>);

impl VadEngine for Votes {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let block = self.0.next().unwrap();
        assert_eq!(samples.len(), FRAME_SAMPLES);
        for (part, unit) in samples.as_chunks::<PERIOD>().0.iter().zip(block.live) {
            assert!(part.iter().all(|&x| x == f32::from(unit) / 32768.));
        }
        Ok(block.vad)
    }
}

fn totals(stats: ChannelComparison, active: usize, blocks: &[Block]) {
    assert_eq!(stats.live_channel, Some(active as u32));
    let speech = |f: &&Block| f.vad >= 0.5;
    let background = |f: &&Block| f.vad < 0.2;
    assert_eq!(
        stats.voice_frames as usize,
        blocks.iter().filter(speech).count()
    );
    assert_eq!(
        stats.background_frames as usize,
        blocks.iter().filter(background).count()
    );
    for side in 0..2 {
        let channel = active ^ side;
        let levels = |f: &Block| if side == 0 { f.live } else { [f.other; 4] };
        let energy = |f: &Block| {
            levels(f)
                .into_iter()
                .map(|x| i64::from(x).pow(2) as u64)
                .sum::<u64>()
                * PERIOD as u64
        };
        assert_eq!(
            stats.energy[channel],
            blocks.iter().map(energy).sum::<u64>()
        );
        assert_eq!(
            stats.voice_energy[channel],
            blocks.iter().filter(speech).map(energy).sum::<u64>()
        );
        assert_eq!(
            stats.background_energy[channel],
            blocks.iter().filter(background).map(energy).sum::<u64>()
        );
        assert_eq!(
            stats.zero_frames[channel] as usize,
            blocks.iter().filter(|f| levels(f) == [0; 4]).count()
        );
        assert_eq!(
            stats.clipped_samples[channel] as usize,
            blocks
                .iter()
                .flat_map(levels)
                .filter(|&x| x == i16::MIN)
                .count()
                * PERIOD
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Off,
    Enabled,
    PlainOnly,
    Renew(usize, usize), // frame, number of 20 ms periods already captured
}

async fn run(active: usize, blocks: Vec<Block>, mode: Mode) -> usize {
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let reviewing = !matches!(mode, Mode::PlainOnly);
    let mut review = subscribe(&service, reviewing).await;
    let (stop, shutdown) = watch::channel(false);
    let (source, mut input) = mpsc::unbounded_channel();
    let (tap, mut observed) = mpsc::unbounded_channel();
    let pipe = RoomPipeline::new(
        &RoomDefinition {
            mic_channel: active as u8,
            ..room("escritorio")
        },
        Input(source),
        Votes(blocks.clone().into_iter()),
        Detector,
        0.4,
    );
    let pipe = if matches!(mode, Mode::Off) {
        pipe
    } else {
        pipe.with_quiet_context()
    };
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(Tap(tap))),
        shutdown,
    ));
    let mut writer = input.recv().await.unwrap();
    let grant = writer.comparison_generation();
    assert_eq!(grant.is_some(), reviewing);
    for (i, block) in blocks.iter().enumerate() {
        for (j, live) in block.live.into_iter().enumerate() {
            if matches!(mode, Mode::Renew(at, period) if (i, j) == (at, period)) {
                // Previous frames were drained below. Only this frame's first
                // j periods, if any, can straddle the demand change.
                drop(review);
                review = subscribe(&service, true).await;
                while writer
                    .comparison_generation()
                    .is_none_or(|g| Some(g) == grant)
                {
                    tokio::task::yield_now().await;
                }
            }
            let mut pair = [live, block.other];
            pair.swap(0, active);
            writer
                .try_push_stereo(
                    &[f32::from(live) / 32768.; PERIOD],
                    &pair.repeat(PERIOD),
                    active,
                    writer.comparison_generation(),
                )
                .unwrap();
        }
        if (i + 1).is_multiple_of(16) || matches!(mode, Mode::Renew(at, _) if i + 1 == at) {
            wait_for_frames(&service, (i + 1) as u64).await;
        }
    }
    wait_for_frames(&service, blocks.len() as u64).await;
    assert_eq!(
        writer.comparison_generation() != grant,
        matches!(mode, Mode::Renew(..))
    );
    let clip = plain.next().await.unwrap().unwrap();
    let mut rich = review.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(plain.next().now_or_never().is_none() && review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
    let stats = rich.channels.take();
    assert!(clip.channels.is_none() && rich == clip);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.room_id, "escritorio");
    assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
    assert_eq!(clip.wake_score, 0.9);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert!(!clip.leading_speech_cut);
    assert_eq!(clip.parakeet_shadow_text, "synthetic");

    // Four extra frames follow the eight closing frames. Derive the
    // observed start, then check every sample up to the fixed endpoint.
    let end = blocks.len() - 4;
    assert!(shadow.len().is_multiple_of(FRAME_SAMPLES));
    let start = end - shadow.len() / FRAME_SAMPLES;
    assert!(matches!(start, BASE | WIDE));
    let expected: Vec<_> = blocks[start..end]
        .iter()
        .flat_map(|f| f.live)
        .flat_map(|unit| std::iter::repeat_n(f32::from(unit) / 32768., PERIOD))
        .collect();
    assert!(shadow == expected);
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq(expected.iter().copied().flat_map(f32::to_le_bytes))
    );
    assert_eq!(
        clip.rms.to_bits(),
        frame_rms(&expected[(BASE - start) * FRAME_SAMPLES..]).to_bits()
    );
    // Both subscribers see the same mono bound. A split retained frame
    // loses its stamp, as does a lead already reserved after W0.
    let unbound = matches!(mode, Mode::Renew(at, j) if at > W0 || (at >= start && j != 0));
    assert_eq!(clip.audio_start_bound_unix_ms == 0, unbound, "{mode:?}");
    assert!(clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms);
    // A clean change before the trigger can keep that bound, but the new
    // reviewer must cover every retained period to receive channel totals.
    let covered = reviewing && !matches!(mode, Mode::Renew(at, j) if (at, j) > (start, 0));
    assert_eq!(stats.is_some(), covered, "{mode:?}");
    if let Some(stats) = stats {
        totals(stats, active, &blocks[start..end]);
    }
    shadow.len() / FRAME_SAMPLES
}

async fn width(active: usize, blocks: Vec<Block>, mode: Mode) -> usize {
    tokio::time::timeout(Duration::from_secs(5), run(active, blocks, mode))
        .await
        .unwrap()
}

#[tokio::test]
async fn soft_first_vote_keeps_three_whole_frames_on_both_channels() {
    let mut widths = Vec::new();
    for active in 0..2 {
        for offset in 0..4 {
            for vad in [0.35, 0.5] {
                let mut blocks = timeline(offset, 47);
                blocks[BASE + offset].vad = vad;
                widths.push(width(active, blocks, Mode::Enabled).await);
            }
        }
    }
    assert_eq!(widths, [50; 16]);
}

#[tokio::test]
async fn renewal_before_or_during_the_soft_crop_preserves_mono_and_separates_review() {
    let last = BASE + 47 - 1;
    for active in 0..2 {
        for at in [WIDE - 1, WIDE, BASE - 1, W0, W0 + 2, last] {
            for period in 0..4 {
                let mode = Mode::Renew(at, period);
                assert_eq!(width(active, timeline(0, 47), mode).await, 50, "{mode:?}");
            }
        }
    }
}

#[tokio::test]
async fn plain_subscribers_keep_the_soft_crop_and_bound_without_review_demand() {
    for active in 0..2 {
        assert_eq!(width(active, timeline(0, 47), Mode::PlainOnly).await, 50);
    }
}

#[tokio::test]
async fn ordinary_budget_never_partially_extends_or_trims_the_tail() {
    for active in 0..2 {
        assert_eq!(width(active, timeline(0, 47), Mode::Off).await, 47);
        for n in 48..=51 {
            assert_eq!(width(active, timeline(0, n), Mode::Enabled).await, n);
        }
        // A pre-existing ordinary strong onset proves this fixture can
        // exercise the extension even before LP278.
        let mut strong = timeline(0, 47);
        strong[BASE].live = [216; 4];
        strong[BASE].vad = 0.5;
        assert_eq!(width(active, strong, Mode::Enabled).await, 50);
    }
}

#[tokio::test]
async fn an_average_cannot_hide_an_early_sound_flat_attack_or_a_gap() {
    for attack in [
        [150; 4],
        [0, 108, 144, 216],
        [108, 128, 150, 216],
        [60, 108, 107, 240],
        [60, 0, 176, 216],
        [60, 108, 175, 215],
    ] {
        let mut blocks = timeline(0, 47);
        blocks[BASE].live = attack;
        assert_eq!(width(0, blocks, Mode::Enabled).await, 47, "{attack:?}");
    }
    for period in 0..12 {
        // The average stays above 216. A single 20 ms dip misses the
        // continuous threshold by one S16 unit.
        let mut blocks = timeline(0, 47);
        blocks[BASE + 1 + period / 4].live[period % 4] = 107;
        assert_eq!(width(1, blocks, Mode::Enabled).await, 47, "period {period}");
    }
    let mut blocks = timeline(0, 47);
    blocks[BASE - 2].live = [132; 4];
    assert_eq!(width(0, blocks, Mode::Enabled).await, 47);
    let mut blocks = timeline(0, 47);
    blocks[0].vad = 0.20; // neither quiet nor a pre-roll vote
    assert_eq!(width(1, blocks, Mode::Enabled).await, 47);
    let mut blocks = timeline(0, 47);
    blocks[BASE].vad = 0.35_f32.next_down();
    assert_eq!(width(0, blocks, Mode::Enabled).await, 47);
    let mut blocks = timeline(0, 47);
    blocks[BASE + 3].vad = 0.5_f32.next_down();
    assert_eq!(width(1, blocks, Mode::Enabled).await, 47);
    for i in BASE + 1..=BASE + 3 {
        let mut blocks = timeline(0, 47);
        blocks[i].live = [215; 4]; // above .006 but below 3× the floor
        assert_eq!(width(0, blocks, Mode::Enabled).await, 47);
    }
    assert_eq!(width(1, timeline(4, 47), Mode::Enabled).await, 47);
}

#[tokio::test]
async fn soft_interval_and_minimum_floor_use_unrounded_rms() {
    // In sums of four squared S16 amplitudes the open interval is
    // (68719.476736, 154618.822656). Keep VAD below .5 so the high
    // control cannot qualify as an ordinary strong first vote.
    let mut widths = Vec::new();
    for attack in [
        [22, 53, 137, 216],  // 68718
        [20, 100, 108, 216], // 68720
        [21, 72, 257, 288],  // 154618
        [21, 85, 253, 288],  // 154619
    ] {
        let mut blocks = timeline(0, 47);
        blocks[BASE].live = attack;
        widths.push(width(0, blocks, Mode::Enabled).await);
    }
    // A measured floor of eight units is clamped to .0006: the first
    // period (24) is below the resulting 29.49 bridge. The final
    // period must still reach .006, between 196 and 197 S16.
    for last in [196, 197] {
        let mut blocks = timeline(0, 47);
        for prior in &mut blocks[..BASE] {
            prior.live = [8; 4];
        }
        blocks[BASE].live = [24, 30, 190, last];
        widths.push(width(1, blocks, Mode::Enabled).await);
    }
    assert_eq!(widths, [47, 50, 50, 47, 47, 50]);
}
