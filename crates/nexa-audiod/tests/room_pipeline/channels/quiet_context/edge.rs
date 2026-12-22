//! LP198. An acoustic edge at W−16 precedes the first VAD vote by four
//! frames. LP201 keeps the same active envelope from W−15 onward while
//! varying polarity and which microphone receives the edge.
use super::*;

const PERIOD: usize = FRAME_SAMPLES / 4;
const RISE: [i16; 4] = [38, 120, 270, 350];
const RAMP: Signal = Signal::Live(RISE);
const FIRST_VOTE: usize = W0 - 12;
const _: () = {
    assert!(FRAME_SAMPLES == 1280 && PERIOD == 320);
    assert!(W0 == 24 && BASE == 9 && W0 - BASE == 15);
    assert!(BASE - 3 == 6 && BASE - 1 == 8 && FIRST_VOTE == BASE + 3);
};

#[derive(Clone, Copy)]
enum Signal {
    Live([i16; 4]),
    Bipolar([i16; 4]),
    PeerOnly,
}

// StereoSource sends only constant 80 ms frames. Hand the actual ring writer
// to the test so the four periods can differ within one frame.
struct Periods(mpsc::UnboundedSender<CaptureProducer>);

impl CaptureSource for Periods {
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

fn levels(end: usize, signal: Signal) -> Vec<[i16; 2]> {
    let edge = match signal {
        Signal::Live(levels) | Signal::Bipolar(levels) => levels,
        Signal::PeerOnly => RISE,
    };
    (0..(end + 4) * 4)
        .map(|period| {
            let i = period / 4;
            // Detector uses the first sample. W−15..−13 exceed .006
            // throughout, but remain below its .01 speech threshold.
            let live = match i {
                W0 => 24576,
                8 => edge[period % 4],
                9..=11 => 240 + i as i16,
                _ if (FIRST_VOTE..end - 8).contains(&i) => 4096 + i as i16,
                _ => 32 + i as i16,
            };
            // The peer gets the entire eligible timeline, including the
            // low floor. Only the active channel has a flat W−16 instead.
            if matches!(signal, Signal::PeerOnly) {
                return [if i == BASE - 1 { 230 } else { live }, live];
            }
            let other = match i {
                6 => i16::MIN,
                7 => 0,
                _ => 64 + i as i16,
            };
            [live, other]
        })
        .collect()
}

fn totals(stats: ChannelComparison, active: usize, pairs: &[[i16; 2]], start: usize) {
    let voice = &pairs[4 * (FIRST_VOTE - start)..pairs.len() - 4 * 8];
    assert_eq!(stats.live_channel, Some(active as u32));
    assert_eq!(stats.voice_frames as usize, voice.len() / 4);
    assert_eq!(
        stats.background_frames as usize,
        (pairs.len() - voice.len()) / 4
    );
    for side in 0..2 {
        let channel = active ^ side;
        let energy = |slice: &[[i16; 2]]| {
            slice
                .iter()
                .map(|p| i64::from(p[side]).pow(2) as u64)
                .sum::<u64>()
                * PERIOD as u64
        };
        assert_eq!(stats.energy[channel], energy(pairs));
        assert_eq!(stats.voice_energy[channel], energy(voice));
        assert_eq!(
            stats.background_energy[channel],
            energy(pairs) - energy(voice)
        );
        // Only the inactive channel carries the W−18 and W−17 witnesses.
        let wide = usize::from(side == 1 && start < BASE);
        assert_eq!(
            stats.clipped_samples[channel] as usize,
            wide * FRAME_SAMPLES
        );
        assert_eq!(stats.zero_frames[channel] as usize, wide);
    }
}

async fn delivered(active: usize, frames: usize, signal: Signal, enabled: bool) -> usize {
    let end = BASE + frames;
    let periods = levels(end, signal);
    let bipolar = matches!(signal, Signal::Bipolar(_));
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (source, mut input) = mpsc::unbounded_channel();
    let (tap, mut observed) = mpsc::unbounded_channel();
    let pipe = RoomPipeline::new(
        &RoomDefinition {
            mic_channel: active as u8,
            ..room("escritorio")
        },
        Periods(source),
        Detector,
        Detector,
        0.4,
    );
    let pipe = if enabled {
        pipe.with_quiet_context()
    } else {
        pipe
    };
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(Tap(tap))),
        shutdown,
    ));
    let mut writer = input.recv().await.unwrap();
    let grant = writer.comparison_generation().unwrap();
    // Each burst fits the ring. Gate the next on the actual frame count.
    for (i, burst) in periods.chunks(4 * 16).enumerate() {
        for mut pair in burst.iter().copied() {
            pair.swap(0, active);
            let mut stereo = pair.repeat(PERIOD);
            if bipolar {
                // Alternate sign on the active side only. Each period has
                // zero mean and the same RMS and first sample as the DC case.
                for j in (1..PERIOD).step_by(2) {
                    let sample = &mut stereo[2 * j + active];
                    *sample = -*sample;
                }
            }
            let mono: Vec<_> = stereo
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| f32::from(p[active]) / 32768.)
                .collect();
            writer
                .try_push_stereo(&mono, &stereo, active, Some(grant))
                .unwrap();
        }
        wait_for_frames(&service, (16 * i + burst.len() / 4) as u64).await;
    }
    let plain_clip = plain.next().await.unwrap().unwrap();
    let mut clip = review.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(plain.next().now_or_never().is_none() && review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
    let stats = clip.channels.take().unwrap();
    assert!(plain_clip.channels.is_none() && clip == plain_clip);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!(clip.room_id, "escritorio");
    assert!(!clip.utterance_id.is_empty());
    assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
    assert_eq!(clip.wake_score, 0.9);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert!(!clip.leading_speech_cut);
    assert_eq!(clip.parakeet_shadow_text, "synthetic");
    // Buffered synthetic writes establish stamp presence and ordering
    // only. Their wall times cannot establish a 240 ms displacement.
    assert!((1..=clip.captured_at_unix_ms).contains(&clip.audio_start_bound_unix_ms));

    let actual = shadow.len() / FRAME_SAMPLES;
    assert!(actual == frames || actual == frames + 3);
    if matches!(signal, Signal::PeerOnly) {
        assert_eq!(actual, frames, "inactive ramp changed the primary crop");
    }
    let start = end - actual;
    let pairs = &periods[start * 4..end * 4];
    let mut expected: Vec<_> = pairs
        .iter()
        .flat_map(|p| std::iter::repeat_n(f32::from(p[0]) / 32768., PERIOD))
        .collect();
    if bipolar {
        for sample in expected.iter_mut().skip(1).step_by(2) {
            *sample = -*sample;
        }
    }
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
    totals(stats, active, pairs, start);
    actual
}

#[tokio::test]
async fn delayed_voice_after_a_rising_edge_keeps_all_three_frames_on_each_channel() {
    let widths = tokio::time::timeout(Duration::from_secs(5), async {
        [
            delivered(0, 47, RAMP, true).await,
            delivered(0, 51, RAMP, true).await,
            delivered(1, 47, RAMP, true).await,
            delivered(1, 51, RAMP, true).await,
        ]
    })
    .await
    .unwrap();
    assert_eq!(widths, [50, 54, 50, 54]);
}

#[tokio::test]
async fn flat_step_detached_rise_opt_out_and_pair_budget_keep_fifteen() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for active in [0, 1] {
            for frames in [47, 51] {
                assert_eq!(
                    delivered(active, frames, Signal::Live([230; 4]), true).await,
                    frames
                );
                assert_eq!(
                    delivered(active, frames, Signal::Live([38, 270, 38, 350]), true).await,
                    frames
                );
                assert_eq!(delivered(active, frames, RAMP, false).await, frames);
            }
            // Neither room for all three frames nor a VAD vote before W−15.
            for frames in [48, 50] {
                assert_eq!(delivered(active, frames, RAMP, true).await, frames);
            }
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn only_the_live_rms_edge_counts_even_when_its_mean_is_zero() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for active in [0, 1] {
            let edge = Signal::Bipolar(RISE);
            assert_eq!(delivered(active, 47, edge, true).await, 50);
            assert_eq!(delivered(active, 47, edge, false).await, 47);
            for levels in [[230; 4], [200, 225, 275, 299]] {
                assert_eq!(
                    delivered(active, 47, Signal::Bipolar(levels), true).await,
                    47
                );
            }
            assert_eq!(delivered(active, 47, Signal::PeerOnly, true).await, 47);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn live_edge_checks_the_endpoint_ratio_not_monotonicity() {
    tokio::time::timeout(Duration::from_secs(5), async {
        // W−17 is 39 and the floor is 38 (S16). All four periods clear
        // both thresholds. Only the W−16 end/start ratio is in question.
        for active in [0, 1] {
            for (edge, expected) in [
                ([300, 240, 180, 120], 47),
                ([200, 225, 275, 299], 47),
                ([200, 225, 275, 300], 50),
                ([200, 280, 240, 300], 50),
                ([200, 280, 350, 300], 50),
                ([200, 280, 350, 299], 47),
            ] {
                assert_eq!(
                    delivered(active, 47, Signal::Live(edge), true).await,
                    expected,
                    "channel={active}, edge={edge:?}"
                );
            }
        }
    })
    .await
    .unwrap();
}
