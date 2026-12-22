//! LP131. Synthetic stereo command with a known onset, trigger and endpoint.
//! Both the primary shadow and the two streams must see the same mono clip.

#[path = "quiet_context/after_delivery.rs"]
mod after_delivery;
#[path = "quiet_context/barriers.rs"]
mod barriers;
#[path = "quiet_context/early.rs"]
mod early;
#[path = "quiet_context/edge.rs"]
mod edge;
#[path = "quiet_context/priority.rs"]
mod priority;
#[path = "quiet_context/soft.rs"]
mod soft;
#[path = "quiet_context/width.rs"]
mod width;

use super::*;
use futures_util::FutureExt;
use nexa_audiod::dsp::frame_rms;
use nexa_proto::v1::ChannelComparison;

const W0: usize = 24;
const BASE: usize = W0 - 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    Original,
    Quiet,
    Adjacent,
    Rise,
    RiseRenew,
    Lag,
    LagWeak,
    HighFloor,
    Detached,
    Renew,
    Isolated,
    Zero,
    BrokenRun,
    PriorClause,
    ShortHistory,
}

struct Wake {
    pause: Option<Arc<Notify>>,
    resume: std::sync::mpsc::Receiver<()>,
    preview: Option<(usize, f32)>,
    bank: Option<f32>,
    hits: Arc<AtomicUsize>,
}

impl WakeEngine for Wake {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        self.bank = self.preview.map(|(early, score)| {
            if samples[0] == (4096 + W0 - early) as f32 / 32768. {
                score
            } else {
                0.
            }
        });
        if samples[0] == (4096 + W0 + 2) as f32 / 32768.
            && let Some(pause) = self.pause.take()
        {
            pause.notify_one();
            self.resume.recv().unwrap();
        }
        Detector.wake_score(samples)
    }

    fn additional_score(&self) -> Option<f32> {
        if self.bank.is_some_and(|s| s > 0.) {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        self.bank
    }
}

struct Tap(mpsc::UnboundedSender<Vec<f32>>);

struct OnsetVad;

impl VadEngine for OnsetVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        match samples[0] {
            x if x == 300. / 32768. => Ok(0.20),
            x if x == 301. / 32768. => Ok(0.20_f32.next_down()),
            _ => Detector.speech_probability(samples),
        }
    }
}

impl ShadowStt for Tap {
    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.0.send(samples.to_vec()).unwrap();
        Ok("synthetic".into())
    }
}

fn check_totals(stats: &ChannelComparison, active: usize, pairs: &[[i16; 2]], neutral: i16) {
    assert_eq!(stats.live_channel, Some(active as u32));
    // The neutral marker maps to VAD 0.20. It contributes to the total
    // but neither background (<0.20) nor speech (>=0.50).
    let voiced = |p: &&[i16; 2]| p[0] > 327 && p[0] != neutral;
    let quiet = |p: &&[i16; 2]| p[0] <= 327 && p[0] != neutral;
    let n = pairs.iter().filter(voiced).count();
    assert_eq!(stats.voice_frames as usize, n);
    assert_eq!(
        stats.background_frames as usize,
        pairs.iter().filter(quiet).count()
    );
    for side in 0..=1 {
        let channel = active ^ side;
        let energy = |p: &[i16; 2]| i64::from(p[side]).pow(2) as u64 * FRAME_SAMPLES as u64;
        let total: u64 = pairs.iter().map(energy).sum();
        let speech: u64 = pairs.iter().filter(voiced).map(energy).sum();
        assert_eq!(stats.energy[channel], total);
        assert_eq!(stats.voice_energy[channel], speech);
        let background: u64 = pairs.iter().filter(quiet).map(energy).sum();
        assert_eq!(stats.background_energy[channel], background);
        let count = |value| pairs.iter().filter(|p| p[side] == value).count();
        assert_eq!(stats.zero_frames[channel] as usize, count(0));
        assert_eq!(
            stats.clipped_samples[channel] as usize,
            count(i16::MIN) * FRAME_SAMPLES
        );
    }
}

async fn kept(active: usize, case: Case, first: usize, body: usize) -> usize {
    let (prefix, cut) = outcome(active, case, first, body).await;
    assert_eq!(cut, case == Case::PriorClause);
    prefix
}

async fn outcome(active: usize, case: Case, first: usize, body: usize) -> (usize, bool) {
    with_preview(active, case, first, body, None).await
}

async fn with_preview(
    active: usize,
    case: Case,
    first: usize,
    body: usize,
    preview: Option<(usize, f32)>,
) -> (usize, bool) {
    let renew = matches!(case, Case::Renew | Case::RiseRenew);
    // Eight trailing frames close the level + VAD endpoint. Feed four more
    // to expose a shifted end. Every active frame has a distinct S16 level.
    let end = W0 + 1 + body + 8;
    let mut pairs: Vec<[i16; 2]> = (0..end + 4)
        .map(|i| {
            let live = match i {
                W0 => 24576,
                8 if matches!(
                    case,
                    Case::Rise | Case::RiseRenew | Case::Lag | Case::LagWeak | Case::HighFloor
                ) =>
                {
                    256
                }
                BASE if case == Case::Lag => 300,
                BASE if case == Case::LagWeak => 301,
                0..=6 if case == Case::HighFloor => 110,
                7 if case == Case::Detached => 256,
                8 if case == Case::Adjacent => 180, // 0.00549, just before voice
                7 if case == Case::Isolated => 180,
                8 if case == Case::Zero => 0,
                10 if case == Case::BrokenRun => 32,
                0..=3 if case == Case::PriorClause => 2048 + i as i16,
                _ if (first..=W0 + body).contains(&i) => 4096 + i as i16,
                _ => 32 + i as i16,
            };
            [live, 64]
        })
        .collect();
    // Both witnesses disappear if the original 15-frame totals are reused.
    pairs[W0 - 18][1] = i16::MIN;
    pairs[W0 - 17][1] = 0;
    let skip = usize::from(case == Case::ShortHistory);
    let (_, service) = services();
    let mut plain = subscribe(&service, false).await;
    let mut review = subscribe(&service, true).await;
    let (stop, shutdown) = watch::channel(false);
    let (tx, blocks) = mpsc::channel(1);
    let pause = Arc::new(Notify::new());
    let (resume, wait) = std::sync::mpsc::channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let wake = Wake {
        pause: renew.then(|| pause.clone()),
        resume: wait,
        preview,
        bank: None,
        hits: hits.clone(),
    };
    let (capture, mut observed) = mpsc::unbounded_channel();
    let pipe = RoomPipeline::new(
        &RoomDefinition {
            mic_channel: active as u8,
            ..room("escritorio")
        },
        StereoSource { active, blocks },
        OnsetVad,
        wake,
        0.4,
    );
    let pipe = if case == Case::Original {
        pipe
    } else {
        pipe.with_quiet_context()
    };
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(Tap(capture))),
        shutdown,
    ));
    for (i, &pair) in pairs.iter().enumerate().skip(skip) {
        tx.send((pair, 1)).await.unwrap();
        if renew && i == W0 + 4 {
            // W+2 is in inference. With one feeder slot, W+3 has already
            // entered the ring. Renewal invalidates its review timestamp.
            pause.notified().await;
            drop(review);
            review = subscribe(&service, true).await;
            resume.send(()).unwrap();
        }
    }
    wait_for_frames(&service, (pairs.len() - skip) as u64).await;
    let clip = plain.next().await.unwrap().unwrap();
    let mut rich = review.next().await.unwrap().unwrap();
    let shadow = observed.recv().await.unwrap();
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), usize::from(preview.is_some()));
    assert!(plain.next().now_or_never().is_none());
    assert!(review.next().now_or_never().is_none());
    assert!(observed.try_recv().is_err());
    let stats = rich.channels.take();
    assert!(clip.channels.is_none() && rich == clip);
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert_eq!((clip.capture_epoch, clip.sample_rate), (0, 16_000));
    assert_eq!(clip.wake_score, 0.9);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    assert_eq!(clip.parakeet_shadow_text, "synthetic");
    assert_eq!(clip.audio_start_bound_unix_ms == 0, renew, "{case:?}");
    assert!(clip.audio_start_bound_unix_ms <= clip.captured_at_unix_ms);
    let status = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = status.microphones[0].wake.unwrap();
    assert_eq!((wake.detected, wake.selected, wake.published), (1, 1, 1));
    assert_eq!(
        wake.dropped + wake.yielded + wake.incomplete + wake.recovered + wake.no_speech,
        0
    );

    let start = end - shadow.len() / FRAME_SAMPLES;
    assert!((W0 - 18..=BASE).contains(&start));
    let expected: Vec<_> = pairs[start..end]
        .iter()
        .flat_map(|p| std::iter::repeat_n(f32::from(p[0]) / 32768., FRAME_SAMPLES))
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
    if renew {
        assert!(stats.is_none());
    } else {
        check_totals(&stats.unwrap(), active, &pairs[start..end], 300);
    }
    (W0 - start, clip.leading_speech_cut)
}

#[tokio::test]
async fn lp138_only_the_joined_rise_can_preserve_a_longer_stereo_command() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for active in [0, 1] {
            let actual = [
                kept(active, Case::Rise, BASE, 23).await,
                kept(active, Case::Rise, BASE, 24).await,
                kept(active, Case::Rise, BASE, 26).await,
                kept(active, Case::Rise, BASE, 27).await,
                kept(active, Case::HighFloor, BASE, 23).await,
                kept(active, Case::Detached, BASE, 23).await,
                kept(active, Case::Quiet, BASE, 27).await,
                kept(active, Case::Rise, BASE + 1, 23).await,
            ];
            assert_eq!(actual, [18, 15, 15, 18, 15, 15, 15, 15]);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn lp139_long_commands_bind_the_whole_tail_on_both_channels_or_revoke_the_pair() {
    tokio::time::timeout(Duration::from_secs(8), async {
        for active in [0, 1] {
            let actual = [
                kept(active, Case::RiseRenew, BASE, 27).await,
                kept(active, Case::HighFloor, BASE, 27).await,
                kept(active, Case::Detached, BASE, 27).await,
                kept(active, Case::Rise, BASE + 1, 27).await,
                kept(active, Case::Lag, BASE, 27).await,
                kept(active, Case::LagWeak, BASE, 27).await,
                kept(active, Case::Lag, BASE, 54).await,
            ];
            assert_eq!(actual, [18, 15, 15, 15, 18, 15, 18]);
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn quiet_prefix_reaches_shadow_and_both_subscribers_at_the_fifty_frame_limit() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let actual = [
            kept(0, Case::Quiet, BASE, 23).await,
            kept(1, Case::Adjacent, BASE, 23).await,
            kept(1, Case::Quiet, BASE + 3, 23).await,
            kept(0, Case::Renew, BASE, 23).await,
        ];
        assert_eq!(actual, [18; 4]);
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn ineligible_onsets_and_over_budget_commands_keep_the_original_boundary() {
    tokio::time::timeout(Duration::from_secs(5), async {
        for (case, first, body) in [
            (Case::Original, BASE, 23),
            (Case::Isolated, BASE, 23),
            (Case::Zero, BASE, 23),
            (Case::BrokenRun, BASE, 23),
            (Case::Quiet, BASE + 4, 23),
            (Case::ShortHistory, BASE, 23),
            (Case::PriorClause, BASE, 23),
            (Case::Quiet, BASE, 24), // 51 with the extension
        ] {
            assert_eq!(kept(1, case, first, body).await, 15, "{case:?}");
        }
    })
    .await
    .unwrap();
}
