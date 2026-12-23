//! HC1065. Locate the exact crop of an uninterrupted synthetic onset
//! with and without a quiet trigger 31–48 blocks before a second
//! scripted one-frame peak. Compare the default and the optional quiet
//! history used in the service. One room, without cross-room arbitration.
//! Probabilities are scripted, not predictions of a voice model.
use super::*;
use futures_util::FutureExt;

const EARLY: usize = 20;
const LIMIT: usize = EARLY + 32;

#[derive(Clone, Copy, Debug)]
struct Scene {
    old: usize,
    vote: f32,
    peak: f32,
    gap: usize,
    quiet_history: bool,
}

impl Scene {
    fn first(self) -> usize {
        LIMIT + 1 - self.old
    }

    fn last(self) -> usize {
        LIMIT.max(EARLY + self.gap) + 6
    }

    fn sample(self, i: usize) -> f32 {
        let level = if (self.first()..=self.last()).contains(&i) {
            16384
        } else {
            256
        };
        (level + i) as f32 / 262144.
    }

    fn index(self, frame: &[f32]) -> usize {
        let i = (frame[0] * 262144.) as usize % 256;
        assert_eq!(frame.len(), FRAME_SAMPLES);
        assert!(frame.iter().all(|&x| x == self.sample(i)));
        i
    }
}

impl VadEngine for Scene {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let i = self.index(frame);
        Ok(if (self.first()..=LIMIT).contains(&i) {
            self.vote
        } else if (LIMIT + 1..=self.last()).contains(&i) {
            0.90
        } else {
            0.
        })
    }
}

struct Peaks(Scene, bool);
impl WakeEngine for Peaks {
    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let i = self.0.index(frame);
        Ok(if self.1 && i == EARLY {
            0.40
        } else if i == EARLY + self.0.gap {
            self.0.peak
        } else {
            0.
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Crop {
    first: usize,
    cut: bool,
    rescued: bool,
}

async fn capture(s: Scene, prior: bool) -> Option<Crop> {
    let (_, service) = services();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (tx, source) = mpsc::channel(16);
    let (stop, shutdown) = watch::channel(false);
    let pipeline = RoomPipeline::new(
        &room("living"),
        FrameSource(source),
        s,
        Peaks(s, prior),
        0.40,
    );
    let pipeline = if s.quiet_history {
        pipeline.with_quiet_context()
    } else {
        pipeline
    };
    let task = tokio::spawn(pipeline.run(
        service.clone(),
        Arc::new(SharedShadow::new(SilentShadowStub)),
        shutdown,
    ));
    let n = s.last() + 37;
    for i in 0..n {
        frames(&tx, 1, s.sample(i)).await;
    }
    wait_for_frames(&service, n as u64).await;
    stop.send_replace(true);
    task.await.unwrap().unwrap();
    let mics = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let c = mics.microphones[0].wake.unwrap();
    assert_eq!(
        c.recovered + c.yielded + c.incomplete + c.dropped,
        0,
        "{s:?}"
    );
    assert_eq!(c.guard_blocked_frames, 0);
    assert_eq!(c.detected, c.no_speech + c.selected);
    assert_eq!(c.published, c.selected);
    if c.published == 0 {
        assert_eq!((c.detected, prior), (1, true));
        assert!(events.next().now_or_never().is_none());
        return None;
    }
    assert_eq!(c.published, 1);
    let clip = events.next().await.unwrap().unwrap();
    assert!(events.next().now_or_never().is_none());
    assert_eq!(clip.kind(), UtteranceKind::Command);
    assert!(clip.uncontested_wake && !clip.ambiguous_source && clip.follow_up_of.is_empty());
    let rescued = clip.wake_score == 0.40;
    assert_eq!(clip.wake_score, if rescued { 0.40 } else { s.peak });
    assert!(!rescued || prior);
    assert_eq!(c.no_speech, u64::from(prior && !rescued));
    let end = s.last() + 1 + 8;
    let first = end - clip.pcm_f32le.len() / (4 * FRAME_SAMPLES);
    assert!(
        clip.pcm_f32le
            .iter()
            .copied()
            .eq((first..end).flat_map(
                |i| std::iter::repeat_n(s.sample(i), FRAME_SAMPLES).flat_map(f32::to_le_bytes)
            )),
        "{s:?} {first} {end}"
    );
    Some(Crop {
        first,
        cut: clip.leading_speech_cut,
        rescued,
    })
}

// Only the score at EARLY changes. Both trials must return consecutive
// samples from the *same* input, with exactly the documented right edge.
async fn compare(s: Scene) -> (Crop, Option<Crop>) {
    let result = tokio::time::timeout(Duration::from_secs(12), async {
        (capture(s, false).await.unwrap(), capture(s, true).await)
    })
    .await;
    assert!(result.is_ok(), "pair timed out: {s:?}");
    let (full, prior) = result.unwrap();

    // At -17 a sustained onset gets a quiet boundary even by default.
    // At -16 the default already loses one block in the reference.
    // The optional three blocks cover -16, and sustained strong votes
    // at -12 through -15 can also qualify for the extra quiet history.
    let peak = EARLY + s.gap;
    // The second peak may precede the first high-energy frame by one.
    let before = peak.saturating_sub(s.first());
    let extra = before == 16 || (s.vote >= 0.50 && (12..=15).contains(&before));
    let reference = if before == 17 {
        s.first() - 4
    } else if s.quiet_history && extra {
        peak - 18
    } else {
        peak - 15
    };
    assert_eq!(
        full,
        Crop {
            first: reference,
            cut: false,
            rescued: false
        },
        "{s:?}"
    );
    if s.gap <= 32 {
        // The early endpoint owns both boundary frames. A first
        // simultaneous high vote and high peak can keep it open.
        let saved = s.vote >= 0.5 && s.peak >= 0.85 && EARLY + s.gap == s.first();
        assert_eq!(
            prior,
            saved.then_some(Crop {
                first: EARLY - 15,
                cut: false,
                rescued: true
            }),
            "{s:?}"
        );
    } else {
        // Characterize the current veto, not a guarantee that an unmarked
        // prefix contains the entire onset. A future fix may change this.
        let run = EARLY + s.gap + 1 - s.first();
        let cut = s.vote >= 0.50 && (3..=15).contains(&run);
        assert_eq!(
            prior,
            Some(Crop {
                first: LIMIT + 1,
                cut,
                rescued: false
            }),
            "{s:?}"
        );
    }
    (full, prior)
}

#[tokio::test]
async fn same_pcm_on_either_side_of_rejection() {
    for (old, vote, peak, gap) in [
        (1, 0.50, 0.85, 31),
        (1, 0.50, 0.84, 32),
        (1, 0.50, 0.85, 32),
        (2, 0.50, 0.85, 31),
        (2, 0.50, 0.85, 32),
        (1, 0.50, 0.85, 33),
        (1, 0.50, 0.85, 34),
        (2, 0.34, 0.84, 33),
        (2, 0.35, 0.84, 33),
        (2, 0.49, 0.85, 33),
        (2, 0.50, 0.85, 33),
        (2, 0.50, 0.85, 45),
        (2, 0.50, 0.85, 46),
        (2, 0.50, 0.84, 43),
        (2, 0.35, 0.85, 47),
        (1, 0.50, 0.84, 48),
        (2, 0.50, 0.84, 48),
    ] {
        for quiet_history in [false, true] {
            compare(Scene {
                old,
                vote,
                peak,
                gap,
                quiet_history,
            })
            .await;
        }
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Counts {
    missing: u16,
    rescued: u16,
    marked: u16,
    unmarked: u16,
    no_extra: u16,
    control_cropped: u16,
    extra_blocks: usize,
}

impl Counts {
    fn observe(&mut self, start: usize, control: Crop, prior: Option<Crop>) {
        self.control_cropped += u16::from(control.first > start);
        let Some(got) = prior else {
            self.missing += 1;
            return;
        };
        if got.rescued {
            self.rescued += 1;
            return;
        }
        // Count only active blocks. Adding quiet history does not count
        // as restoring an onset, even though the raw PCM span grows.
        let delta = got.first - control.first.max(start);
        self.extra_blocks += delta;
        if delta == 0 {
            self.no_extra += 1;
        } else if got.cut {
            self.marked += 1;
        } else {
            self.unmarked += 1;
        }
    }
}

async fn grid(quiet_history: bool) -> Counts {
    let mut counts = Counts::default();
    let tag = if quiet_history { "HC1070" } else { "HC1065" };
    for old in 1..=2 {
        for vote in [0.34, 0.35, 0.49, 0.50] {
            for peak in [0.84, 0.85] {
                for gap in 31..=48 {
                    let scene = Scene {
                        old,
                        vote,
                        peak,
                        gap,
                        quiet_history,
                    };
                    let (full, prior) = compare(scene).await;
                    counts.observe(scene.first(), full, prior);
                    println!(
                        "{tag},{old},{vote},{peak},{gap},{},{},{},{},{}",
                        full.first,
                        full.cut,
                        prior.map_or(0, |p| p.first),
                        prior.is_some_and(|p| p.cut),
                        prior.is_some_and(|p| p.rescued)
                    );
                }
            }
        }
    }
    counts
}

#[tokio::test]
#[ignore = "HC1065: exhaustive 288 paired synthetic captures"]
async fn paired_onset_grid() {
    assert_eq!(
        grid(false).await,
        Counts {
            missing: 30,
            rescued: 2,
            marked: 52,
            unmarked: 196,
            no_extra: 8,
            control_cropped: 16,
            extra_blocks: 368,
        }
    );
}

#[tokio::test]
#[ignore = "HC1070: 288 paired synthetic captures with optional quiet history"]
async fn paired_onset_with_quiet_history() {
    assert_eq!(
        grid(true).await,
        Counts {
            missing: 30,
            rescued: 2,
            marked: 52,
            unmarked: 204,
            no_extra: 0,
            control_cropped: 0,
            extra_blocks: 384,
        }
    );
}
