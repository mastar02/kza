//! Synthetic primary scores, VAD and PCM. Real per-room capture, guard,
//! endpoint, arbitration and publication. Never sends anything to Brain.
use super::*;
use futures_util::FutureExt;
use nexa_proto::v1::WakeCounters;

const FLOOR: f32 = 0.40; // config/nexa/nexa.toml
const FIRST_SCORE: f32 = 0.53;
const PULSE: f32 = -0.001;
const UNVOICED: f32 = -0.002;
const LEAD: f32 = 0.026;
const ONSET: f32 = 0.061;
const BODY: f32 = 0.038;
const QUIET: f32 = 0.001;
const INTERVAL: usize = 52;
const HISTORY: usize = 9;
const TAIL: usize = 40;
const BYTES: usize = FRAME_SAMPLES * 4;

// Keep PCM byte-identical when switching the last 0, 3 or 9 prior
// detections on. Neither the pulses nor the room tone register with VAD.
struct Peaks {
    skip: usize,
    prior_score: f32,
    score: f32,
}

impl WakeEngine for Peaks {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let marker = samples[0];
        Ok(if marker == PULSE {
            if self.skip > 0 {
                self.skip -= 1;
                0.
            } else {
                self.prior_score
            }
        } else if marker == ONSET || marker == UNVOICED {
            self.score
        } else {
            0.
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct Track {
    pulses: usize,
    gap: usize,
    score: f32,
    voice: bool,
    lead: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Publication {
    None,
    Previous,
    Own,
}

struct Trial {
    counts: WakeCounters,
    publication: Publication,
    kept: usize,
    cut: bool,
    // The onset is context for ASR only. Keep the exact utterance from
    // the new peak onward and the RMS that reached the arbiter.
    decision: Option<(Vec<u8>, u32)>,
}

async fn counts(service: &AudioService<Ma1260, Simulation>) -> WakeCounters {
    loop {
        let mut mics = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let c = mics.microphones[0].wake.take().unwrap();
        assert_eq!(
            c.dropped + c.incomplete + c.yielded + c.playback_blocked_frames,
            0,
            "{c:?}"
        );
        if c.published == c.selected {
            return c;
        }
        tokio::task::yield_now().await;
    }
}

// The endpoint uses captured frames but the guard uses std::time::Instant.
// Maintain the real source, never jump the guard clock or restart the room.
async fn maintain(
    tx: &mpsc::Sender<Result<f32, AudioError>>,
    start: Instant,
    seconds: u64,
    refresh: bool,
) -> usize {
    let mut sent = 0;
    let mut pending = refresh;
    while start.elapsed() < Duration::from_secs(seconds) {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let level = if pending && start.elapsed() >= Duration::from_secs(60) {
            pending = false;
            UNVOICED
        } else {
            QUIET
        };
        frames(tx, 1, level).await;
        sent += 1;
    }
    assert!(!pending);
    sent
}

async fn run(track: Track, prior_score: f32, wait_s: u64, refresh: bool) -> Trial {
    assert_ne!(prior_score, track.score, "ambiguous synthetic ownership");
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let (tx, receiver) = mpsc::channel(64);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            FrameSource(receiver),
            Detector,
            Peaks {
                skip: HISTORY - track.pulses,
                prior_score,
                score: track.score,
            },
            FLOOR,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ),
    );

    frames(&tx, 24, QUIET).await;
    for _ in 1..HISTORY {
        frames(&tx, 1, PULSE).await;
        frames(&tx, INTERVAL - 1, QUIET).await;
    }
    let prior = 24 + (HISTORY - 1) * INTERVAL;
    if wait_s != 0 {
        wait_for_frames(&service, prior as u64).await;
    }
    let before = Instant::now();
    frames(&tx, 1, PULSE).await;
    frames(&tx, track.gap - 1 - track.lead, QUIET).await;
    frames(&tx, track.lead, LEAD).await;
    let mut sent = prior + track.gap;
    if wait_s != 0 {
        wait_for_frames(&service, sent as u64).await;
        let c = counts(&service).await;
        assert_eq!(
            (c.no_speech, c.detected),
            (track.pulses as u64, track.pulses as u64)
        );
        let rejected_by = Instant::now();
        sent += maintain(&tx, rejected_by, wait_s, refresh).await;
        assert!(rejected_by.elapsed() >= Duration::from_secs(wait_s));
    }
    frames(&tx, 1, if track.voice { ONSET } else { UNVOICED }).await;
    frames(&tx, 6, if track.voice { BODY } else { QUIET }).await;
    frames(&tx, TAIL, QUIET).await;
    // Barrier well past both the quiet timeout and the end of a spoken
    // command. Read counters before draining exactly the published clips.
    wait_for_frames(&service, (sent + 7 + TAIL) as u64).await;
    let c = counts(&service).await;
    if wait_s != 0 {
        // A delayed machine must not report a false before/after timing.
        assert!(
            before.elapsed() < Duration::from_secs(wait_s + 1),
            "{track:?}: {:?}",
            before.elapsed()
        );
    }
    assert_eq!(c.detected, c.no_speech + c.published, "{track:?} {c:?}");
    assert!(c.published <= 1, "{track:?} {c:?}");
    let mut kept = 0;
    let mut cut = false;
    let mut decision = None;
    let publication = if c.published == 0 {
        Publication::None
    } else {
        let clip = stream.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        assert!(track.voice, "published without any speech: {track:?}");
        let (blocks, partial) = clip.pcm_f32le.as_chunks::<BYTES>();
        assert!(partial.is_empty());
        let marker = ONSET.to_le_bytes().repeat(FRAME_SAMPLES);
        let offsets: Vec<_> = blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.as_slice() == marker.as_slice()).then_some(i))
            .collect();
        assert_eq!(offsets.len(), 1, "{track:?}");
        let lead = LEAD.to_le_bytes().repeat(FRAME_SAMPLES);
        kept = blocks[..offsets[0]]
            .iter()
            .rev()
            .take_while(|b| b.as_slice() == lead.as_slice())
            .count();
        cut = clip.leading_speech_cut;
        decision = Some((
            clip.pcm_f32le[offsets[0] * BYTES..].to_vec(),
            clip.rms.to_bits(),
        ));
        assert!(kept <= track.lead);
        let from = (offsets[0] + 1) * BYTES;
        let body = BODY.to_le_bytes().repeat(6 * FRAME_SAMPLES);
        assert!(
            clip.pcm_f32le[from..].starts_with(&body),
            "lost body: {track:?}"
        );
        if clip.wake_score == prior_score {
            assert_eq!(offsets[0], 15 + track.gap, "{track:?}");
            Publication::Previous
        } else {
            assert_eq!(clip.wake_score, track.score, "{track:?}");
            assert!(offsets[0] <= 15, "{track:?}");
            Publication::Own
        }
    };
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none(), "extra publication");
    Trial {
        counts: c,
        publication,
        kept,
        cut,
        decision,
    }
}

#[tokio::test]
#[ignore = "121 s of real monotonic time with simulated rooms and no hardware"]
async fn recovery_uses_real_quiet_time_and_a_weak_peak_can_postpone_it() {
    use Publication::{None, Own};
    let cases = [
        (9, 29, 0.84, false, None),
        (9, 31, 0.84, false, Own),
        (9, 31, 0.44, false, None),
        (3, 119, 0.44, false, None),
        (3, 121, 0.44, false, Own),
        (3, 121, 0.44, true, None),
        (9, 121, 0.40, false, Own),
    ];
    let mut group = tokio::task::JoinSet::new();
    for (pulses, waited, score, refresh, expected) in cases {
        group.spawn(async move {
            let track = Track {
                pulses,
                gap: 40,
                score,
                voice: true,
                lead: 0,
            };
            let t = run(track, FIRST_SCORE, waited, refresh).await;
            let blocked = t.counts.guard_blocked_frames;
            eprintln!(
                "quiet_recovery pulses={pulses} wait_s={waited} score={score} refresh={refresh} publication={:?} blocked={blocked}",
                t.publication
            );
            assert_eq!(t.publication, expected, "{track:?}");
            assert_eq!(blocked, u64::from(refresh) + u64::from(expected == None));
        });
    }
    tokio::time::timeout(Duration::from_secs(130), async {
        while let Some(result) = group.join_next().await {
            result.unwrap();
        }
    })
    .await
    .unwrap();
}

async fn quick(track: Track) -> Trial {
    quick_with_prior(track, FIRST_SCORE).await
}

async fn quick_with_prior(track: Track, prior_score: f32) -> Trial {
    tokio::time::timeout(Duration::from_secs(5), run(track, prior_score, 0, false))
        .await
        .unwrap()
}

#[tokio::test]
async fn nine_unvoiced_peaks_need_not_be_nine_rejected_endpoints() {
    use Publication::{None, Own};
    let track = Track {
        pulses: 9,
        gap: 40,
        score: 0.84,
        voice: true,
        lead: 0,
    };
    for (prior, rejected, blocked, publication) in [
        (0.39, 0, 0, Own),
        (0.40, 3, 6, Own),
        (0.44, 3, 6, Own),
        (0.45, 9, 1, None),
        (0.90, 9, 1, None),
    ] {
        let t = quick_with_prior(track, prior).await;
        let observed = (
            t.counts.no_speech,
            t.counts.guard_blocked_frames,
            t.publication,
        );
        eprintln!("quiet_hysteresis pulses=9 first_score={prior} next=0.84 observed={observed:?}");
        assert_eq!(observed, (rejected, blocked, publication));
    }
}

#[tokio::test]
async fn same_spoken_input_at_the_thresholds_before_and_after_the_quiet_deadline() {
    // These are synthetic detector inputs, not detector accuracy. Each
    // score gets its own room so a probe cannot alter the next guard state.
    let scores = [0.40, 0.44, 0.45, 0.60, 0.84];
    for pulses in [0, 3, 9] {
        for gap in [8, 30, 31, 32, 33, 40] {
            let mut outcomes = Vec::new();
            for score in scores {
                let track = Track {
                    pulses,
                    gap,
                    score,
                    voice: true,
                    lead: 0,
                };
                let t = quick(track).await;
                let label = match (t.publication, t.counts.guard_blocked_frames) {
                    (Publication::Own, 0) => "own",
                    (Publication::Previous, 0) => "previous",
                    (Publication::None, 0) => "lost",
                    (Publication::None, 1) => "guard",
                    _ => panic!("unexpected counters: {track:?} {:?}", t.counts),
                };
                assert_eq!(
                    t.counts.no_speech + u64::from(t.publication == Publication::Previous),
                    pulses as u64,
                    "{track:?}"
                );
                outcomes.push(label);
            }
            eprintln!(
                "quiet_pressure pulses={pulses} gap_ms={} scores={scores:?} outcomes={outcomes:?}",
                gap * 80
            );
            let expected = match (pulses, gap) {
                (0, _) => ["own"; 5],
                (_, 8 | 30) => ["previous"; 5],
                (_, 31 | 32) => ["lost"; 5],
                (3, _) => ["guard", "guard", "own", "own", "own"],
                (9, _) => ["guard"; 5],
                _ => unreachable!(),
            };
            assert_eq!(outcomes, expected);
        }
    }
}

#[tokio::test]
async fn unvoiced_pulses_and_unaddressed_speech_are_distinct_controls() {
    // A published command here is exposure at the capture boundary.
    // No speech recognizer, intent, authorization or device is involved.
    for pulses in [0, 3, 9] {
        let mut exposed = 0;
        for gap in [8, 30, 31, 32, 33] {
            let control = Track {
                pulses,
                gap,
                score: 0.85,
                voice: false,
                lead: 0,
            };
            let quiet = quick(control).await;
            assert_eq!(quiet.publication, Publication::None);
            let voice = quick(Track {
                score: 0.,
                voice: true,
                ..control
            })
            .await;
            if pulses != 0 && gap <= 30 {
                assert_eq!(voice.publication, Publication::Previous);
                exposed += 1;
            } else {
                assert_eq!(voice.publication, Publication::None);
            }
        }
        eprintln!("quiet_controls pulses={pulses} silence=0/5 unaddressed={exposed}/5");
    }
}

#[tokio::test]
async fn count_exact_prefix_frames_when_the_word_straddles_a_rejected_claim() {
    // The wake score appears two voiced frames after the word began.
    // A new wake score and an intact body alone do not prove that the
    // opening syllable survived. Measure it separately on identical PCM.
    for (pulses, score) in [(0, 0.84), (3, 0.84), (9, 0.85)] {
        let mut frames_lost = Vec::new();
        let mut flagged = Vec::new();
        for gap in [31, 32, 33, 34, 35] {
            let track = Track {
                pulses,
                gap,
                score,
                voice: true,
                lead: 2,
            };
            let t = quick(track).await;
            assert_ne!(t.publication, Publication::None, "{track:?}");
            frames_lost.push(track.lead - t.kept);
            flagged.push(t.cut);
        }
        eprintln!(
            "quiet_prefix pulses={pulses} score={score} gap_frames=31..35 lost_frames={frames_lost:?} leading_speech_cut={flagged:?}"
        );
        assert_eq!(frames_lost, [0; 5]);
        assert_eq!(flagged, [false; 5]);
    }
}

#[tokio::test]
async fn rejected_onset_is_context_only_for_the_new_primary() {
    for (pulses, score) in [(1, 0.40), (3, 0.45), (9, 0.85)] {
        for (gap, lead) in [(33, 1), (33, 2), (34, 2)] {
            let track = Track {
                pulses,
                gap,
                lead,
                score,
                voice: true,
            };
            // Same VAD, RMS and samples on all frames starting at 33.
            // Only the rejected endpoint's final frames differ.
            let control = quick(Track {
                lead: gap - 33,
                ..track
            })
            .await;
            let t = quick(track).await;
            for clip in [&control, &t] {
                assert_eq!(clip.publication, Publication::Own, "{track:?}");
                assert_eq!(clip.counts.no_speech, pulses as u64, "{track:?}");
                assert_eq!(clip.counts.detected, pulses as u64 + 1);
                assert_eq!(clip.counts.guard_blocked_frames, 0);
                assert!(!clip.cut);
            }
            assert_eq!(t.decision, control.decision, "{track:?}");
            assert_eq!(control.kept, gap - 33, "{track:?}");
            assert_eq!(t.kept, lead, "{track:?}");
        }
    }
}

#[tokio::test]
async fn rejected_onset_is_spent_after_two_frames_or_a_guard_veto() {
    for (gap, lead) in [(34, 3), (35, 3), (35, 4)] {
        let t = quick(Track {
            pulses: 3,
            gap,
            lead,
            score: 0.84,
            voice: true,
        })
        .await;
        assert_eq!(t.publication, Publication::Own);
        assert_eq!(t.kept, gap - 33);
    }
    for score in [0.40, 0.45, 0.84] {
        let t = quick(Track {
            pulses: 9,
            gap: 33,
            lead: 2,
            score,
            voice: true,
        })
        .await;
        assert_eq!(t.publication, Publication::None);
        assert_eq!(t.counts.no_speech, 9);
        assert_eq!(t.counts.guard_blocked_frames, 1);
    }
}
