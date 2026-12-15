//! Two primary peaks under one live endpoint. The primary scores and VAD
//! are synthetic. The capture ring, endpoint, arbiter and publisher are real.
//! Durations below are captured PCM, never wall latency or proof of intent.

use super::*;
use futures_util::FutureExt;
use nexa_audiod::arbiter::WakeArbiter;
use nexa_proto::v1::{AudioUtterance, WakeCounters};
use serde_json::{Value, json};

const FIRST: usize = 24;
const POST: usize = 6;
const BYTES: usize = FRAME_SAMPLES * 4;
const CLEAR: f32 = 0.98;
const ROOMS: [&str; 2] = ["living", "hall"];

#[derive(Clone)]
struct Track {
    samples: Vec<f32>,
    gap: usize,
    threshold: f32,
    first: f32,
    second: f32,
}

impl Track {
    fn new(gap: usize, first: f32, impact: f32, lead: usize, user: f32) -> Self {
        let second = FIRST + gap;
        let mut samples = vec![0.; second + POST + 1];
        samples[FIRST] = impact;
        samples[second - lead..second].fill(user * 0.8);
        samples[second] = user;
        samples[second + 1..].fill(user * 0.9);
        Self {
            samples,
            gap,
            threshold: 0.4,
            first,
            second: CLEAR,
        }
    }

    fn second_at(&self) -> usize {
        FIRST + self.gap
    }
}

struct Scores {
    index: usize,
    first: f32,
    second_at: usize,
    second: f32,
}

impl WakeEngine for Scores {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        let index = self.index;
        self.index += 1;
        Ok(if index == FIRST {
            self.first
        } else if index == self.second_at {
            self.second
        } else {
            0.
        })
    }
}

struct Trial {
    clips: Vec<AudioUtterance>,
    counts: Vec<WakeCounters>,
}

impl Trial {
    fn one(&self) -> &AudioUtterance {
        assert_eq!(self.clips.len(), 1, "counts={:?}", self.counts);
        &self.clips[0]
    }
}

// Complete every onset before any trailing silence. A barrier one frame
// beyond each endpoint removes worker scheduling from the selected order.
// Accelerated two-room runs measure overlapping live claims, not wall
// clock expiry of a reserve. Both rooms finish only after these barriers.
async fn run(tracks: &[Track], reverse: bool) -> Trial {
    let (_, service) = services();
    let (stop, shutdown) = watch::channel(false);
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let mut workers = Vec::new();
    for (i, track) in tracks.iter().enumerate() {
        let (tx, rx) = mpsc::channel(64);
        let scores = Scores {
            index: 0,
            first: track.first,
            second_at: track.second_at(),
            second: track.second,
        };
        let worker = RoomPipeline::new(
            &room(ROOMS[i]),
            FrameSource(rx),
            Detector,
            scores,
            track.threshold,
        )
        .with_arbiter(arbiter.clone());
        let handle = tokio::spawn(worker.run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown.clone(),
        ));
        for &level in &track.samples {
            frames(&tx, 1, level).await;
        }
        wait_for_input(&service, Some(ROOMS[i]), track.samples.len() as u64).await;
        workers.push((tx, handle));
    }
    for turn in 0..tracks.len() {
        let i = if reverse {
            tracks.len() - 1 - turn
        } else {
            turn
        };
        frames(&workers[i].0, 40, 0.).await;
        wait_for_input(
            &service,
            Some(ROOMS[i]),
            (tracks[i].samples.len() + 40) as u64,
        )
        .await;
    }
    // Let the reserve observe a competing room's rejection or selection.
    for (i, (tx, _)) in workers.iter().enumerate() {
        frames(tx, 2, 0.).await;
        wait_for_input(
            &service,
            Some(ROOMS[i]),
            (tracks[i].samples.len() + 42) as u64,
        )
        .await;
    }
    // Counts synchronize publication; a short receive timeout cannot count
    // a merely delayed command as a miss or hide a duplicate.
    let counts = loop {
        let mut state = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        let rows: Vec<_> = ROOMS[..tracks.len()]
            .iter()
            .map(|&id| {
                state
                    .microphones
                    .iter_mut()
                    .find(|m| m.room_id == id)
                    .unwrap()
                    .wake
                    .take()
                    .unwrap()
            })
            .collect();
        if rows.iter().all(|c| c.published == c.selected) {
            break rows;
        }
        assert!(rows.iter().all(|c| c.dropped == 0), "{rows:?}");
        tokio::task::yield_now().await;
    };
    let mut clips = Vec::new();
    for c in &counts {
        assert_eq!(
            c.detected,
            c.selected + c.no_speech + c.incomplete + c.yielded,
            "{counts:?}"
        );
        assert_eq!(c.dropped, 0);
        for _ in 0..c.published {
            clips.push(stream.next().await.unwrap().unwrap());
        }
    }
    stop.send_replace(true);
    for (_, handle) in workers {
        handle.await.unwrap().unwrap();
    }
    assert!(stream.next().now_or_never().is_none());
    Trial { clips, counts }
}

// A synthetic frame is constant. Verify every sample, then locate the
// unique second marker and every subsequent user block in the actual bytes.
fn markers(clip: &AudioUtterance) -> Vec<f32> {
    let (blocks, tail) = clip.pcm_f32le.as_chunks::<BYTES>();
    // A complete endpoint at the exact 5 s cap can have 40 ms of
    // trailing quiet. Never ignore missing word data or a partial sample.
    if !tail.is_empty() {
        assert_eq!(tail.len(), BYTES / 2);
        assert!(tail.iter().all(|&b| b == 0));
    }
    blocks
        .iter()
        .map(|block| {
            let first: [u8; 4] = block[..4].try_into().unwrap();
            assert!(block.as_chunks::<4>().0.iter().all(|s| *s == first));
            f32::from_le_bytes(first)
        })
        .collect()
}

fn report(name: &str, tracks: &[Track], reverse: bool, trial: &Trial) {
    let captures: Vec<Value> = trial
        .clips
        .iter()
        .map(|clip| {
            let i = ROOMS.iter().position(|&id| id == clip.room_id).unwrap();
            let track = &tracks[i];
            let witness = &track.samples[track.second_at()..];
            let pcm = markers(clip);
            let offset = pcm.windows(witness.len()).position(|w| w == witness);
            json!({
                "room": clip.room_id, "kind": clip.kind().as_str_name(), "score": clip.wake_score,
                "bytes": clip.pcm_f32le.len(), "before_second_bytes": offset.map(|n| n * BYTES),
                "tail_ms": offset.map(|n| (clip.pcm_f32le.len() - (n + witness.len()) * BYTES) / 64),
                "solo": clip.uncontested_wake, "ambiguous": clip.ambiguous_source,
                "cut": clip.leading_speech_cut, "parent": !clip.follow_up_of.is_empty()
            })
        })
        .collect();
    let stats: Vec<_> = trial
        .counts
        .iter()
        .map(|c| {
            json!({
                "detected": c.detected, "rejected": c.no_speech, "incomplete": c.incomplete,
                "yielded": c.yielded, "published": c.published, "recovered": c.recovered
            })
        })
        .collect();
    let row = json!({
        "case": name, "gap_ms": (tracks[0].second_at() - FIRST) * 80,
        "thresholds": tracks.iter().map(|t| t.threshold).collect::<Vec<_>>(),
        "scores": tracks.iter().map(|t| [t.first,t.second]).collect::<Vec<_>>(),
        "peer_first": reverse, "counts": stats, "captures": captures
    });
    eprintln!("vad_mask {row}");
}

async fn measure(name: &str, tracks: &[Track], reverse: bool) -> Trial {
    let trial = tokio::time::timeout(Duration::from_secs(5), run(tracks, reverse))
        .await
        .unwrap();
    report(name, tracks, reverse, &trial);
    trial
}

fn intact(clip: &AudioUtterance, track: &Track) -> usize {
    let witness = &track.samples[track.second_at()..];
    let pcm = markers(clip);
    let mut offsets = pcm
        .windows(witness.len())
        .enumerate()
        .filter_map(|(i, w)| (w == witness).then_some(i));
    let before = offsets.next().unwrap();
    assert!(offsets.next().is_none(), "duplicate user audio");
    assert!(pcm[before + witness.len()..].iter().all(|&v| v == 0.));
    assert_eq!(
        &pcm[..before],
        &track.samples[track.second_at() - before..track.second_at()]
    );
    before
}

#[tokio::test]
async fn identical_pcm_with_and_without_an_unvoiced_primary_before_the_clear_wake() {
    for (name, first, impact, lead, user) in [
        ("digital_silence", 0.41, 0., 0, 0.016),
        ("below_floor", 0.44, 0.0005, 2, 0.062),
        ("impact", 0.72, -0.28, 0, 0.042),
    ] {
        let mut stale = 0;
        let mut missing = 0;
        let mut extra_bytes = 0;
        for gap in [8, 12, 15, 16, 20, 24, 28, 30, 31, 32, 33] {
            let track = Track::new(gap, first, impact, lead, user);
            let mut reference = track.clone();
            reference.first = 0.;
            let baseline = measure(name, &[reference], false).await;
            let clean = baseline.one();
            assert_eq!(clean.kind(), UtteranceKind::Command);
            assert_eq!(clean.wake_score, CLEAR);
            let before = intact(clean, &track);
            let trial = measure(name, std::slice::from_ref(&track), false).await;
            if trial.clips.is_empty() {
                assert!(lead == 0 && matches!(gap, 31 | 32), "{name}, gap {gap}");
                missing += 1;
                assert_eq!(trial.counts[0].no_speech, 1);
                continue;
            }
            let clip = trial.one();
            assert_eq!(clip.kind(), UtteranceKind::Command);
            assert!(clip.follow_up_of.is_empty());
            let offset = intact(clip, &track);
            extra_bytes += offset.saturating_sub(before) * BYTES;
            stale += usize::from(clip.wake_score == first);
        }
        eprintln!(
            "vad_mask_summary case={name} pairs=11 stale={stale} missing={missing} extra_prefix_bytes={extra_bytes}"
        );
    }
}

#[tokio::test]
async fn no_loss_when_speech_begins_on_the_last_two_frames() {
    for gap in [31, 32] {
        let track = Track::new(gap, 0.41, 0., 0, 0.07);
        let trial = measure("deadline", std::slice::from_ref(&track), false).await;
        // No change to the original claim, score or pre-roll.
        let clip = trial.one();
        assert_eq!(clip.wake_score, track.first);
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(clip.follow_up_of.is_empty());
        assert_eq!(trial.counts[0].detected, 1);
        assert_eq!(intact(clip, &track), 15 + gap);
    }
}

#[tokio::test]
async fn two_detections_without_any_voice_never_create_a_command() {
    for gap in [8, 15, 24, 32, 33] {
        for impact in [0., -0.31] {
            let track = Track::new(gap, 0.43, impact, 0, 0.);
            let trial = measure("no_user", &[track], false).await;
            assert!(trial.clips.is_empty());
            assert!(trial.counts[0].no_speech > 0);
        }
    }
}

#[tokio::test]
async fn a_pause_or_a_second_score_in_the_same_phrase_preserves_the_prefix_and_veto() {
    for (name, voiced_before, continuous, second) in [
        ("pause_after_name", 4, false, 0.),
        ("repeat_in_speech", 4, true, CLEAR),
        ("clipped_quote", FIRST, true, CLEAR),
    ] {
        for gap in [8, 12, 15, 24, 32] {
            if !continuous && gap > 15 {
                continue; // Beyond the existing 1.2 s pre-roll-only settle.
            }
            let mut track = Track::new(gap, 0.57, 0.025, 0, 0.058);
            track.samples[FIRST - voiced_before..FIRST].fill(0.031);
            if continuous {
                track.samples[FIRST + 1..FIRST + gap].fill(0.022);
            }
            track.second = second;
            let trial = measure(name, std::slice::from_ref(&track), false).await;
            let clip = trial.one();
            assert_eq!(clip.kind(), UtteranceKind::Command);
            assert!(clip.follow_up_of.is_empty());
            assert_eq!(clip.leading_speech_cut, voiced_before == FIRST);
            assert_eq!(
                clip.wake_score, track.first,
                "do not upgrade an existing phrase"
            );
            assert!(intact(clip, &track) >= gap + voiced_before.min(15));
        }
    }
}

#[tokio::test]
async fn a_silent_claim_or_impact_in_another_room_never_proves_locality() {
    for (name, impact, here, peer) in [
        ("silent_peer", 0., 0., 0.060),
        ("impact_only", -0.30, 0., 0.060),
        ("distant_with_impact", -0.30, 0.016, 0.060),
        ("equal_voice", 0., 0.060, 0.060),
        ("strong_here", 0., 0.060, 0.016),
    ] {
        for gap in [8, 15] {
            let mut local = Track::new(gap, 0.41, impact, 0, here);
            local.second = if here > 0. { 0.92 } else { 0. };
            let tracks = [local, Track::new(gap, 0., 0., 0, peer)];
            for reverse in [false, true] {
                let trial = measure(name, &tracks, reverse).await;
                let clip = trial.one();
                let winner = usize::from(here <= peer);
                assert_eq!(clip.room_id, ROOMS[winner]);
                intact(clip, &tracks[winner]);
                assert!(!clip.uncontested_wake && clip.follow_up_of.is_empty());
                assert_eq!(clip.ambiguous_source, here == 0. || here == peer);
                assert_eq!(
                    clip.kind(),
                    if here == 0. && impact != 0. {
                        UtteranceKind::RecoveredCommand
                    } else {
                        UtteranceKind::Command
                    }
                );
            }
        }
    }
}

#[tokio::test]
async fn a_long_body_and_its_final_correction_are_never_dispatched_truncated() {
    // The 33-frame body includes a 320 ms pause before an eight-frame
    // correction. It fits the 5 s cap measured from the clear wake alone.
    for gap in [8, 20, 22, 23, 24, 28, 30, 31, 32, 33] {
        let mut track = Track::new(gap, 0.41, 0., 0, 0.064);
        track.samples.extend([0.036; 14]);
        track.samples.extend([0.; 4]);
        track.samples.extend([0.028; 8]);
        let mut reference = track.clone();
        reference.first = 0.;
        let baseline = measure("late_correction", &[reference], false).await;
        intact(baseline.one(), &track);
        let trial = measure("late_correction", std::slice::from_ref(&track), false).await;
        if trial.clips.is_empty() {
            // A late start consumes the original time budget. Dropping the
            // entire request is safer than losing the final correction.
            assert!((24..=32).contains(&gap), "gap {gap}");
            let counts = &trial.counts[0];
            assert_eq!(counts.incomplete + counts.no_speech, 1);
        } else {
            let clip = trial.one();
            intact(clip, &track);
            if gap <= 32 {
                assert_eq!(clip.wake_score, track.first);
                assert!(clip.pcm_f32le.len() <= 16 * BYTES + 5 * 16_000 * 4);
            }
        }
    }
}

#[tokio::test]
async fn a_weak_score_or_an_unvoiced_pulse_does_not_extend_the_expiring_claim() {
    for gap in [31, 32] {
        for second in [0., 0.44, 0.8499, CLEAR] {
            let mut track = Track::new(gap, 0.41, 0., 0, 0.052);
            track.second = second;
            if second == CLEAR {
                // Enough energy but no VAD at the renewed peak.
                track.samples[FIRST + gap] *= -1.;
            }
            let trial = measure("weak_or_unvoiced", &[track], false).await;
            assert!(trial.clips.is_empty());
            assert_eq!(trial.counts[0].no_speech, 1);
        }
    }
}

#[tokio::test]
async fn short_earlier_voice_is_not_a_silent_opening() {
    for gap in [31, 32] {
        for prior in 0..=2 {
            let mut track = Track::new(gap, 0.41, 0., 0, 0.052);
            if prior == 0 {
                track.samples[FIRST] = 0.035;
            } else {
                track.samples[FIRST - prior..FIRST].fill(0.035);
            }
            let trial = measure("earlier_voice", &[track], false).await;
            assert!(trial.clips.is_empty());
            assert_eq!(trial.counts[0].no_speech, 1);
        }
    }
}

#[tokio::test]
async fn a_renewed_peak_must_clear_both_the_local_floor_and_the_override() {
    for gap in [31, 32] {
        for (threshold, other, accepted) in
            [(0.4, 0.85, true), (0.95, 0.9499, false), (0.95, 0.95, true)]
        {
            let mut track = Track::new(gap, 0.97, 0., 0, 0.046);
            track.threshold = threshold;
            track.second = other;
            let trial = measure("configured_floor", std::slice::from_ref(&track), false).await;
            if accepted {
                let clip = trial.one();
                assert_eq!(clip.wake_score, track.first);
                intact(clip, &track);
            } else {
                assert!(trial.clips.is_empty());
                assert_eq!(trial.counts[0].no_speech, 1);
            }
        }
    }
}

#[tokio::test]
async fn a_renewed_peak_cannot_win_a_tie_or_promote_an_overlapping_room_to_solo() {
    // Equal sustained voices must still be ranked by original scores
    // (0.41 vs 0.90), never by the stronger in-capture observation (0.99).
    for gap in [31, 32] {
        for (here, peer) in [(0.016, 0.06), (0.06, 0.016), (0.06, 0.06)] {
            let mut tracks = [
                Track::new(gap, 0.41, -0.30, 0, here),
                Track::new(gap, 0., 0., 0, peer),
            ];
            tracks[0].second = 0.99;
            tracks[1].second = 0.90;
            for reverse in [false, true] {
                let trial = measure("deadline_peer", &tracks, reverse).await;
                let clip = trial.one();
                let winner = usize::from(here <= peer);
                assert_eq!(clip.room_id, ROOMS[winner]);
                assert_eq!(clip.wake_score, [0.41, 0.90][winner]);
                assert_eq!(clip.kind(), UtteranceKind::Command);
                assert!(trial.counts.iter().all(|c| c.detected == 1));
                assert!(!clip.uncontested_wake && clip.follow_up_of.is_empty());
                assert_eq!(clip.ambiguous_source, here == peer);
                intact(clip, &tracks[winner]);
            }
        }
    }
}

// Start a simulated local response after one or two jointly voiced blocks,
// then interrupt it with voice. The test speaker is a paced sink over UDS.
async fn interrupt_during_confirmation(
    service: &Arc<AudioService<Ma1260, Simulation>>,
    tx: &mpsc::Sender<Result<f32, AudioError>>,
) {
    use nexa_proto::v1::PlayAudioChunk;

    let (mut client, server, _socket) = playback::connect(service.clone()).await;
    let response = tokio::spawn(async move {
        client
            .play_audio_stream(tokio_stream::iter([PlayAudioChunk {
                playback_id: "boundary".into(),
                zone_id: "zone_living".into(),
                sample_rate: 24_000,
                // Digital quiet avoids conflating the speaker's busy flag
                // with an echo veto on the synthetic microphone markers.
                pcm_f32le: vec![0; 3 * 24_000 * 4],
                barge_in_token: "boundary-token".into(),
                is_final: true,
                priority: 1,
            }]))
            .await
            .unwrap()
            .into_inner()
    });
    while !service
        .get_zones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .zones[0]
        .speaking
    {
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    frames(tx, 2, 0.041).await;
    let receipt = response.await.unwrap();
    assert!(receipt.interrupted_by_barge_in && !receipt.completed);
    server.abort();
}

async fn successive_captures(gap: usize, play_after: Option<usize>) {
    use nexa_proto::v1::ZoneState;

    let (capture, _) = services();
    let service = Arc::new(
        AudioService::new(
            capture,
            Ma1260::new(Ma1260Connection::Simulation),
            Simulation,
            [ZoneState {
                zone_id: "zone_living".into(),
                room_id: "living".into(),
                ma1260_zone: 1,
                ..Default::default()
            }],
        )
        .unwrap(),
    );
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(64);
    let worker = tokio::spawn(
        RoomPipeline::new(
            &room("living"),
            FrameSource(rx),
            Detector,
            MarginalWake,
            0.4,
        )
        .run(
            service.clone(),
            Arc::new(SharedShadow::new(SilentShadowStub)),
            shutdown,
        ),
    );
    frames(&tx, FIRST, 0.).await;
    frames(&tx, 1, 0.001).await; // score 0.42, VAD 0
    frames(&tx, gap - 1, 0.).await;
    frames(&tx, 1, 0.75).await; // score 0.90, VAD 1
    if let Some(n) = play_after {
        frames(&tx, n - 1, 0.028).await;
        // Current-thread runtime: playback is observed synchronously with
        // the frame counter, before the inference worker is awaited.
        wait_for_frames(&service, (FIRST + gap + n) as u64).await;
        interrupt_during_confirmation(&service, &tx).await;
        frames(&tx, 1, 0.65).await; // fresh wake after interruption
    }
    frames(&tx, 6, 0.055).await;
    frames(&tx, 11, 0.).await;
    let first = stream.next().await.unwrap().unwrap();
    let pcm = markers(&first);
    assert_eq!(first.kind(), UtteranceKind::Command);
    assert!(first.follow_up_of.is_empty());
    if play_after.is_some() {
        assert_eq!(first.wake_score, 0.9);
        assert!(pcm.contains(&0.65));
        assert!(!pcm.iter().any(|x| [0.001, 0.75, 0.028].contains(x)));
    } else {
        assert_eq!(first.wake_score, 0.42);
        assert_eq!(pcm[15], 0.001);
        assert_eq!(pcm[15 + gap], 0.75);
    }

    // A long contiguous lead-in to a new name is clipped. The next
    // activation must still carry that veto, without reusing the old PCM.
    frames(&tx, FIRST, 0.031).await;
    frames(&tx, 1, 0.88).await;
    frames(&tx, 5, 0.026).await;
    frames(&tx, 12, 0.).await;
    let next = stream.next().await.unwrap().unwrap();
    assert_eq!(next.kind(), UtteranceKind::Command);
    assert_ne!(next.utterance_id, first.utterance_id);
    assert!(next.leading_speech_cut);
    let pcm = markers(&next);
    assert_eq!(&pcm[..15], &[0.031; 15]);
    assert_eq!(pcm[15], 0.88);
    assert!(!pcm.iter().any(|x| [0.001, 0.75, 0.65, 0.055].contains(x)));

    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let counts = snapshot.microphones[0].wake.as_ref().unwrap();
    assert_eq!(counts.detected, 2 + u64::from(play_after.is_some()));
    assert_eq!(counts.no_speech, u64::from(play_after.is_some()));
    assert_eq!(
        (counts.selected, counts.published, counts.dropped),
        (2, 2, 0)
    );
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none());
}

#[tokio::test]
async fn an_interruption_aborts_the_pending_onset_once_and_preserves_the_next_prefix_veto() {
    for gap in [31, 32] {
        for play_after in [None, Some(1), Some(2)] {
            tokio::time::timeout(Duration::from_secs(6), successive_captures(gap, play_after))
                .await
                .unwrap();
        }
    }
}
