//! HF30. Move only the detector crossing by 80 ms on identical mono PCM.
//! One real room pipeline and one command subscriber per trial. Levels, VAD
//! and detector scores are synthetic. No recognition, admission or action.

use super::*;
use futures_util::FutureExt;
use nexa_audiod::traits::DisabledShadow;
use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};

const ROOMS: [(&str, i16, i16); 2] = [("escritorio", 32, 96), ("living", 40, 108)];
const START: usize = 20;
const NAME: [i16; 6] = [640, 896, 704, 768, 1024, 1024];
const LAST: usize = START + NAME.len() - 1;
const END: usize = LAST + 1 + 66; // Beyond the five-second cap in both alignments.

struct Vad;

impl VadEngine for Vad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        Ok(if samples[0] >= 200. / 32768. {
            0.95
        } else {
            0.02
        })
    }
}

struct Crossing {
    frame: usize,
    at: usize,
    score: f32,
}

impl WakeEngine for Crossing {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let current = self.frame;
        self.frame += 1;
        if current == self.at {
            assert_eq!(samples[0], 1024. / 32768.);
            Ok(self.score)
        } else {
            Ok(0.)
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Signal {
    Request(i16),
    NameOnly,
    Conversation,
    Quoted,
    Resumed(usize),
    Continuing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResultKind {
    Published,
    Incomplete,
    BelowThreshold,
}

fn samples(floor: i16, background: i16, pause: usize, signal: Signal) -> Vec<i16> {
    let mut levels = vec![floor; START];
    if matches!(signal, Signal::Quoted) {
        // A prior clause is entirely outside both retained prefixes.
        levels[1..5].fill(384);
    }
    levels.extend(NAME);
    levels.extend(std::iter::repeat_n(background, pause));
    let request = |peak| [220, 232, 244, peak, 238, 226, 240, 216];
    match signal {
        Signal::Request(peak) => levels.extend(request(peak)),
        Signal::NameOnly => (),
        Signal::Conversation | Signal::Quoted => levels.extend(request(256)),
        Signal::Continuing => levels.resize(END, 256),
        Signal::Resumed(gap) => {
            levels.extend(request(256));
            levels.extend(std::iter::repeat_n(background, gap));
            levels.extend([480, 512, 448, 384]);
        }
    }
    levels.resize(END, background);
    levels
}

async fn measure(id: &str, levels: &[i16], at: usize, signal: Signal) -> ResultKind {
    let score = if matches!(signal, Signal::Conversation) {
        0.39
    } else {
        0.90
    };
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (stop, shutdown) = watch::channel(false);
    let (tx, rx) = mpsc::channel(2);
    let pipe = RoomPipeline::new(
        &room(id),
        FrameSource(rx),
        Vad,
        Crossing {
            frame: 0,
            at,
            score,
        },
        0.4,
    );
    let worker = tokio::spawn(pipe.run(
        service.clone(),
        Arc::new(SharedShadow::new(DisabledShadow)),
        shutdown,
    ));
    let mut tick = tokio::time::interval(Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    for &level in levels {
        tick.tick().await;
        frames(&tx, 1, f32::from(level) / 32768.).await;
    }
    wait_for_frames(&service, END as u64).await;
    let state = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(state.microphones.len(), 1);
    let mic = &state.microphones[0];
    assert_eq!(mic.room_id, id);
    assert_eq!((mic.frames_captured, mic.recoveries), (END as u64, 0));
    let peak = mic.wake_peak.as_ref().unwrap();
    assert_eq!((peak.score, peak.threshold), (score, 0.4));
    let w = mic.wake.as_ref().unwrap();
    assert_eq!(w.detected, u64::from(score >= peak.threshold));
    // Each capture publishes the previous frame's completed inference.
    let voiced = levels[..END - 1].iter().filter(|&&x| x >= 200).count();
    assert_eq!(w.guard_normal_voice_frames, voiced as u64);
    assert_eq!(w.guard_blocked_frames + w.playback_blocked_frames, 0);
    assert_eq!(w.dropped + w.no_speech + w.recovered + w.yielded, 0);
    assert_eq!(w.detected, w.published + w.incomplete);
    assert_eq!(w.selected, w.published);
    // An actual rejection counter is required for a miss. A slow receiver
    // or timeout cannot turn a publication into a measured loss.
    let result = if w.published == 1 {
        let u = stream.next().await.unwrap().unwrap();
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert_eq!(u.room_id, id);
        assert_eq!(u.wake_score, score);
        assert!(u.uncontested_wake && !u.ambiguous_source);
        assert_eq!(u.leading_speech_cut, matches!(signal, Signal::Quoted));
        assert!(u.follow_up_of.is_empty() && u.channels.is_none());
        let first = at - 15;
        let size = 4 * FRAME_SAMPLES;
        assert_eq!(u.pcm_f32le.len() % size, 0);
        let through = first + u.pcm_f32le.len() / size;
        let end = levels.iter().rposition(|&level| level >= 200).unwrap() + 1;
        assert!(
            through >= end,
            "truncated at {through}, speech ends at {end}"
        );
        assert!(
            u.pcm_f32le.iter().copied().eq(levels[first..through]
                .iter()
                .flat_map(|&x| (f32::from(x) / 32768.).to_le_bytes().repeat(FRAME_SAMPLES)))
        );
        let tail = service
            .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
                room_id: u.room_id,
                utterance_id: u.utterance_id,
                capture_epoch: u.capture_epoch,
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(tail.state(), CommandTailState::Quiet);
        ResultKind::Published
    } else if w.incomplete == 1 {
        ResultKind::Incomplete
    } else {
        ResultKind::BelowThreshold
    };
    stop.send_replace(true);
    worker.await.unwrap().unwrap();
    assert!(stream.next().now_or_never().is_none());
    result
}

async fn pair(
    id: &'static str,
    floor: i16,
    background: i16,
    pause: usize,
    signal: Signal,
) -> [ResultKind; 2] {
    let levels = samples(floor, background, pause, signal);
    let (early, last) = tokio::join!(
        measure(id, &levels, LAST - 1, signal),
        measure(id, &levels, LAST, signal)
    );
    println!(
        "HF30 room={id} floor={floor} background={background} pause={pause} signal={signal:?} early={early:?} last={last:?}"
    );
    [early, last]
}

#[tokio::test]
async fn shifting_the_crossing_by_one_frame_can_lose_the_entire_soft_request() {
    use ResultKind::*;
    tokio::time::timeout(Duration::from_secs(20), async {
        let mut runs = tokio::task::JoinSet::new();
        for (id, floor, raised) in ROOMS {
            // At 262/32768 the post-trigger peak is just below 0.008.
            // The raised background stays above the energy release threshold
            // even after VAD ends. A one-frame earlier crossing leaves a
            // strong syllable of the name in the endpoint's own evidence.
            for pause in [0, 3, 6] {
                for (bg, peak, last) in [
                    (floor, 256, Published),
                    (raised, 256, Incomplete),
                    (raised, 262, Incomplete),
                    (raised, 263, Published),
                ] {
                    runs.spawn(async move {
                        let seen = pair(id, floor, bg, pause, Signal::Request(peak)).await;
                        (seen != [Published, last]).then_some((id, bg, pause, peak, seen))
                    });
                }
            }
        }
        let mut failures = Vec::new();
        while let Some(result) = runs.join_next().await {
            if let Some(row) = result.unwrap() {
                failures.push(row);
            }
        }
        failures.sort_by_key(|&(id, bg, pause, peak, _)| (id, bg, pause, peak));
        assert!(
            failures.is_empty(),
            "(room, floor after name, pause, peak, outcomes) {failures:?}"
        );
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn a_name_alone_is_not_a_request_and_resumed_speech_must_stay_in_the_clip() {
    use ResultKind::*;
    tokio::time::timeout(Duration::from_secs(20), async {
        let mut runs = tokio::task::JoinSet::new();
        for (id, floor, raised) in ROOMS {
            // Published describes the raw subscriber only. A name can have
            // its own clip, and a clipped quotation still carries its veto.
            for (bg, signal, expected) in [
                (floor, Signal::NameOnly, [Published; 2]),
                (raised, Signal::NameOnly, [Published, Incomplete]),
                (raised, Signal::Conversation, [BelowThreshold; 2]),
                (raised, Signal::Continuing, [Incomplete; 2]),
                (floor, Signal::Quoted, [Published; 2]),
            ] {
                runs.spawn(async move {
                    assert_eq!(
                        pair(id, floor, bg, 0, signal).await,
                        expected,
                        "{id} {signal:?}"
                    );
                });
            }
            // With the crossing on the final syllable, both the first
            // phrase and the correction after 640/800 ms must be delivered.
            for gap in [8, 10] {
                runs.spawn(async move {
                    let signal = Signal::Resumed(gap);
                    let levels = samples(floor, raised, 0, signal);
                    assert_eq!(
                        measure(id, &levels, LAST, signal).await,
                        Published,
                        "{id} {gap}"
                    );
                });
            }
        }
        while let Some(result) = runs.join_next().await {
            result.unwrap();
        }
    })
    .await
    .unwrap();
}
