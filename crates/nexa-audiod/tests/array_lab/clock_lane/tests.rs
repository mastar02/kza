use super::*;

const N: usize = 80;

fn inputs(n: usize) -> [Input; 4] {
    std::array::from_fn(|id| {
        let mut pcm = vec![0.001; n * FRAME_SAMPLES];
        // The eighth trailing quiet frame is exactly the final frame.
        pcm[40 * FRAME_SAMPLES..72 * FRAME_SAMPLES].fill(0.0625);
        if id == 0 {
            pcm[40 * FRAME_SAMPLES..41 * FRAME_SAMPLES].fill(0.125);
        }
        Input {
            pcm: pcm.into(),
            // Unrelated proxy labels must never drive either model.
            voiced: vec![false; n],
            feed: None,
            trigger: 5,
            score: 1.,
        }
    })
}

struct Voice;
impl VadEngine for Voice {
    fn speech_probability(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if pcm[0] >= 0.0625 { 0.94 } else { 0.01 })
    }
}

struct Wake;
impl WakeEngine for Wake {
    fn wake_score(&mut self, pcm: &[f32]) -> Result<f32, AudioError> {
        Ok(if pcm[0] == 0.125 { 0.9 } else { 0.02 })
    }

    fn additional_score(&self) -> Option<f32> {
        panic!("secondary lane must not run")
    }
}

#[tokio::test]
async fn paced_sources_advance_during_one_stall_and_match_unobserved_control() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let run = |delay, observe| {
        play(
            inputs(N),
            std::array::from_fn(|_| (Voice, Wake)),
            delay,
            observe,
        )
    };
    let control = run(0, false).await;
    assert!(control.frames.iter().all(Vec::is_empty));
    let baseline = run(0, true).await;
    let observed = run(800, true).await;
    for result in [&control, &baseline, &observed] {
        assert!(result.start.elapsed() >= PERIOD * N as u32);
        assert_eq!(result.publications.len(), 1);
        let u = &result.publications[0];
        assert_eq!(u.room_id, ROOMS[0]);
        assert_eq!(u.kind(), UtteranceKind::Command);
        assert!(u.uncontested_wake && !u.ambiguous_source && !u.leading_speech_cut);
        assert!(u.pcm_f32le == control.publications[0].pcm_f32le);
        for (id, room) in ROOMS.into_iter().enumerate() {
            let wins = u64::from(id == 0);
            assert_eq!(
                result.counts[room],
                json!({
                    "detected":wins,"no_speech":0,"incomplete":0,"selected":wins,
                    "yielded":0,"published":wins,"dropped":0,"recovered":0
                })
            );
        }
    }
    let (begin, end) = observed.stall;
    assert!(end >= begin + Duration::from_millis(800));
    for (id, frames) in observed.frames.iter().enumerate() {
        assert_eq!(frames.len(), N);
        assert!(
            frames
                .iter()
                .any(|f| (begin..end).contains(&f.queued_at.unwrap()))
        );
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(frame.vad, if (40..72).contains(&i) { 0.94 } else { 0.01 });
            assert_eq!(frame.score, if i == 40 && id == 0 { 0.9 } else { 0.02 });
            assert_eq!(frame.dispatch_at.is_some(), id == 0 && i == N - 1);
            let at_zero = baseline.frames[id][i];
            assert_eq!(frame.dispatch_at.is_some(), at_zero.dispatch_at.is_some());
            assert_eq!(
                (frame.rms, frame.vad, frame.score),
                (at_zero.rms, at_zero.vad, at_zero.score)
            );
        }
        if id == 0 {
            assert!(frames[46].observed_at <= begin && frames[47].observed_at >= end);
        } else {
            assert!(frames.iter().any(|f| (begin..end).contains(&f.observed_at)));
        }
    }
}

#[test]
fn only_the_planned_cadences_and_complete_waves_are_admissible() {
    let mut signals = inputs(N);
    for ms in [0, 40, 240, 640, 800] {
        assert_eq!(plan(&signals, ms, true), N);
    }
    for (ms, on) in [(40, false), (1, true), (641, true), (u64::MAX, true)] {
        assert!(std::panic::catch_unwind(|| plan(&signals, ms, on)).is_err());
    }
    assert_eq!(plan(&inputs(188), 0, false), 188);
    for len in [79, 189] {
        assert!(std::panic::catch_unwind(|| plan(&inputs(len), 0, true)).is_err());
    }
    signals[1].voiced.pop();
    assert!(std::panic::catch_unwind(|| plan(&signals, 0, true)).is_err());
    signals[1].voiced.push(false);
    signals[3].pcm = signals[3].pcm[..N * FRAME_SAMPLES - 1].into();
    assert!(std::panic::catch_unwind(|| plan(&signals, 0, true)).is_err());
}

#[test]
fn missing_or_inconsistent_timing_cannot_become_a_witness() {
    let start = Instant::now() - Duration::from_secs(1);
    let row = LabClockFrame {
        epoch: 9,
        sequence: 1,
        queued_at: Some(start + PERIOD),
        observed_at: start + PERIOD + Duration::from_millis(1),
        rms: 0.,
        vad: 0.,
        score: 0.,
        speaking: false,
        dispatch_at: None,
    };
    let pcm = [0.; FRAME_SAMPLES];
    verify(&[row], &pcm, 9, start);
    for bad in [
        LabClockFrame { epoch: 10, ..row },
        LabClockFrame { sequence: 2, ..row },
        LabClockFrame {
            queued_at: None,
            ..row
        },
        LabClockFrame {
            queued_at: Some(start),
            ..row
        },
        LabClockFrame {
            queued_at: Some(start + PERIOD * 2),
            ..row
        },
        LabClockFrame {
            dispatch_at: Some(start),
            ..row
        },
        LabClockFrame {
            speaking: true,
            ..row
        },
        LabClockFrame { rms: 0.1, ..row },
        LabClockFrame {
            vad: f32::NAN,
            ..row
        },
        LabClockFrame { score: 1.01, ..row },
    ] {
        assert!(std::panic::catch_unwind(|| verify(&[bad], &pcm, 9, start)).is_err());
    }
    assert!(std::panic::catch_unwind(|| verify(&[], &pcm, 9, start)).is_err());
    let second = LabClockFrame {
        sequence: 2,
        queued_at: Some(start + PERIOD * 2),
        observed_at: start + PERIOD * 2,
        ..row
    };
    let pair = [0.; 2 * FRAME_SAMPLES];
    verify(&[row, second], &pair, 9, start);
    let late = LabClockFrame {
        dispatch_at: Some(start + PERIOD * 3),
        ..row
    };
    assert!(std::panic::catch_unwind(|| verify(&[late, second], &pair, 9, start)).is_err());
}
