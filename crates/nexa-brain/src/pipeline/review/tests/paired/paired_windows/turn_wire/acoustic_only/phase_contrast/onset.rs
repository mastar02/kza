//! HF275. Negotiate the leading RMS ratio alone on synthetic archived clips.
use super::*;
use crate::pipeline::review::Speech;

fn onset_query(phase: &Value) -> Value {
    let mut q = phase.clone();
    assert_eq!(
        q.as_object_mut().unwrap().remove("phase_contrast"),
        Some(json!(true))
    );
    q["onset_contrast"] = json!(true);
    q
}

fn onset(r: &Review, phase: &Value) -> Value {
    let mut q = onset_query(phase);
    let mut result = page(r, &q);
    let raw = result.to_string();
    let labels = result["rows"][0]
        .as_object_mut()
        .unwrap()
        .remove("onset_contrast")
        .unwrap();
    q.as_object_mut().unwrap().remove("onset_contrast");
    assert_eq!(result, page(r, &q));
    for unwanted in [
        SPOKEN,
        REJECTED,
        "pcm_f32le",
        "rms_floor",
        "bounds",
        "trial_voice",
        "text",
    ] {
        assert!(!raw.contains(unwanted));
    }
    labels
}

fn activity(rep: &mut TranscribeResponse) -> &mut TrialVoice {
    rep.wake_replay
        .as_mut()
        .unwrap()
        .trial_voice
        .as_mut()
        .unwrap()
}

fn sustained(frames: u32, last: u32) -> TranscribeResponse {
    let mut rep = reply(4);
    let v = activity(&mut rep);
    v.frames = Some(frames);
    v.voiced = Some(last - 3);
    v.strong = v.voiced;
    v.longest = v.strong;
    let b = v.bounds.as_mut().unwrap();
    b.last = Some(last);
    b.last_strong = b.last;
    rep
}

async fn trailing(quiet: u32) {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    complete(&r, take(&r), &sustained(9, 9 - quiet));
    // The filters' own 4..6 would incorrectly restore eight_up when
    // the neutral interval includes the low suffix.
    for first in [1, 4, 4] {
        complete(&r, take(&r), &reply(first));
    }
    let old = read(&r, &q);
    let expected = if quiet == 3 {
        assert_eq!(old[0], json!(["eight_up", "under_four"]));
        "eight_up"
    } else {
        assert_eq!(old, json!(EMPTY));
        // RMS of 3 frames at 1024 plus 1 or 3 at 320, over 128.
        "under_eight"
    };
    let labels = onset(&r, &q);
    assert_eq!(labels, json!([expected, "below", expected, expected]));
    if quiet == 3 {
        for i in 0..4 {
            assert_eq!(labels[i], old[i][0]);
        }
    }
    assert!(
        r.schedule(NOW, "es", false, Instant::now() - IDLE)
            .1
            .is_none()
    );
    let mut other = q;
    other.as_object_mut().unwrap().remove("phase_contrast");
    other["read_coverage"] = json!(true);
    assert!(page(&r, &other)["rows"][0].get("onset_contrast").is_none());
}

#[tokio::test(start_paused = true)]
async fn hf275_no_tail_anchors_all_four_views() {
    trailing(0).await;
}

#[tokio::test(start_paused = true)]
async fn hf275_two_trailing_frames_still_cannot_supply_bilateral() {
    trailing(2).await;
}

#[tokio::test(start_paused = true)]
async fn hf275_three_trailing_frames_match_bilateral_for_every_view() {
    trailing(3).await;
}

#[tokio::test(start_paused = true)]
async fn hf275_three_before_and_three_during_suffice_even_for_a_short_turn() {
    trimmed(UtteranceKind::Command, 6).await;
}

#[tokio::test(start_paused = true)]
async fn hf275_ambient_ten_votes_without_trailing_audio_keep_the_leading_ratio() {
    trimmed(UtteranceKind::Ambient, 13).await;
}

async fn trimmed(kind: UtteranceKind, frames: u32) {
    let (_dir, r) = opened(true).await;
    let rev = r.status(AT).await.revision;
    let mut u = turn();
    u.kind = kind.into();
    // In the ambient case the ten votes end at the last retained sample.
    let samples = wave([128, 1024, 1024]);
    u.pcm_f32le = samples[..PART]
        .iter()
        .chain(samples[PART..].iter().cycle())
        .take(frames as usize * 1280)
        .flat_map(|&s| (f32::from(s) / 32768.).to_le_bytes())
        .collect();
    let channels = u.channels.as_mut().unwrap();
    let inside = u64::from(frames - 3) * 1280 * 1024 * 1024;
    channels.voice_frames = frames - 3;
    channels.background_frames = 3;
    channels.energy = vec![inside + power(128); 2];
    channels.voice_energy = vec![inside; 2];
    channels.background_energy = vec![power(128); 2];
    if kind == UtteranceKind::Ambient {
        u.speech_ratio = 10.0 / 18.0;
        let speech = Speech {
            text: SPOKEN,
            vector: &[],
            model: "",
            control: 0,
            interrupted: false,
            reliable: false,
        };
        assert!(r.speech(&u, NOW, &rev, speech, None));
    } else {
        r.attempt(&u, NOW);
        r.annotate(&u, SPOKEN, false, NOW);
    }
    let after = Instant::now() - IDLE;
    r.lock().last_live = after;
    for i in 0..2 {
        let (_, job) = r.schedule(NOW, "es", false, after).1.unwrap();
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        match (i, job.purpose) {
            (0, Purpose::Transcript) => a.finish(job.id, Err(archive::Failure::Operation)),
            (1, Purpose::Comparison) => {
                a.finish_comparison(job.id, Err(archive::Failure::Operation))
            }
            _ => panic!("unexpected scheduling"),
        }
    }
    complete(&r, take(&r), &sustained(frames, frames));
    let mut q = sample()["request"].take();
    q["revision"] = json!(rev);
    q["command_origin"] = json!(true);
    q["phase_contrast"] = json!(true);
    let card = page(&r, &q);
    let row = &card["rows"][0];
    assert_eq!(row["trial_coverage"][0]["trial_signal"], "sustained");
    assert_eq!(row["pair_available"], false);
    assert_eq!(read(&r, &q), json!(EMPTY));
    assert_eq!(
        row["kind"],
        if kind == UtteranceKind::Ambient {
            "conversation"
        } else {
            "command"
        }
    );
    assert_eq!(onset(&r, &q), json!(["eight_up", null, null, null]));
}

#[tokio::test(start_paused = true)]
async fn hf275_invalid_or_short_neutral_never_borrows_from_a_filter() {
    for case in 0..4 {
        let (_dir, r) = opened(true).await;
        let q = staged(&r).await;
        let mut rep = reply(4);
        let v = activity(&mut rep);
        match case {
            0 => {
                // Two leading frames. The weak vote at 3 still counts,
                // even though the strong run by itself would start at 4.
                v.voiced = Some(4);
                v.bounds.as_mut().unwrap().first = Some(3);
            }
            1 => v.bounds = None,
            2 => v.frames = Some(10),
            _ => {
                v.longest = Some(2);
                v.strong = Some(2);
                v.bounds.as_mut().unwrap().last_strong = Some(5);
            }
        }
        complete(&r, take(&r), &rep);
        for _ in 0..3 {
            complete(&r, take(&r), &reply(4));
        }
        assert_eq!(read(&r, &q), json!(EMPTY));
        assert_eq!(onset(&r, &q), json!(EMPTY));
    }
}

#[tokio::test(start_paused = true)]
async fn hf275_each_view_needs_matching_activity_but_no_separate_anchor() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    complete(&r, take(&r), &sustained(9, 9));
    for (frames, n) in [(8, 3), (9, 0), (9, 1)] {
        let mut rep = reply(4);
        let v = activity(&mut rep);
        v.frames = Some(frames);
        v.bounds = None;
        v.voiced = Some(n);
        v.strong = Some(n);
        v.longest = Some(n);
        complete(&r, take(&r), &rep);
    }
    let card = page(&r, &q);
    let trials = card["rows"][0]["trial_coverage"].as_array().unwrap();
    assert_eq!(
        trials
            .iter()
            .map(|t| t["trial_signal"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["sustained", "levels", "quiet", "brief"]
    );
    assert_eq!(read(&r, &q), json!(EMPTY));
    assert_eq!(
        onset(&r, &q),
        json!(["under_eight", null, "under_eight", "under_eight"])
    );
}

#[tokio::test(start_paused = true)]
async fn hf275_full_chain_only_no_conflicts_or_forced_flags() {
    let (_dir, r) = opened(true).await;
    let q = onset_query(&staged(&r).await);
    let deny = |s: String| {
        assert_eq!(
            r.transcript_page(&s, AT).unwrap_err().code(),
            tonic::Code::InvalidArgument
        )
    };
    for key in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "acoustic_only",
        "command_origin",
    ] {
        let mut bad = q.clone();
        bad.as_object_mut().unwrap().remove(key);
        deny(bad.to_string());
        for value in [json!(false), json!(1), json!("true"), Value::Null] {
            bad[key] = value;
            deny(bad.to_string());
        }
    }
    for key in [
        "phase_contrast",
        "read_coverage",
        "literal_probe",
        "cap_levels",
        "spanish_pair",
    ] {
        let mut bad = q.clone();
        for value in [json!(true), json!(false), Value::Null] {
            bad[key] = value;
            deny(bad.to_string());
        }
    }
    for value in [
        Value::Null,
        json!(false),
        json!(1),
        json!("true"),
        json!([]),
        json!({}),
    ] {
        let mut bad = q.clone();
        bad["onset_contrast"] = value;
        deny(bad.to_string());
    }
    deny(format!(
        r#"{{"onset_contrast":true,{}"#,
        &q.to_string()[1..]
    ));
    deny(format!(
        r#"{{"onset_contrast":false,{}"#,
        &q.to_string()[1..]
    ));
    deny(
        json!([
            "private_review",
            "living",
            q["revision"],
            0,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true
        ])
        .to_string(),
    );
}

#[tokio::test(start_paused = true)]
async fn hf275_inflight_and_stored_ratios_do_not_survive_pause() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    complete(&r, take(&r), &sustained(9, 9));
    assert_eq!(onset(&r, &q), json!(["under_eight", null, null, null]));
    let p = take(&r);
    let mut request = onset_query(&q);
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    let mut current = request.clone();
    current["revision"] = json!(paused.revision);
    assert_eq!(
        r.transcript_page(&current.to_string(), AT)
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
    assert_eq!(
        r.transcript_page(&request.to_string(), AT)
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    complete(&r, p, &reply(4));
    assert_eq!(
        r.transcript_page(&request.to_string(), AT)
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
    request["revision"] = json!(resumed.revision);
    assert_eq!(page(&r, &request), json!({"rows":[]}));
}
