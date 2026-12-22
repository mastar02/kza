//! AC181. Only synthetic square waves, encrypted and scheduled as a live pair.
//! No microphone, ML service or HA adapter.
use super::*;
use nexa_proto::v1::TrialVoiceBounds;

const PART: usize = 3 * 1280;
const EMPTY: [Option<[&str; 2]>; 4] = [None; 4];

fn wave(levels: [i16; 3]) -> Vec<i16> {
    levels
        .into_iter()
        .flat_map(|level| (0..PART).map(move |i| if i % 32 < 16 { level } else { -level }))
        .collect()
}

fn power(level: i16) -> u64 {
    u64::from(level.unsigned_abs()).pow(2) * PART as u64
}

async fn staged(r: &Arc<Review>) -> Value {
    let (a, b) = ([128, 1024, 320], [1024, 256, 64]);
    let clear = AmbientControlStatus::default();
    let mut session = r.pair_session(0, 10_001, clear).unwrap();
    let mut u = turn();
    u.pcm_f32le = wave(a)
        .into_iter()
        .flat_map(|s| (f32::from(s) / 32768.).to_le_bytes())
        .collect();
    let m = u.channels.as_mut().unwrap();
    m.voice_frames = 3;
    m.background_frames = 6;
    for (i, [x, y, z]) in [a, b].into_iter().enumerate() {
        m.energy[i] = power(x) + power(y) + power(z);
        m.voice_energy[i] = power(y);
        m.background_energy[i] = power(x) + power(z);
    }
    r.attempt(&u, 12_100);
    let fetch = tokio::time::timeout(Duration::from_millis(100), session.next())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(fetch.samples as usize, 9 * 1280);
    let other = Zeroizing::new(wave(b).into_iter().flat_map(i16::to_le_bytes).collect());
    assert!(session.accept(pair::seal(&fetch, other).unwrap(), &clear, NOW));
    r.annotate(&u, SPOKEN, false, NOW);

    let after = Instant::now() - IDLE;
    r.lock().last_live = after;
    for pass in 0..2 {
        let (_, job) = r.schedule(NOW, "es", false, after).1.unwrap();
        let mut state = r.lock();
        let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        match (pass, job.purpose) {
            (0, Purpose::Transcript) => a.finish(job.id, Err(archive::Failure::Operation)),
            (1, Purpose::Comparison) => {
                a.finish_comparison(job.id, Err(archive::Failure::Operation))
            }
            _ => panic!("unexpected scheduling"),
        }
    }
    let mut q = sample()["request"].take();
    q["revision"] = json!(r.status(AT).await.revision);
    q["command_origin"] = json!(true);
    q["phase_contrast"] = json!(true);
    q
}

struct Pass {
    rev: String,
    id: u64,
    ticket: archive::SignalTicket,
    power: Option<archive::TrialPower>,
}

fn take(r: &Review) -> Pass {
    let (rev, mut job) = r
        .schedule(NOW, "es", false, Instant::now() - IDLE)
        .1
        .unwrap();
    let Purpose::Signal(mut ticket) = job.purpose else {
        panic!("expected private trial")
    };
    let mut power = None;
    assert!(ticket.prepare_measured(&mut job.input, &mut power) && power.is_some());
    assert!(r.signal_current(&rev, job.id, ticket, NOW));
    Pass {
        rev,
        id: job.id,
        ticket,
        power,
    }
}

fn reply(first: u32) -> TranscribeResponse {
    let mut rep = replay();
    let last = first + 2;
    rep.text = REJECTED.into();
    rep.no_speech_prob = 1.0;
    rep.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
        recipe: "silero80-v1".into(),
        frames: Some(9),
        voiced: Some(3),
        strong: Some(3),
        longest: Some(3),
        bounds: Some(TrialVoiceBounds {
            first: Some(first),
            last: Some(last),
            first_strong: Some(first),
            last_strong: Some(last),
        }),
    });
    rep
}

fn complete(r: &Review, p: Pass, rep: &TranscribeResponse) {
    let t = r
        .measure_signal_pair(
            &p.rev,
            p.id,
            p.ticket,
            rep,
            || NOW,
            &CancellationToken::new(),
        )
        .unwrap_or(p.ticket);
    r.finish_measured_signal(&p.rev, p.id, t, Ok(rep), p.power, NOW);
}

fn read(r: &Review, q: &Value) -> Value {
    let mut p = page(r, q);
    let raw = p.to_string();
    let mut old = q.clone();
    old.as_object_mut().unwrap().remove("phase_contrast");
    let contrast = p["rows"][0]
        .as_object_mut()
        .unwrap()
        .remove("phase_contrast")
        .unwrap();
    assert_eq!(p, page(r, &old));
    for unwanted in [
        SPOKEN,
        REJECTED,
        "rms_floor",
        "bounds",
        "guess",
        "trial_voice",
        "text",
    ] {
        assert!(!raw.contains(unwanted));
    }
    contrast
}

#[tokio::test(start_paused = true)]
async fn ac181_all_four_views_use_the_same_interval_even_with_rejected_text() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    let mut expected = EMPTY;
    assert_eq!(read(&r, &q), json!(expected));
    for (i, pair) in [
        ["eight_up", "under_four"],
        ["below", "under_eight"],
        ["eight_up", "under_four"],
        ["eight_up", "under_four"],
    ]
    .into_iter()
    .enumerate()
    {
        let p = take(&r);
        assert_eq!(p.ticket.pair_candidate(), i == 1);
        assert_eq!(read(&r, &q), json!(expected));
        // Only the original VAD has enough leading and trailing context.
        complete(&r, p, &reply(if i == 0 { 4 } else { 1 }));
        expected[i] = Some(pair);
        assert_eq!(read(&r, &q), json!(expected), "view {i}");
    }
    assert!(
        r.schedule(NOW, "es", false, Instant::now() - IDLE)
            .1
            .is_none()
    );
    let card = page(&r, &q);
    assert_eq!(card["rows"][0]["pair_available"], true);
    let trials = card["rows"][0]["trial_coverage"].as_array().unwrap();
    assert!(trials.iter().all(|t| t["trial_state"] == "unavailable"));
    r.forget(&turn().utterance_id);
    assert_eq!(page(&r, &q), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn ac181_unavailable_reference_cannot_be_replaced_by_a_later_pass() {
    for which in 0..6 {
        let (_dir, r) = opened(true).await;
        let q = staged(&r).await;
        let mut rep = reply(4);
        let v = rep
            .wake_replay
            .as_mut()
            .unwrap()
            .trial_voice
            .as_mut()
            .unwrap();
        match which {
            0 => rep = reply(3),
            1 => rep = reply(5),
            2 => v.bounds = None,
            3 => v.frames = Some(10),
            4 => v.bounds.as_mut().unwrap().first = Some(0),
            _ => rep.model_id = "unsupported".into(),
        }
        complete(&r, take(&r), &rep);
        for _ in 0..3 {
            complete(&r, take(&r), &reply(4));
        }
        assert_eq!(read(&r, &q), json!(EMPTY));
    }
}

#[tokio::test(start_paused = true)]
async fn ac181_late_power_cannot_be_reused_across_retries() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    let mut a = take(&r);
    r.finish_signal(&a.rev, a.id, a.ticket, Err(archive::Failure::Busy), NOW);
    let mut b = take(&r);
    let expiring = a.power.take();
    complete(&r, a, &reply(4));
    assert_eq!(read(&r, &q), json!(EMPTY));
    b.power = expiring;
    complete(&r, b, &reply(4));
    assert_eq!(read(&r, &q), json!(EMPTY));
}

#[tokio::test(start_paused = true)]
async fn ac184_cannot_bind_a_siblings_power_to_a_valid_peak_reply() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    complete(&r, take(&r), &reply(4));
    let mut other = take(&r);
    assert!(other.ticket.pair_candidate());
    let wrong = other.power.take().unwrap();
    complete(&r, other, &reply(4));
    let mut peak = take(&r);
    assert!(!peak.ticket.pair_candidate());
    wrong.assert_sibling(peak.power.as_ref().unwrap());
    // Same recording, sample count and attempt number. Only the slot
    // differs. The valid neutral anchor must survive this mix-up.
    peak.power = Some(wrong);
    complete(&r, peak, &reply(4));
    let phases = read(&r, &q);
    assert_eq!(
        phases,
        json!([["eight_up", "under_four"], null, null, null])
    );
    assert_eq!(
        page(&r, &q)["rows"][0]["trial_coverage"][2]["trial_signal"],
        "sustained"
    );
    complete(&r, take(&r), &reply(4));
    assert_eq!(read(&r, &q)[3], json!(["eight_up", "under_four"]));
}

#[tokio::test(start_paused = true)]
async fn ac182_absent_neutral_reply_precludes_even_a_valid_secondary() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    let p = take(&r);
    r.finish_measured_signal(
        &p.rev,
        p.id,
        p.ticket,
        Err(archive::Failure::Operation),
        p.power,
        NOW,
    );
    for _ in 0..3 {
        complete(&r, take(&r), &reply(4));
    }
    assert_eq!(read(&r, &q), json!(EMPTY));
    let card = page(&r, &q);
    let trials = card["rows"][0]["trial_coverage"].as_array().unwrap();
    assert_eq!(trials[0]["trial_signal"], "none");
    assert!(trials[1..].iter().all(|v| v["trial_signal"] == "sustained"));
}

#[tokio::test(start_paused = true)]
async fn ac182_each_view_needs_its_own_voice_but_not_its_own_sustained_interval() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    complete(&r, take(&r), &reply(4));
    let mut absent = reply(4);
    absent.wake_replay.as_mut().unwrap().trial_voice = None;
    complete(&r, take(&r), &absent);
    let mut quiet = reply(4);
    let voice = quiet
        .wake_replay
        .as_mut()
        .unwrap()
        .trial_voice
        .as_mut()
        .unwrap();
    voice.voiced = Some(0);
    voice.strong = Some(0);
    voice.longest = Some(0);
    voice.bounds = None;
    complete(&r, take(&r), &quiet);
    let mut brief = reply(4);
    let voice = brief
        .wake_replay
        .as_mut()
        .unwrap()
        .trial_voice
        .as_mut()
        .unwrap();
    voice.voiced = Some(1);
    voice.strong = Some(1);
    voice.longest = Some(1);
    voice.bounds = None;
    complete(&r, take(&r), &brief);
    let phases = read(&r, &q);
    assert_eq!(phases[0], json!(["eight_up", "under_four"]));
    assert_eq!(phases[1], Value::Null);
    assert_eq!(phases[2], phases[0]);
    assert_eq!(phases[3], json!(["eight_up", "under_four"]));
    let card = page(&r, &q);
    let trials = card["rows"][0]["trial_coverage"].as_array().unwrap();
    assert_eq!(
        trials
            .iter()
            .map(|v| v["trial_signal"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["sustained", "levels", "quiet", "brief"]
    );
}

#[tokio::test(start_paused = true)]
async fn ac181_requires_chain_excludes_other_panels_and_honors_pause() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    let deny = |bad: Value| {
        assert_eq!(
            r.transcript_page(&bad.to_string(), AT).unwrap_err().code(),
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
        deny(bad);
    }
    for key in [
        "read_coverage",
        "literal_probe",
        "cap_levels",
        "spanish_pair",
    ] {
        let mut bad = q.clone();
        bad[key] = json!(true);
        deny(bad);
    }
    for value in [
        Value::Null,
        json!(false),
        json!(0),
        json!("true"),
        json!({}),
        json!([]),
    ] {
        let mut bad = q.clone();
        bad["phase_contrast"] = value;
        deny(bad);
    }
    let p = take(&r);
    let paused = r
        .configure(request_state(false, ""), Arc::new(TestClock))
        .await
        .unwrap();
    let resumed = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    complete(&r, p, &reply(4));
    assert_eq!(
        r.transcript_page(&q.to_string(), AT).unwrap_err().code(),
        tonic::Code::FailedPrecondition
    );
    let mut latest = q;
    latest["revision"] = json!(resumed.revision);
    assert_eq!(page(&r, &latest), json!({"rows":[]}));
}

#[tokio::test(start_paused = true)]
async fn ac181_no_completion_after_monotonic_purge() {
    let (_dir, r) = opened(true).await;
    let q = staged(&r).await;
    let p = take(&r);
    tokio::time::advance(Duration::from_secs(86_400)).await;
    complete(&r, p, &reply(4));
    assert_eq!(page(&r, &q), json!({"rows":[]}));
}

mod onset;
