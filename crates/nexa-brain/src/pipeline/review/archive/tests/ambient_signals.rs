//! Synthetic conversations only. A signal pass cannot grant authority,
//! displace a recording or alter any of the three independent readings.
#![allow(clippy::unwrap_used)]
use super::{signal_trials as trial, *};
use crate::pipeline::review::{ACTIVE_RPC, Purpose};

const NOW: u64 = 14_000;

fn segment(id: u64, frames: u32) -> AudioUtterance {
    let mut u = trial::paired(id, K::Ambient);
    u.pcm_f32le = 0.0625_f32.to_le_bytes().repeat(1280 * frames as usize);
    let pair = u.channels.as_mut().unwrap();
    pair.live_channel = Some(frames % 2);
    pair.voice_frames = frames;
    pair.background_frames = 0;
    pair.energy = vec![2048_u64.pow(2) * 1280 * u64::from(frames); 2];
    pair.voice_energy = pair.energy.clone();
    pair.background_energy = vec![0; 2];
    u
}

#[test]
fn only_whole_conversations_with_a_valid_pair_are_offered() {
    for n in [9, 10, 11, 87, 88] {
        let mut a = Archive::new().unwrap();
        let u = segment(1, n);
        assert!(a.insert(0, 1000, &u, NOW, Some(speech(&[]))));
        let row = &trial::page(&mut a)["rows"][0];
        assert!(row["channels"].is_object());
        assert_eq!(row["duration_ms"], n * 80);
        assert_eq!(row["signal_trials"].is_object(), (10..=87).contains(&n));
    }

    for condition in [
        "missing",
        "invalid",
        "partial",
        "cut",
        "orphan",
        "interrupted",
        "follow_up",
        "ambiguous",
        "uncontested",
    ] {
        let mut a = Archive::new().unwrap();
        let mut u = segment(1, 15);
        let mut s = speech(&[]);
        match condition {
            "missing" => u.channels = None,
            "invalid" => u.channels.as_mut().unwrap().voice_frames += 1,
            // One sample short still rounds to a multiple of 80 ms.
            "partial" => u.pcm_f32le.truncate(u.pcm_f32le.len() - 4),
            "cut" => u.leading_speech_cut = true,
            "orphan" => u.continues_segment = true,
            "interrupted" => s.interrupted = true,
            "follow_up" => u.follow_up_of = "synthetic".into(),
            "ambiguous" => u.ambiguous_source = true,
            "uncontested" => u.uncontested_wake = true,
            _ => unreachable!(),
        }
        assert!(a.insert(0, 1000, &u, NOW, Some(s)), "{condition}");
        let row = &trial::page(&mut a)["rows"][0];
        assert_eq!(row["kind"], "conversation");
        assert!(row.get("signal_trials").is_none(), "{condition}");
    }
}

#[test]
fn final_label_can_veto_an_otherwise_valid_signal() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert(0, 1000, &segment(1, 10), NOW, Some(speech(&[]))));
    let mut u = segment(2, 10);
    u.continues_segment = true;
    assert!(a.insert(0, 1000, &u, NOW, Some(speech(&[]))));
    assert!(a.rows[1].continuation && !a.rows[1].interrupted);
    assert!(a.rows[1].signals.is_none());

    // Broken label continuity is detected only after opening the
    // previous centers. Keep the independent ciphertext and text usable.
    a.talks.get_mut(&0).unwrap().centers = a.cipher.seal(1, 0, Part::Audio, b"synthetic").unwrap();
    assert!(a.insert(0, 1000, &segment(3, 10), NOW, Some(speech(&[]))));
    assert!(a.rows[2].interrupted && !a.rows[2].continuation);
    let page = trial::page(&mut a);
    assert_eq!(page["rows"][0]["text"], speech(&[]).text);
    assert!(page["rows"][0].get("signal_trials").is_none());
    assert!(page["rows"][2]["signal_trials"].is_object());
}

#[test]
fn the_first_sealed_text_and_all_trials_must_fit_the_original_reservation() {
    use super::super::signal_trials::RESERVATION;
    let limit = MAX_TEXT - RESERVATION - ring::aead::CHACHA20_POLY1305.tag_len();
    for n in [limit - 1, limit, limit + 1, MAX_TEXT] {
        let text = format!("{}{}", "á".repeat(n / 2), "x".repeat(n % 2));
        assert_eq!(text.len(), n);
        let mut a = Archive::new().unwrap();
        let u = segment(1, 10);
        let budget = u.pcm_f32le.len() + 3 * MAX_TEXT + 1024;
        a.max_bytes = 2 * budget;
        let s = Speech {
            text: &text,
            ..speech(&[])
        };
        assert!(a.insert(0, 1000, &u, NOW, Some(s)));
        assert_eq!(a.rows[0].signals.is_some(), n <= limit, "{n}");
        assert_eq!(a.used, budget);
        a.annotate(0, &u, "Nexa, apagá la luz", true);
        a.finish_evaluation(0, &u, Ok("Nexa, prendé la luz"));
        if n == limit {
            let full = "á".repeat(MAX_TEXT / 2);
            let (id, _) = a.next("es").unwrap();
            a.finish(id, Ok(&response(&full)));
            assert_eq!(a.comparison(NOW).unwrap().0, id);
            a.finish_comparison(
                id,
                Ok(&TranscribeResponse {
                    model_id: comparison::MODEL.into(),
                    ..response(&full)
                }),
            );
            let result = trial::result(&"á".repeat(256));
            for name in ["neutral", "peak", "hp100"] {
                let (id, token, _) = trial::take(&mut a);
                a.finish_signal(id, token, Ok(&result));
                assert_eq!(
                    trial::page(&mut a)["rows"][0]["signal_trials"][name]["text"],
                    result.text
                );
            }
            let row = &trial::page(&mut a)["rows"][0];
            assert_eq!(row["alternative"], full);
            assert_eq!(row["evaluation"]["text"], full);
        }
        let row = &trial::page(&mut a)["rows"][0];
        assert_eq!(row["text"], text);
        assert!(row["admitted"].is_null());
        assert!(row["evaluation"].get("primary_status").is_none());
        assert!(a.insert(0, 1000, &segment(2, 10), NOW, Some(speech(&[]))));
        assert_eq!((a.used, a.evicted.rows, a.rows.len()), (2 * budget, 0, 2));
    }
}

#[test]
fn only_the_active_crop_reaches_the_trials_and_the_results_stay_private() {
    let mut a = Archive::new().unwrap();
    let u = trial::paired(1, K::Ambient);
    trial::insert(&mut a, &u);
    let bytes = a.used;
    let ttl = (a.rows[0].until, a.rows[0].deadline);
    assert!(a.other_request(0, &u, NOW).is_none());
    assert!(
        a.other_request(0, &trial::paired(1, K::Command), NOW)
            .is_none()
    );
    assert!(!a.attach_other(0, 1, &2048_i16.to_le_bytes().repeat(32_000), NOW));
    let mut before = CommandReviewStatus::default();
    a.summarize(&mut before);
    assert_eq!((before.saved_segments, before.possible_wake_misses), (1, 0));
    let mut reference = trial::page(&mut a)["rows"][0].clone();
    reference.as_object_mut().unwrap().remove("signal_trials");
    // The page rounds remaining monotonic time down to whole seconds.
    reference.as_object_mut().unwrap().remove("expires_at");
    assert_eq!(reference["evaluation"]["origin"], "ambient");
    assert!(reference["admitted"].is_null());
    let response = TranscribeResponse {
        wake_replay: Some(nexa_proto::v1::WakeReplay {
            trial_voice: None,
            spanish_pair: None,
            literal_probe: None,
            rates: None,
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.3),
            probe_peak: Some(0.9),
            primary_frame: 24,
            probe_frame: 35,
        }),
        ..trial::result("Nexa, apagá la luz")
    };
    for (profile, name) in [
        (signal_dsp::Profile::Neutral, "neutral"),
        (signal_dsp::Profile::Peak, "peak"),
        (signal_dsp::Profile::Hp100, "hp100"),
    ] {
        let (id, mut token, mut input) = trial::take(&mut a);
        assert_eq!(input.pcm_f32le, u.pcm_f32le);
        assert!(token.prepare(&mut input));
        assert_eq!(input.mode(), SttMode::SignalTrial);
        assert_eq!(
            input.pcm_f32le,
            signal_dsp::render(&u.pcm_f32le, profile).unwrap()
        );
        a.finish_signal(id, token, Ok(&response));
        let mut row = trial::page(&mut a)["rows"][0].clone();
        let views = row
            .as_object_mut()
            .unwrap()
            .remove("signal_trials")
            .unwrap();
        assert_eq!(views.as_object().unwrap().len(), 3);
        assert!(views.get("other_neutral").is_none());
        assert_eq!(views[name]["levels"]["samples"], 32_000);
        assert_eq!(views[name]["text"], response.text);
        assert_eq!(views[name]["guess"]["intent"], "light_off");
        assert_eq!(views[name]["guess"]["target"], "living");
        assert_eq!((a.rows[0].until, a.rows[0].deadline), ttl);
        row.as_object_mut().unwrap().remove("expires_at");
        assert_eq!(row, reference);
        let mut after = CommandReviewStatus::default();
        a.summarize(&mut after);
        if profile == signal_dsp::Profile::Hp100 {
            rw25::expect_finished_trials(&mut before, true);
        }
        assert_eq!(after, before);
        assert_eq!(a.used, bytes);
    }
    assert!(a.next_work("es", NOW, a.rows[0].deadline).is_none());
}

#[test]
fn fresh_request_gets_its_two_reads_and_neutral_before_an_older_conversation() {
    let mut a = Archive::new().unwrap();
    trial::insert(&mut a, &segment(1, 10));
    trial::insert(&mut a, &trial::paired(2, K::Command));
    assert_eq!(trial::take(&mut a).0, 2);
}

// Fill just the signal queue. Keep one new, fully eligible original of
// each class arriving in every slot, irrespective of earlier failures.
fn enqueue(a: &mut Archive, u: &AudioUtterance) {
    let s = (u.kind() == K::Ambient).then_some(speech(&[]));
    assert!(a.insert(0, 1000, u, NOW, s));
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Err(Failure::Operation));
    assert_eq!(a.comparison(NOW).unwrap().0, id);
    a.finish_comparison(id, Err(Failure::Operation));
}

#[test]
fn sustained_contention_gives_both_classes_neutrals_and_variants() {
    let mut a = Archive::new().unwrap();
    let mut foreground = Vec::new();
    let mut ambient = Vec::new();
    for n in 1..=32 {
        enqueue(&mut a, &segment(2 * n - 1, 10));
        enqueue(&mut a, &trial::paired(2 * n, K::Command));
        let job = a.next_signal(NOW, a.rows[0].deadline).unwrap();
        let Purpose::Signal(ticket) = job.purpose else {
            panic!("expected signal");
        };
        if n.is_multiple_of(4) {
            ambient.push(job.id);
        } else {
            foreground.push(job.id);
        }
        a.finish_signal(job.id, ticket, Err(Failure::Operation));
    }
    assert_eq!(ambient, [1, 3, 5, 1, 7, 9, 11, 1]);
    assert_eq!(foreground.len(), 24);
    assert!(foreground.iter().all(|id| id.is_multiple_of(2)));
    assert_eq!(&foreground[..8], &[2, 4, 6, 2, 8, 10, 12, 2]);
}

#[test]
fn a_failed_open_consumes_only_one_ambient_slot() {
    let mut a = Archive::new().unwrap();
    enqueue(&mut a, &segment(1, 10));
    a.rows[0].audio = a
        .cipher
        .seal(1, 0, Part::Alternative, b"bad domain")
        .unwrap();
    for n in 2..=6 {
        enqueue(&mut a, &trial::paired(n, K::Command));
    }
    for expected in [Some(2), Some(3), Some(4), None, Some(2)] {
        let job = a.next_signal(NOW, a.rows[0].deadline);
        assert_eq!(job.as_ref().map(|job| job.id), expected);
        if let Some(job) = job {
            let Purpose::Signal(ticket) = job.purpose else {
                panic!("expected signal");
            };
            a.finish_signal(job.id, ticket, Err(Failure::Operation));
        }
    }
}

#[test]
fn unreadable_neutrals_cannot_exclude_a_valid_ambient_variant() {
    let mut a = Archive::new().unwrap();
    trial::insert(&mut a, &segment(1, 10));
    let (id, ticket, _) = trial::take(&mut a);
    a.finish_signal(id, ticket, Err(Failure::Operation));
    for n in 2..=5 {
        enqueue(&mut a, &segment(n, 10));
        a.rows.back_mut().unwrap().audio = a
            .cipher
            .seal(n, 0, Part::Alternative, b"bad domain")
            .unwrap();
    }
    let expiry = a.rows[0].deadline;
    assert!(a.next_signal(NOW, expiry).is_none());
    assert!(a.next_signal(NOW, expiry).is_none());
    assert_eq!(a.next_signal(NOW, expiry).unwrap().id, id);
}

#[test]
fn retry_is_bounded_and_both_deadlines_apply() {
    let mut a = Archive::new().unwrap();
    trial::insert(&mut a, &segment(1, 10));
    let expires = a.rows[0].until;
    let last = expires - ACTIVE_RPC.as_millis() as u64;
    assert!(a.next_signal(last, a.rows[0].deadline).is_none());
    assert!(a.next_signal(NOW, Instant::now() + ACTIVE_RPC).is_none());
    for error in [Failure::Busy, Failure::Interrupted, Failure::Busy] {
        let (id, ticket, _) = trial::take(&mut a);
        assert!(!a.signal_current(id, ticket, last));
        a.finish_signal(id, ticket, Err(error));
        a.finish_signal(id, ticket, Ok(&trial::result("stale")));
    }
    let page = trial::page(&mut a);
    let view = &page["rows"][0]["signal_trials"]["neutral"];
    assert_eq!(view["failure"], "busy");
    assert!(view["text"].is_null());
    let (id, ticket, _) = trial::take(&mut a);
    a.rows[0].deadline = Instant::now();
    assert!(!a.signal_current(id, ticket, NOW));
    assert!(a.purge(NOW));
    a.finish_signal(id, ticket, Ok(&trial::result("late")));
    assert!(!a.visible(&page) && a.used == 0 && a.rows.is_empty());
}
