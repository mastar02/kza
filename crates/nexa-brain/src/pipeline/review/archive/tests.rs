mod ambient_signals;
mod channel_cards;
mod compact_audio;
mod fairness;
mod incomplete;
mod other_channel;
mod rw10;
mod rw12;
mod rw20;
mod rw25;
mod rw9;
mod signal_trials;
mod wake_misses;
mod wake_rates;

use super::*;
use nexa_proto::v1::UtteranceKind as K;

fn clip(id: u64, at: u64, kind: K) -> AudioUtterance {
    AudioUtterance {
        utterance_id: format!("clip-{id}"),
        room_id: "fixture".into(),
        kind: kind.into(),
        captured_at_unix_ms: at,
        sample_rate: 16_000,
        audio_start_bound_unix_ms: at - 1000,
        pcm_f32le: 0.01_f32.to_le_bytes().repeat(32_000),
        speech_ratio: 0.85,
        capture_epoch: 1,
        ..Default::default()
    }
}

fn speech(vector: &[f32]) -> Speech<'_> {
    Speech {
        text: "frase de prueba",
        model: "fixture",
        vector,
        reliable: true,
        interrupted: false,
        control: 3,
    }
}

#[test]
fn rw14_civil_clock_is_bounded_without_changing_the_age_limit() {
    for last in [0, 1, 65_000, u64::MAX - 59_999, u64::MAX] {
        for now in [
            0,
            last.saturating_sub(1),
            last,
            last.saturating_add(59_999),
            last.saturating_add(60_000),
            u64::MAX,
        ] {
            let left = label_remaining(now, last);
            assert!(left <= MINUTE);
            assert_eq!(!left.is_zero(), now.saturating_sub(last) < 60_000);
            if now < last {
                assert_eq!(left, MINUTE);
            }
        }
    }
}

#[tokio::test(start_paused = true)]
async fn rw14_earliest_civil_label_wakes_a_parked_queue_without_shortening_an_rpc() {
    let Some(mut archive) = Archive::new() else {
        panic!("archive")
    };
    let mut vector = [0.; 192];
    vector[2] = 1.;
    let bound = Duration::from_secs(15);
    let first = Instant::now();
    assert_eq!(archive.idle_wait(66_000, bound), bound);
    for (i, at) in [(0, 16_000), (1, 10_000)] {
        let u = clip(i, at, K::Ambient);
        assert!(archive.insert(i as usize, 1000, &u, at + 1_500, Some(speech(&vector))));
    }
    assert_eq!(archive.talks.len(), 2);
    assert_eq!(
        archive.idle_wait(66_000, bound),
        Duration::from_millis(4_000)
    );
    assert_eq!(archive.idle_wait(69_999, bound), Duration::from_millis(1));
    assert_eq!(
        archive.idle_wait(69_998, Duration::from_millis(1)),
        Duration::from_millis(1)
    );
    assert_eq!(archive.idle_wait(70_000, bound), Duration::ZERO);
    assert_eq!(
        archive.next_label(69_999, first),
        Some(first + Duration::from_millis(1))
    );
    assert_eq!(archive.next_label(1, first), Some(first + MINUTE));
    assert!(archive.next_deadline(69_999, first).unwrap() > first + MINUTE);
    assert!(!archive.purge(70_000));
    assert_eq!(archive.talks.len(), 1);
    assert_eq!(
        archive.idle_wait(70_000, bound),
        Duration::from_millis(6_000)
    );
    assert_eq!(archive.idle_wait(1, bound), bound);
    tokio::time::advance(MINUTE).await;
    assert!(!archive.purge(1));
    assert!(archive.talks.is_empty());
    assert_eq!(archive.retained_rows(), 2);
}

fn response(text: &str) -> TranscribeResponse {
    TranscribeResponse {
        text: text.to_owned(),
        avg_logprob: -0.3,
        compression_ratio: 0.8,
        no_speech_prob: 0.01,
        ..Default::default()
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn grouping_is_per_room_epoch_model_control_and_conversation() {
    let mut a = Archive::new().unwrap();
    let mut first = [0.; 192];
    first[0] = 1.;
    let mut second = [0.; 192];
    second[1] = 1.;
    for (i, (room, at, person, epoch, revision, interrupted, model, voice, session)) in [
        (0, 10_000, &first, 1, 3, false, "a", 1, 1),
        (0, 12_000, &second, 1, 3, false, "a", 2, 1),
        (1, 13_000, &second, 1, 3, false, "a", 1, 3),
        (0, 15_000, &first, 1, 3, false, "a", 1, 1),
        (0, 15_500, &second, 1, 3, true, "a", 1, 5),
        (0, 18_000, &first, 2, 3, false, "a", 1, 6),
        (0, 20_000, &second, 2, 5, false, "a", 1, 7),
        (0, 21_000, &first, 2, 5, false, "b", 1, 8),
        (0, 66_001, &second, 2, 5, false, "b", 1, 9),
    ]
    .into_iter()
    .enumerate()
    {
        let mut u = clip(i as u64, at, K::Ambient);
        u.capture_epoch = epoch;
        u.continues_segment = i == 3 || i == 4;
        assert!(a.insert(
            room,
            1000,
            &u,
            at + 1500,
            Some(Speech {
                control: revision,
                interrupted,
                model,
                ..speech(person)
            })
        ));
        let row = a.rows.back().unwrap();
        assert_eq!(
            (row.voice, row.session),
            (Some(voice), Some(session)),
            "{i}"
        );
        assert_eq!(row.continuation, i == 3);
        assert_eq!(row.interrupted, i == 4);
    }
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    assert_eq!(
        (
            status.saved_segments,
            status.archive_sessions,
            status.voice_uncertain
        ),
        (9, 7, 0)
    );
    let page = a.page(1, "fixture", 0, 66_500).unwrap();
    assert_eq!(page["rows"].as_array().unwrap().len(), 1);
    assert_eq!(page["rows"][0]["index"], 3);
    assert_eq!(page["rows"][0]["text"], "frase de prueba");
    for secret in [
        "embedding",
        "vector",
        "pcm",
        "fingerprint",
        "profile",
        "clip-",
        "centers",
        "audio",
    ] {
        assert!(!page.to_string().contains(secret), "{secret}");
    }
    assert!(!a.purge(127_000));
    assert!(a.talks.is_empty());
    assert_eq!(a.rows.len(), 9);
}

#[test]
#[allow(clippy::unwrap_used)]
fn first_sample_and_both_deadlines_bound_every_kind_even_with_a_clock_rewind() {
    for k in [
        K::Command,
        K::RecoveredCommand,
        K::MultiRateWake,
        K::FollowUp,
        K::Ambient,
    ] {
        let mut a = Archive::new().unwrap();
        let mut u = clip(1, 50_000, k);
        let speech_if_ambient = || (k == K::Ambient).then(|| speech(&[0.1; 192]));
        for stamp in [0, 39_999, 40_000, 50_001] {
            u.audio_start_bound_unix_ms = stamp;
            assert!(!a.insert(0, 40_000, &u, 51_000, speech_if_ambient()));
        }
        u.audio_start_bound_unix_ms = 40_001;
        assert!(!a.insert(0, 40_000, &u, 49_000, speech_if_ambient()));
        assert!(!a.insert(0, 40_000, &u, 85_001, speech_if_ambient()));
        assert!(a.insert(0, 40_000, &u, 51_000, speech_if_ambient()));
        assert_eq!((a.skipped, a.unverified, a.boundary), (6, 3, 2));
        let end = 40_001 + LIFETIME.as_millis() as u64;
        assert!(a.rows[0].until < 40_001 + 86_400_000);
        assert!(!a.purge(end - 1));
        assert!(
            a.page(0, "fixture", 0, end - 1).unwrap()["rows"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert_eq!(a.rows.len(), 1);
        assert!(a.purge(end));
        assert!(a.rows.is_empty() && a.talks.is_empty());
        assert_eq!(a.used, 0);
        assert!(a.insert(0, 40_000, &u, 51_000, speech_if_ambient()));
        a.rows[0].deadline = Instant::now();
        assert!(a.purge(49_000));
        assert!(a.rows.is_empty());
        assert_eq!(a.used, 0);
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn local_rechecks_have_no_authority_and_never_lose_the_first_rendering() {
    let mut a = Archive::new().unwrap();
    let ambient = clip(1, 10_000, K::Ambient);
    assert!(a.insert(0, 2_000, &ambient, 12_000, Some(speech(&[0.1; 192]))));
    let u = clip(2, 14_000, K::FollowUp);
    assert!(a.insert(0, 2_000, &u, 15_000, None));
    assert!(!a.insert(1, 2_000, &u, 15_000, None));
    a.annotate(1, &u, "otra sala", true);
    a.annotate(0, &u, "primera lectura", false);
    a.annotate(0, &u, "reemplazo indebido", true);
    let (id, req) = a.next("es").unwrap();
    assert_eq!(id, 2);
    assert_eq!(req.mode(), SttMode::Ambient);
    assert!(!req.hotwords.is_empty());
    assert_eq!(
        &req.pcm_f32le[16000..req.pcm_f32le.len() - 16000],
        u.pcm_f32le.as_slice()
    );
    a.interrupted(id);
    let (again, _) = a.next("es").unwrap();
    assert_eq!(id, again);
    a.finish(id, Ok(&response("segunda lectura")));
    let page = a.page(0, "fixture", 0, 15_001).unwrap();
    let row = &page["rows"][0];
    assert_eq!(row["admitted"], false);
    assert_eq!(row["text"], "primera lectura");
    assert_eq!(row["alternative"], "segunda lectura");
    assert_eq!(row["changed"], true);
    let (ambient_id, req) = a.next("es").unwrap();
    assert!(req.hotwords.is_empty() && req.initial_prompt.is_empty());
    assert_eq!(req.mode(), SttMode::Ambient);
    a.finish(
        ambient_id,
        Ok(&TranscribeResponse {
            no_speech_prob: f32::NAN,
            ..response("texto incierto")
        }),
    );
    let page = a.page(0, "fixture", 2, 15_001).unwrap();
    assert_eq!(page["rows"][0]["check"], "unavailable");
    assert_eq!(page["rows"][0]["evaluation"]["second_failure"], "quality");
    assert!(!page.to_string().contains("texto incierto"));
    a.forget(&u.utterance_id);
    assert!(!a.insert(0, 2000, &u, 15_100, None));
    assert_eq!(a.rows.len(), 1);
    assert!(a.next("es").is_none());
    a.forget(&ambient.utterance_id);
    assert!(a.rows.is_empty() && a.talks.is_empty());
}

#[test]
#[allow(clippy::unwrap_used)]
fn only_a_bounded_page_and_an_encrypted_sliding_window_are_available() {
    let mut a = Archive::new().unwrap();
    for i in 1..=30 {
        let u = clip(i, 10_000 + i, K::Command);
        assert!(a.insert(0, 2_000, &u, 12_000, None));
    }
    let page = a.page(0, "fixture", 0, 13_000).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 24);
    assert_eq!(rows[23]["index"], 7);
    assert_eq!(rows[23]["older"], true);
    let page = a.page(0, "fixture", 7, 13_000).unwrap();
    assert_eq!(page["rows"].as_array().unwrap().len(), 6);
    assert_eq!(page["rows"][5]["index"], 1);
    assert_eq!(page["rows"][5]["older"], false);
    a.max_bytes = a.rows[0].bytes * 2;
    let u = clip(31, 20_000, K::Command);
    assert!(a.insert(0, 2_000, &u, 22_000, None));
    assert_eq!((a.rows.len(), a.evicted.rows), (2, 29));
    assert_eq!(a.used, a.max_bytes);
    let (id, _) = a.next("es").unwrap();
    a.interrupted(id);
    let (again, _) = a.next("es").unwrap();
    assert_ne!(id, again);
    a.finish(again, Ok(&response("otra frase")));
    assert_eq!(a.next("es").unwrap().0, id);
    a.interrupted(id);
    assert_eq!(a.next("es").unwrap().0, id);
    a.finish(id, Ok(&response("listo")));
    assert!(a.next("es").is_none());
}

#[test]
#[allow(clippy::unwrap_used)]
fn late_first_pass_is_compared_and_a_bad_tag_only_retires_its_own_row() {
    let mut a = Archive::new().unwrap();
    for n in 1..=3 {
        let u = clip(n, 10_000 + n * 1000, K::Command);
        assert!(a.insert(0, 2_000, &u, 15_000, None));
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Ok(&response("segunda")));
        a.annotate(0, &u, "primera", false);
    }
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    assert_eq!(status.recheck_changed, 3);
    a.rows[1].heard = a.rows[1].alternative.take();
    let used = a.used;
    let page = a.page(0, "fixture", 0, 15_000).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        (rows[0]["index"].as_u64(), rows[1]["index"].as_u64()),
        (Some(3), Some(1))
    );
    assert!(a.used < used);
    assert_eq!((a.unreadable, a.rows.len()), (1, 2));
    assert_eq!((a.evicted.rows, a.expired.rows), (0, 0));
}

#[test]
#[allow(clippy::unwrap_used)]
fn damaged_centers_preserve_the_new_segment_without_attribution() {
    for wrong_part in [false, true] {
        let mut a = Archive::new().unwrap();
        let person = [0.1; 192];
        let first = clip(1, 10_000, K::Ambient);
        assert!(a.insert(0, 2_000, &first, 12_000, Some(speech(&person))));
        let part = if wrong_part {
            Part::Audio
        } else {
            Part::Centers
        };
        let bad = a.cipher.seal(1, 0, part, b"invalid").unwrap();
        a.talks.get_mut(&0).unwrap().centers = bad;
        let second = clip(2, 13_000, K::Ambient);
        assert!(a.insert(0, 2_000, &second, 14_000, Some(speech(&person))));
        let page = a.page(0, "fixture", 0, 14_000).unwrap();
        assert_eq!(page["rows"][0]["text"], "frase de prueba");
        assert_ne!(page["rows"][0]["session"], page["rows"][1]["session"]);
        assert!(page["rows"][0]["voice"].is_null());
        assert_eq!(page["rows"][0]["interrupted"], true);
        assert_eq!((a.rows.len(), a.unreadable, a.skipped), (2, 1, 0));
        assert!(a.talks.is_empty());
        let row = &a.rows[1];
        assert_eq!(
            a.cipher
                .open(row.index, 0, Part::Audio, &row.audio)
                .unwrap()
                .as_slice(),
            second.pcm_f32le
        );
    }
}

#[test]
fn blank_or_unrenderable_output_is_never_a_completed_review() {
    for invalid in ["", " \n\t", "\u{feff}\u{feff} ", "\u{2009}\u{feff}"] {
        assert!(!readable(invalid));
    }
    assert!(readable("\u{feff}palabra"));
    assert!(!readable(&"á".repeat(MAX_TEXT)));
}

#[test]
#[allow(clippy::unwrap_used)]
fn a_bad_request_cannot_consume_an_entire_idle_interval() {
    let mut a = Archive::new().unwrap();
    let request = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &request, 14_000, None));
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Err(Failure::Operation));
    for n in 2..=9 {
        let u = clip(n, 13_000, K::Ambient);
        assert!(a.insert(0, 1_000, &u, 14_000, Some(speech(&[]))));
    }
    // Replace the request's encrypted audio with an unrelated, valid blob.
    // Opening it for this row must fail and release the same scheduling slot.
    a.rows[0].audio = a.rows[1].heard.take().unwrap();
    let expiry = a.rows[0].deadline;
    let next = a.next_work("es", 14_000, expiry).unwrap();
    assert_eq!(next.input.mode(), SttMode::Ambient);
    assert_ne!(next.id, id);
    assert!(next.input.hotwords.is_empty());
    assert!(a.rows[0].comparison.check == Check::Failed(Failure::Storage));
}

#[test]
#[allow(clippy::unwrap_used)]
fn private_decoder_requires_both_budgets_and_retires_repeated_interruptions() {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &u, 14_000, None));
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Err(Failure::Operation));
    let until = a.rows[0].until;
    let clock = Instant::now();
    assert_eq!(
        a.next_deadline(until - 2_000, clock),
        Some(clock + Duration::from_secs(2))
    );
    assert!(a.comparison(until).is_none());
    let deadline = a.rows[0].deadline;
    a.rows[0].deadline = clock + super::super::COMPARISON_RPC;
    assert!(a.comparison(20_000).is_none());
    a.rows[0].deadline = deadline;
    for _ in 0..4 {
        assert_eq!(a.comparison(20_000).unwrap().0, id);
        a.defer_comparison(id, false);
    }
    assert!(a.comparison(20_000).is_none());
    let doc = a.page(0, "living", 0, 15_000).unwrap();
    assert_eq!(doc["rows"][0]["evaluation"]["third_failure"], "interrupted");
}

#[test]
#[allow(clippy::unwrap_used)]
fn same_clip_wake_diagnostics_are_bounded_and_never_confer_intent_or_admission() {
    use nexa_proto::v1::WakeReplay;
    let pair = WakeReplay {
        trial_voice: None,
        spanish_pair: None,
        literal_probe: None,
        rates: None,
        recipe: "oww-p12-v1".into(),
        primary_peak: Some(0.125),
        probe_peak: Some(1.0),
        primary_frame: 1,
        probe_frame: 35,
    };
    for (valid, replay) in [
        (true, pair.clone()),
        (
            false,
            WakeReplay {
                recipe: "unexpected".into(),
                ..pair.clone()
            },
        ),
        (
            false,
            WakeReplay {
                primary_peak: Some(f32::NAN),
                ..pair.clone()
            },
        ),
        (
            false,
            WakeReplay {
                probe_peak: None,
                ..pair.clone()
            },
        ),
        (
            false,
            WakeReplay {
                primary_frame: 0,
                ..pair.clone()
            },
        ),
        (
            false,
            WakeReplay {
                probe_frame: 36,
                ..pair.clone()
            },
        ),
        (
            false,
            WakeReplay {
                probe_peak: Some(1.1),
                ..pair.clone()
            },
        ),
    ] {
        let mut a = Archive::new().unwrap();
        let u = clip(1, 12_000, K::Command);
        assert!(a.insert(0, 1_000, &u, 14_000, None));
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Err(Failure::Operation));
        let (id, _) = a.comparison(20_000).unwrap();
        let result = TranscribeResponse {
            model_id: comparison::MODEL.to_owned(),
            wake_replay: Some(replay),
            no_speech_prob: if valid { 0.99 } else { 0.01 },
            ..response("una prueba")
        };
        a.finish_comparison(id, Ok(&result));
        let mut page = a.page(0, "living", 0, 15_000).unwrap();
        Archive::preview(&mut page, "living").unwrap();
        let row = &page["rows"][0];
        assert!(row["admitted"].is_null());
        let e = &row["evaluation"];
        assert_eq!(e["possible_miss"], false);
        if valid {
            assert_eq!(e["third_failure"], "quality");
            assert_eq!(
                e["replay"],
                json!({"primary_peak":0.125,"probe_peak":1.0,
                                         "primary_ms":80,"probe_ms":2800})
            );
            assert!(e["text"].is_null() && e["third"].is_null());
        } else {
            assert!(e.get("third_failure").is_none());
            assert!(e["replay"].is_null());
            assert_eq!(e["text"], "una prueba");
        }
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn private_preview_keeps_origin_and_never_invents_an_ambiguous_room() {
    for (kind, cut, ambiguous, expected) in [
        (K::Command, false, false, "direct"),
        (K::Command, false, true, "ambiguous"),
        (K::Command, true, false, "cut"),
        (K::Command, true, true, "cut"),
        (K::RecoveredCommand, false, false, "recovered"),
        (K::FollowUp, false, false, "follow_up"),
        (K::MultiRateWake, false, false, "secondary"),
        (K::Ambient, false, false, "ambient"),
    ] {
        let mut a = Archive::new().unwrap();
        let mut u = clip(1, 12_000, kind);
        u.leading_speech_cut = cut;
        u.ambiguous_source = ambiguous;
        let metadata = (kind == K::Ambient).then(|| speech(&[]));
        assert!(a.insert(0, 1_000, &u, 14_000, metadata));
        if kind != K::Ambient {
            a.annotate(0, &u, "Nexa, prendé la luz", false);
        }
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Ok(&response("Nexa, apagá la luz del escritorio")));
        let mut page = a.page(0, "living", 0, 15_000).unwrap();
        Archive::preview(&mut page, "living").unwrap();
        let evaluation = &page["rows"][0]["evaluation"];
        assert_eq!(evaluation["origin"], expected);
        if matches!(expected, "ambiguous" | "cut" | "recovered") {
            assert!(
                evaluation["first"]["target"].is_null(),
                "{expected} {evaluation}"
            );
        } else if expected == "direct" {
            assert_eq!(evaluation["first"]["target"], "living");
        }
        assert_eq!(evaluation["second"]["target"], "escritorio", "{expected}");
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn independent_decoder_uses_unmodified_pcm_and_cannot_admit_a_turn() {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &u, 14_000, None));
    assert!(a.comparison(20_000).is_none());
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Err(Failure::Operation));
    let (other, request) = a.comparison(20_000).unwrap();
    assert_eq!(other, id);
    assert_eq!(request.mode(), SttMode::Review);
    assert_eq!(request.pcm_f32le, u.pcm_f32le);
    assert_eq!(request.sample_rate, 16_000);
    assert_eq!(request.language, "es");
    assert_eq!(request.beam_size, 1);
    assert!(request.hotwords.is_empty() && request.initial_prompt.is_empty());
    a.defer_comparison(id, false);
    assert_eq!(a.comparison(20_000).unwrap().0, id);
    let mut answer = response("Nexa, poné la luz al 40 por ciento");
    answer.model_id = comparison::MODEL.to_owned();
    a.finish_comparison(id, Ok(&answer));
    assert!(a.comparison(20_000).is_none());
    // The live text can arrive last. It must not be replaced by the comparison.
    a.annotate(0, &u, "Nexa, apagá la luz", false);
    let mut page = a.page(0, "living", 0, 15_000).unwrap();
    Archive::preview(&mut page, "living").unwrap();
    let row = &page["rows"][0];
    assert_eq!(row["admitted"], false);
    assert_eq!(row["text"], "Nexa, apagá la luz");
    assert_eq!(row["evaluation"]["text"], answer.text);
    assert_eq!(row["evaluation"]["changed"], true);
    assert_eq!(row["evaluation"]["third"]["percent"], 40);
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    assert_eq!(
        (
            status.comparison_completed,
            status.comparison_changed,
            status.possible_wake_misses
        ),
        (1, 1, 0)
    );
    assert!(a.visible(&page));
    a.forget(&u.utterance_id);
    assert!(!a.visible(&page));
    a.finish_comparison(id, Ok(&answer));
    assert_eq!(a.used, 0);
}

#[test]
#[allow(clippy::unwrap_used)]
fn only_unpaired_ambient_initial_names_are_possible_misses() {
    for order in [false, true] {
        for offset in [1_000, 15_000] {
            let mut a = Archive::new().unwrap();
            let talk = clip(1, 12_000, K::Ambient);
            let command = clip(2, 12_000 + offset, K::Command);
            let mut actions = [(&talk, 1), (&command, 0)];
            if order {
                actions.reverse();
            }
            for (u, room) in actions {
                let speech = (room == 1).then(|| speech(&[0.1; 192]));
                assert!(a.insert(room, 1_000, u, 30_000, speech));
            }
            while let Some((id, _)) = a.next("es") {
                a.finish(id, Ok(&response("Nexa, prendé la luz")));
            }
            let mut status = CommandReviewStatus::default();
            a.summarize(&mut status);
            assert_eq!(
                status.possible_wake_misses, 0,
                "a hinted recheck is not enough"
            );
            let mut answer = response("Nexa, prendé la luz");
            answer.model_id = comparison::MODEL.to_owned();
            while let Some((id, _)) = a.comparison(20_000) {
                a.finish_comparison(id, Ok(&answer));
            }
            let mut status = CommandReviewStatus::default();
            a.summarize(&mut status);
            assert_eq!(status.comparison_completed, 2);
            assert_eq!(status.possible_wake_misses, u32::from(offset == 15_000));
            let doc = a.page(1, "living", 0, 30_000).unwrap();
            assert_eq!(
                doc["rows"][0]["evaluation"]["possible_miss"],
                offset == 15_000
            );
            assert!(doc["rows"][0]["admitted"].is_null());
        }
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn comparison_rejects_bad_quality_wrong_engine_swapped_fields_and_stale_results() {
    for case in 0..5 {
        let mut a = Archive::new().unwrap();
        let u = clip(1, 10_000, K::Command);
        assert!(a.insert(0, 2_000, &u, 12_000, None));
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Ok(&response("segunda")));
        assert_eq!(a.comparison(20_000).unwrap().0, id);
        let mut answer = response("Nexa, encendé la luz");
        answer.model_id = comparison::MODEL.to_owned();
        match case {
            0 => answer.no_speech_prob = 0.9,
            1 => answer.model_id.clear(),
            2 => assert!(a.purge(100_000_000)),
            3 => {
                for _ in 0..2 {
                    a.defer_comparison(id, true);
                    assert_eq!(a.comparison(20_000).unwrap().0, id);
                }
                a.defer_comparison(id, true);
                assert!(a.comparison(20_000).is_none());
            }
            _ => {}
        }
        a.finish_comparison(id, Ok(&answer));
        if case == 4 {
            a.rows[0].comparison.result = a.rows[0].alternative.take();
        }
        let doc = a.page(0, "living", 0, 15_000).unwrap();
        assert!(!doc.to_string().contains(&answer.text));
        if case == 4 {
            assert_eq!(a.unreadable, 1);
        }
        if matches!(case, 2 | 4) {
            assert_eq!(a.used, 0);
        } else {
            assert_eq!(doc["rows"][0]["evaluation"]["status"], "unavailable");
            let reason = ["quality", "operation", "", "busy"][case];
            assert_eq!(doc["rows"][0]["evaluation"]["third_failure"], reason);
        }
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn authentication_failure_cannot_be_mistaken_for_filtered_speech() {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &u, 14_000, None));
    a.cipher = Cipher::new().unwrap();
    assert!(a.next("es").is_none());
    assert!(a.comparison(20_000).is_none());
    let doc = a.page(0, "fixture", 0, 15_000).unwrap();
    let row = &doc["rows"][0];
    assert_eq!(row["evaluation"]["second_failure"], "storage");
    assert_eq!(row["evaluation"]["third_failure"], "storage");
    assert!(row["alternative"].is_null() && row["evaluation"]["text"].is_null());
}

#[test]
#[allow(clippy::unwrap_used)]
fn empty_readings_and_retryable_interruptions_remain_distinct() {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &u, 14_000, None));
    let reserved = a.used;
    let (id, _) = a.next("es").unwrap();
    a.interrupted(id);
    let pending = a.page(0, "fixture", 0, 15_000).unwrap();
    let row = &pending["rows"][0];
    assert_eq!(row["check"], "pending");
    assert!(row["evaluation"].get("second_failure").is_none());
    assert_eq!(a.next("es").unwrap().0, id);
    a.finish(id, Ok(&response(" \u{feff} ")));
    assert_eq!(a.comparison(20_000).unwrap().0, id);
    a.defer_comparison(id, true);
    let pending = a.page(0, "fixture", 0, 15_000).unwrap();
    let e = &pending["rows"][0]["evaluation"];
    assert_eq!(e["status"], "pending");
    assert!(e.get("third_failure").is_none());
    assert_eq!(a.comparison(20_000).unwrap().0, id);
    let answer = TranscribeResponse {
        model_id: comparison::MODEL.to_owned(),
        compression_ratio: 0.0,
        ..response("")
    };
    a.finish_comparison(id, Ok(&answer));
    let doc = a.page(0, "fixture", 0, 15_000).unwrap();
    let e = &doc["rows"][0]["evaluation"];
    assert_eq!(e["second_failure"], "empty");
    assert_eq!(e["third_failure"], "empty");
    assert_eq!(a.used, reserved);
    let mut totals = CommandReviewStatus::default();
    a.summarize(&mut totals);
    assert_eq!((totals.recheck_failed, totals.comparison_failed), (1, 1));
    assert!(a.purge(100_000_000));
    assert_eq!(a.used, 0);
    assert!(!a.visible(&doc));
}

#[tokio::test]
#[allow(clippy::unwrap_used)]
async fn private_rpc_failures_are_classified_without_retaining_messages() {
    use tonic::Code;
    let elapsed = tokio::time::timeout(Duration::ZERO, std::future::pending()).await;
    assert!(matches!(classify(&elapsed), Err(Failure::Timeout)));
    for (code, expected) in [
        (Code::DeadlineExceeded, "timeout"),
        (Code::Cancelled, "interrupted"),
        (Code::ResourceExhausted, "busy"),
        (Code::Unavailable, "operation"),
        (Code::Internal, "operation"),
    ] {
        let mut a = Archive::new().unwrap();
        let u = clip(1, 12_000, K::Command);
        assert!(a.insert(0, 1_000, &u, 14_000, None));
        let (id, _) = a.next("es").unwrap();
        let rpc = Ok(Err(tonic::Status::new(code, "synthetic-private-detail")));
        a.finish(id, classify(&rpc));
        assert_eq!(a.comparison(20_000).unwrap().0, id);
        a.finish_comparison(id, classify(&elapsed));
        let doc = a.page(0, "fixture", 0, 15_000).unwrap();
        let e = &doc["rows"][0]["evaluation"];
        assert_eq!(e["second_failure"], expected);
        assert_eq!(e["third_failure"], "timeout");
        assert!(!doc.to_string().contains("synthetic-private-detail"));
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn paired_stats_purge_with_the_private_row_and_never_replace_mono_authority() {
    let mut a = Archive::new().unwrap();
    let mut u = clip(1, 10_000, K::Command);
    u.channels = Some(nexa_proto::v1::ChannelComparison {
        live_channel: Some(0),
        voice_frames: 12,
        background_frames: 13,
        energy: vec![24_100, 0],
        voice_energy: vec![24_000, 0],
        background_energy: vec![100, 0],
        clipped_samples: vec![0, 0],
        zero_frames: vec![0, 25],
    });
    assert!(!a.insert(0, 9_000, &u, 12_000, None));
    let totals = |a: &Archive| {
        let mut s = CommandReviewStatus::default();
        a.summarize(&mut s);
        s.channel_totals
    };
    assert!(totals(&a).is_none());
    assert!(a.insert(0, 2_000, &u, 12_000, None));
    let mut second = u.clone();
    second.utterance_id = "second".into();
    second.channels.as_mut().unwrap().live_channel = Some(1);
    assert!(a.insert(1, 2_000, &second, 12_000, None));
    let t = totals(&a).unwrap();
    assert_eq!(
        (t.segments, t.frames, t.voice_frames, t.background_frames),
        (2, 50, 24, 26)
    );
    assert_eq!(t.voice_energy, [48_000, 0]);
    assert_eq!(t.background_energy, [200, 0]);
    assert_eq!(t.zero_frames, [0, 50]);
    for i in 0..11 {
        let mut bad = u.clone();
        bad.utterance_id = format!("malformed-{i}");
        let pair = bad.channels.as_mut().unwrap();
        match i {
            0 => pair.live_channel = None,
            1 => pair.live_channel = Some(2),
            2 => pair.voice_frames = u32::MAX,
            3 => pair.background_frames += 1,
            4 => pair.clipped_samples[0] = u32::MAX,
            5 => pair.zero_frames[1] = 26,
            6 => pair.energy[0] = u64::MAX,
            7 => pair.voice_energy[1] = u64::MAX,
            8 => pair.zero_frames.clear(),
            9 => pair.background_energy.push(1),
            _ => {
                bad.pcm_f32le.truncate(1280 * 4 - 4);
            }
        }
        assert!(a.insert(0, 2_000, &bad, 12_000, None));
        assert_eq!(totals(&a).unwrap(), t);
    }
    let page = a.page(0, "living", 0, 12_000).unwrap();
    assert!(!page.to_string().contains("energy"));
    a.forget(&u.utterance_id);
    assert_eq!(totals(&a).unwrap().segments, 1);
    assert!(a.purge(100_000_000));
    assert!(totals(&a).is_none());
}
