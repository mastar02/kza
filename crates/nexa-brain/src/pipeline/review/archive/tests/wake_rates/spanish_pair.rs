//! RT55. All samples, marks and RPC responses are synthetic.
#![allow(clippy::unwrap_used)]
use super::*;
use nexa_proto::v1::{SpanishMarks, SpanishPair, SpanishPairRecipe};

const RECIPE: i32 = SpanishPairRecipe::EsRnnt160V1 as i32;
const CODES: [u8; 8] = [2, 0, 2, 4, 1, 4, 3, 0];
const N: u32 = 6400;

fn reply(samples: u32) -> TranscribeResponse {
    let mut answer = literal_answer(samples);
    let marks = |i| SpanishMarks {
        address: Some(i32::from(CODES[i])),
        caution: Some(i32::from(CODES[i + 1])),
        target: Some(i32::from(CODES[i + 2])),
        action: Some(i32::from(CODES[i + 3])),
    };
    answer.wake_replay.as_mut().unwrap().spanish_pair = Some(SpanishPair {
        recipe: RECIPE,
        samples: Some(samples),
        plain: Some(marks(0)),
        lead160: Some(marks(4)),
    });
    answer
}

fn queued(kind: K, samples: u32, last: f32) -> Archive {
    let mut a = Archive::new().unwrap();
    let mut u = clip(1, 12_000, kind);
    u.pcm_f32le = vec![0; samples as usize * 4];
    u.pcm_f32le[(samples as usize - 1) * 4..].copy_from_slice(&last.to_le_bytes());
    if kind == K::FollowUp {
        u.follow_up_of = "parent".into();
    }
    assert!(a.insert(
        0,
        1000,
        &u,
        14_000,
        (kind == K::Ambient).then_some(speech(&[]))
    ));
    let (id, second) = a.next("es").unwrap();
    assert_eq!(second.spanish_pair_recipe, 0);
    a.finish(id, Err(Failure::Operation));
    a
}

fn dispatch(a: &mut Archive, literal: bool, recipe: i32) -> u64 {
    let (id, request) = a.comparison(20_000).unwrap();
    assert_eq!(request.mode(), SttMode::Review);
    assert!(request.include_wake_rates && !request.include_trial_voice);
    assert!(request.hotwords.is_empty() && request.initial_prompt.is_empty());
    assert_eq!(request.include_literal_probe, literal);
    assert_eq!(request.spanish_pair_recipe, recipe);
    let original = a.cipher.open(id, 0, Part::Audio, &a.rows[0].audio).unwrap();
    assert!(request.pcm_f32le == *original);
    id
}

fn start() -> (Archive, u64) {
    let mut a = queued(K::Command, N, 0.);
    let id = dispatch(&mut a, true, RECIPE);
    (a, id)
}

fn read(a: &Archive) -> Option<[u8; 8]> {
    let row = a.rows.front()?;
    row.comparison
        .spanish_pair(&a.cipher, row.index, row.room)
        .map(|codes| *codes)
}

#[test]
fn only_published_requests_with_a_canonical_short_original_negotiate_the_pair() {
    for kind in [
        K::Command,
        K::FollowUp,
        K::RecoveredCommand,
        K::MultiRateWake,
        K::Ambient,
    ] {
        let enabled = kind != K::Ambient;
        let mut a = queued(kind, N, -1.);
        let id = dispatch(&mut a, true, if enabled { RECIPE } else { 0 });
        a.finish_comparison(id, Ok(&reply(N)));
        assert_eq!(read(&a), enabled.then_some(CODES));
        assert!(a.rows[0].comparison.literal(&a.cipher, id, 0).is_some());
    }

    // Isolate source, session and opt-in from duration. A reclassification
    // after dispatch cannot authorize an unsolicited diagnostic.
    for (kind, session) in [
        (Source::Incomplete { vad_voice_ms: 240 }, None),
        (Source::Published(K::Ambient), None),
        (Source::Published(K::Unspecified), None),
        (Source::Published(K::Command), Some(1)),
    ] {
        let mut a = queued(K::Command, N, 0.);
        a.rows[0].kind = kind;
        a.rows[0].session = session;
        let id = dispatch(&mut a, true, 0);
        a.rows[0].kind = Source::Published(K::Command);
        a.rows[0].session = None;
        a.finish_comparison(id, Ok(&reply(N)));
        assert!(read(&a).is_none());
    }

    for (n, last, literal, enabled) in [
        (5119, 0., false, false),
        (5120, 0., true, true),
        (5121, 0., true, true),
        (64_000, 32767. / 32768., true, true),
        (64_001, 0., true, false),
        (112_000, 0., true, false),
        (112_001, 0., false, false),
        (N, -0., false, false),
        (N, f32::NAN, false, false),
        (N, 1., false, false),
        (N, 0.5 / 32768., false, false),
    ] {
        let mut a = queued(K::Command, n, last);
        let id = dispatch(&mut a, literal, if enabled { RECIPE } else { 0 });
        a.finish_comparison(id, Ok(&reply(n)));
        assert_eq!(read(&a), enabled.then_some(CODES));
        assert_eq!(
            a.rows[0].comparison.literal(&a.cipher, id, 0).is_some(),
            literal
        );
    }
}

#[test]
fn neither_incomplete_reviews_nor_signal_trials_request_the_pair() {
    use super::super::{incomplete, signal_trials as trials};

    let mut a = Archive::new().unwrap();
    let meta = incomplete::meta(1);
    assert!(a.insert_incomplete(0, 1000, &meta, &incomplete::bytes(), 14_000));
    let (id, second) = a.next("es").unwrap();
    assert_eq!(second.spanish_pair_recipe, 0);
    a.finish(id, Err(Failure::Operation));
    assert_eq!(dispatch(&mut a, true, 0), id);
    a.finish_comparison(id, Ok(&reply(meta.samples)));
    assert!(read(&a).is_none());
    assert!(a.rows[0].comparison.literal(&a.cipher, id, 0).is_some());

    let mut b = Archive::new().unwrap();
    let paired = trials::paired(2, K::Command);
    assert!(b.insert(0, 1000, &paired, 14_000, None));
    let (command, second) = b.next("es").unwrap();
    assert_eq!(second.spanish_pair_recipe, 0);
    b.finish(command, Err(Failure::Operation));
    assert_eq!(dispatch(&mut b, true, RECIPE), command);
    b.finish_comparison(command, Ok(&reply(32_000)));
    assert_eq!(read(&b), Some(CODES));
    for archive in [&mut a, &mut b] {
        let (_, mut ticket, mut input) = trials::take(archive);
        assert!(ticket.prepare(&mut input));
        assert_eq!(input.mode(), SttMode::SignalTrial);
        assert_eq!(input.spanish_pair_recipe, 0);
    }
}

#[test]
fn no_partial_or_unbound_pair_can_replace_the_text_or_literal() {
    for case in 0..10 {
        let (mut a, id) = start();
        let mut answer = reply(N);
        let wake = answer.wake_replay.as_mut().unwrap();
        let pair = wake.spanish_pair.as_mut().unwrap();
        match case {
            0 => wake.spanish_pair = None,
            1 => pair.recipe = 0,
            2 => pair.recipe = 257,
            3 => pair.samples = None,
            4 => pair.samples = Some(N - 1), // Same duration rounded to ms.
            5 => pair.plain = None,
            6 => pair.lead160 = None,
            7 => pair.plain.as_mut().unwrap().caution = Some(1),
            8 => pair.lead160.as_mut().unwrap().address = None,
            _ => pair.lead160.as_mut().unwrap().action = Some(256),
        }
        a.finish_comparison(id, Ok(&answer));
        let c = &a.rows[0].comparison;
        assert!(read(&a).is_none());
        assert!(c.check == Check::Done && c.result.is_some() && c.rate_replay.is_some());
        assert_eq!(
            c.literal(&a.cipher, id, 0),
            Some(json!({"label":4,"band":3}))
        );
        assert!(a.comparison(20_000).is_none());
    }
}

#[test]
fn the_rpc_replay_both_tempos_and_live_grant_must_still_be_valid() {
    for case in 0..10 {
        let (mut a, id) = start();
        let mut answer = reply(N);
        let wake = answer.wake_replay.as_mut().unwrap();
        match case {
            0 => answer.model_id.push('x'),
            1 => answer.avg_logprob = f32::NAN,
            2 => wake.recipe.push('x'),
            3 => wake.probe_peak = None,
            4 => wake.rates = None,
            5 => wake.rates.as_mut().unwrap().frame_11 = 0,
            6 => wake.rates.as_mut().unwrap().peak_12 = Some(f32::NAN),
            7 => wake.rates.as_mut().unwrap().recipe.push('x'),
            8 => answer.wake_replay = None,
            _ => (), // Pause registered while returning the RPC.
        }
        a.finish_review(id, Ok(&answer), case != 9);
        assert!(read(&a).is_none());
        assert!(a.rows[0].comparison.literal(&a.cipher, id, 0).is_none());
    }
}

#[test]
fn optional_readings_are_independent_and_text_keeps_first_use_of_storage() {
    for budget in 0..=3 {
        let (mut a, id) = start();
        let used = a.used;
        a.cipher.limit_remaining_seals(budget);
        a.finish_comparison(id, Ok(&reply(N)));
        let c = &a.rows[0].comparison;
        assert_eq!(c.result.is_some(), budget >= 1);
        assert_eq!(c.literal(&a.cipher, id, 0).is_some(), budget >= 2);
        assert_eq!(read(&a), (budget == 3).then_some(CODES));
        assert_eq!(a.used, used);
    }
    for missing in [false, true] {
        let (mut a, id) = start();
        let mut answer = reply(N);
        let probe = &mut answer.wake_replay.as_mut().unwrap().literal_probe;
        if missing {
            *probe = None;
        } else {
            probe.as_mut().unwrap().band = Some(0);
        }
        answer.no_speech_prob = 0.99;
        a.finish_comparison(id, Ok(&answer));
        let c = &a.rows[0].comparison;
        assert!(c.result.is_none() && c.literal(&a.cipher, id, 0).is_none());
        assert_eq!(read(&a), Some(CODES));
        assert!(a.rows[0].admitted.is_none() && !a.rows[0].possible_miss());
        assert!(c.spanish_pair(&a.cipher, id + 1, 0).is_none());
        assert!(c.spanish_pair(&a.cipher, id, 1).is_none());
        assert!(c.spanish_pair(&Cipher::new().unwrap(), id, 0).is_none());
    }
}

#[test]
fn interruptions_clear_the_attempt_and_keep_the_existing_retry_limits() {
    for (busy, attempts, cause) in [(true, 3, Failure::Busy), (false, 4, Failure::Interrupted)] {
        let mut a = queued(K::FollowUp, N, 0.);
        for _ in 0..attempts {
            let id = dispatch(&mut a, true, RECIPE);
            a.defer_comparison(id, busy);
            a.finish_comparison(id, Ok(&reply(N)));
            assert!(read(&a).is_none());
        }
        assert!(a.comparison(20_000).is_none());
        assert!(a.rows[0].comparison.check == Check::Failed(cause));
    }

    let (mut a, id) = start();
    a.defer_comparison(id, false);
    assert_eq!(dispatch(&mut a, true, RECIPE), id);
    let mut zeroes = reply(N);
    let pair = zeroes
        .wake_replay
        .as_mut()
        .unwrap()
        .spanish_pair
        .as_mut()
        .unwrap();
    let empty = Some(SpanishMarks {
        address: Some(0),
        caution: Some(0),
        target: Some(0),
        action: Some(0),
    });
    pair.plain = empty;
    pair.lead160 = empty;
    a.finish_comparison(id, Ok(&zeroes));
    a.finish_comparison(id, Ok(&reply(N)));
    assert_eq!(read(&a), Some([0; 8]));
    a.forget("clip-1");
    assert!(a.rows.is_empty() && a.used == 0);
}

#[tokio::test(start_paused = true)]
async fn a_late_response_cannot_recreate_expired_or_erased_measurements() {
    for cause in ["wall", "monotonic", "forget"] {
        let (mut a, id) = start();
        match cause {
            "wall" => assert!(a.purge(a.rows[0].until)),
            "monotonic" => {
                // Expiry between the consumer's purge and the final seal.
                tokio::time::advance(a.rows[0].deadline - Instant::now()).await;
                a.finish_comparison(id, Ok(&reply(N)));
                assert!(read(&a).is_none());
                assert!(a.purge(14_000));
            }
            _ => a.forget("clip-1"),
        }
        a.finish_comparison(id, Ok(&reply(N)));
        assert!(a.rows.is_empty() && a.used == 0);
    }
}

#[tokio::test(start_paused = true)]
async fn a_measured_pair_changes_no_existing_page_status_or_diagnostic_order() {
    let (mut a, id) = start();
    let (mut control, other) = start();
    assert_eq!(id, other);
    let mut response = reply(N);
    a.cap_at_current_usage();
    a.finish_comparison(id, Ok(&response));
    response.wake_replay.as_mut().unwrap().spanish_pair = None;
    control.finish_comparison(id, Ok(&response));
    assert_eq!(read(&a), Some(CODES));
    assert_eq!(read(&control), None);
    assert_eq!(a.used, control.used);
    let summary = |archive: &Archive| {
        let mut status = CommandReviewStatus::default();
        archive.summarize(&mut status);
        status
    };
    assert_eq!(summary(&a), summary(&control));
    let order = |archive: &Archive| {
        let row = &archive.rows[0];
        (
            row.possible_miss(),
            row.comparison.tempo_disagreement(row.duration_ms),
        )
    };
    assert_eq!(order(&a), order(&control));
    for detail in [
        Detail::Basic,
        Detail::Quality,
        Detail::ChannelTiming,
        Detail::TrialVoice,
        Detail::TurnSignals,
        Detail::VoiceBounds,
        Detail::SignalBands,
        Detail::LiteralProbe,
        Detail::CapLevels,
    ] {
        let page = |archive: &mut Archive| {
            let mut doc = archive
                .private_page(0, "fixture", 0, 14_000, detail)
                .unwrap();
            Archive::preview(&mut doc, "fixture").unwrap();
            assert!(!doc.to_string().contains("spanish_pair"));
            doc
        };
        assert_eq!(page(&mut a), page(&mut control));
    }
    for origin in [false, true] {
        let page = |archive: &Archive| {
            archive
                .acoustic_page(0, "fixture", 0, 14_000, origin)
                .unwrap()
        };
        assert_eq!(page(&a), page(&control));
    }
    eprintln!(
        "RT55 segment_bytes={} overhead_bytes={} budget_bytes={}",
        size_of::<Segment>(),
        size_of::<Segment>() + 4 * 16 + (2 + 16) + CAP_BYTES + (8 + 16),
        ROW_OVERHEAD
    );
}
