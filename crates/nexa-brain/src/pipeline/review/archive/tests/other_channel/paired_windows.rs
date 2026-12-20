//! No calls to ML. Exercise real encrypted attachments on synthetic pairs.

use super::*;

fn ready(frames: usize, live: usize, neutral: &TranscribeResponse) -> (Archive, u64, SignalTicket) {
    let (u, other) = pair(1, live, frames);
    let mut a = Archive::new().unwrap();
    insert(&mut a, &u);
    let id = a.other_request(0, &u, NOW).unwrap().index;
    assert!(a.attach_other(0, id, &other, NOW));
    let (_, mut active, mut req) = take(&mut a);
    assert!(active.prepare(&mut req));
    assert!(!active.pair_candidate());
    assert!(a.open_signal_pair(id, active, neutral, NOW).is_none());
    a.finish_signal(id, active, Ok(neutral));
    let (_, mut ticket, mut req) = take(&mut a);
    assert!(!ticket.pair_candidate());
    assert!(ticket.prepare(&mut req));
    assert!(ticket.pair_candidate());
    (a, id, ticket)
}

fn omitted(a: &mut Archive) {
    assert!(!page(a).to_string().contains("paired_windows"));
}

#[test]
fn only_the_other_card_gets_one_whole_pair_even_when_its_text_is_empty() {
    for (live, text) in [(0, " "), (1, "Respuesta sintética")] {
        let reply = with_replay(text, 1);
        let (mut a, id, ticket) = ready(2, live, &with_replay("Activa", 2));
        let charges = a.used;
        let mut before = CommandReviewStatus::default();
        a.summarize(&mut before);
        let scan = a.open_signal_pair(id, ticket, &reply, NOW).unwrap();
        let measured = scan.measure().unwrap();
        omitted(&mut a);
        assert!(!measured.pair_candidate());
        a.finish_signal(id, measured, Ok(&reply));
        assert!(a.open_signal_pair(id, ticket, &reply, NOW).is_none());
        let raw_bytes = 2 * FRAME * 2;
        let released = if text.trim().is_empty() {
            crate::pipeline::review::archive::signal_trials::other_reservation(raw_bytes)
        } else {
            raw_bytes + 16
        };
        assert_eq!(a.used, charges - released);
        let (u, pcm) = pair(1, live, 2);
        assert!(a.other_request(0, &u, NOW).is_none());
        assert!(!a.attach_other(0, id, &pcm, NOW));
        for _ in 0..2 {
            let (_, mut next, mut request) = take(&mut a);
            assert!(next.prepare(&mut request));
            assert!(!next.pair_candidate());
            assert!(a.open_signal_pair(id, next, &reply, NOW).is_none());
            a.finish_signal(id, next, Ok(&reply));
        }
        let mut after = CommandReviewStatus::default();
        a.summarize(&mut after);
        rw25::expect_finished_trials(&mut before, !text.trim().is_empty());
        assert_eq!(after, before);
        let doc = page(&mut a);
        let trials = &doc["rows"][0]["signal_trials"];
        let wire = doc.to_string();
        assert_eq!(wire.matches("paired_windows").count(), 1);
        for field in ["strong_at_zero", "confident_halves", "ticks_10ms"] {
            assert!(!wire.contains(field));
        }
        let fields = |blocks| {
            json!({
                "blocks":blocks,"both_quiet":0,"live_quiet_other_strong":0,
                "other_quiet_live_strong":7,"live_gap":0,"other_gap":0
            })
        };
        assert_eq!(
            trials["other_neutral"]["paired_windows"],
            json!({
                "aligned":fields(8),"shifted":fields(7)
            })
        );
        for key in ["neutral", "other_neutral", "peak", "hp100"] {
            assert_eq!(trials[key]["levels"]["windows"]["blocks"], 8);
        }
        a.forget(&u.utterance_id);
        assert_eq!(a.used, 0);
        assert!(!a.visible(&doc));
    }
}

#[test]
fn channel_timing_keeps_the_sign_on_either_active_channel_and_expires_with_the_row() {
    use crate::pipeline::review::archive::Detail;

    const N: usize = FRAME * 48;
    let mut seed = 91u32;
    let a: Vec<i16> = (0..N / 160)
        .flat_map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            std::iter::repeat_n(if seed & 1 == 0 { 20 } else { 2048 }, 160)
        })
        .collect();
    // Displace only the second channel by seven ticks. The raw contrast
    // has differences in both directions. All of them vanish in phase.
    let mut b = a.clone();
    b.rotate_right(7 * 160);
    for (live, active, peer, delay) in [(0, &a, &b, 7), (1, &b, &a, -7)] {
        let (mut u, _) = pair(1, live, N / FRAME);
        u.pcm_f32le = active
            .iter()
            .flat_map(|&x| (f32::from(x) / 32768.0).to_le_bytes())
            .collect();
        let pcm: Vec<u8> = peer.iter().copied().flat_map(i16::to_le_bytes).collect();
        let channels = u.channels.as_mut().unwrap();
        let energy = a.iter().map(|x| u64::from(x.unsigned_abs()).pow(2)).sum();
        channels.energy.fill(energy);
        channels.voice_energy.fill(energy);
        channels.clipped_samples.fill(0);
        channels.zero_frames.fill(0);
        let mut archive = Archive::new().unwrap();
        insert(&mut archive, &u);
        let id = archive.other_request(0, &u, NOW).unwrap().index;
        assert!(archive.attach_other(0, id, &pcm, NOW));
        let reply = with_replay("Medición", 1);
        for other in [false, true] {
            let (_, mut ticket, mut request) = take(&mut archive);
            assert!(ticket.prepare(&mut request));
            if other {
                ticket = archive
                    .open_signal_pair(id, ticket, &reply, NOW)
                    .unwrap()
                    .measure()
                    .unwrap();
            }
            archive.finish_signal(id, ticket, Ok(&reply));
        }
        let mut detailed = archive
            .private_page(0, "living", 0, NOW, Detail::ChannelTiming)
            .unwrap();
        let timing = detailed["rows"][0]["signal_trials"]["other_neutral"]
            .as_object_mut()
            .unwrap()
            .remove("channel_timing")
            .unwrap();
        assert_eq!(timing["confident_halves"], 2);
        let c = &timing["contrast"];
        assert_eq!(c["ticks_10ms"], delay);
        for k in ["live_zero", "other_zero"] {
            assert!(c[k].as_u64().unwrap() > 0);
        }
        assert_eq!(c["live_corrected"], 0);
        assert_eq!(c["other_corrected"], 0);
        assert_eq!(
            detailed,
            archive
                .private_page(0, "living", 0, NOW, Detail::Quality)
                .unwrap()
        );
        archive.forget(&u.utterance_id);
        assert!(!archive.visible(&detailed));
        assert_eq!(archive.used, 0);
    }
}

#[test]
fn insufficient_evidence_never_loses_a_valid_individual_reading() {
    for failure in 0..7 {
        let mut neutral = with_replay("Activa", 1);
        let mut other = with_replay("Otra", 1);
        match failure {
            0 => neutral.wake_replay = None,
            1 => other.wake_replay = None,
            2 => neutral.wake_replay.as_mut().unwrap().primary_frame = 13,
            3 => other.wake_replay.as_mut().unwrap().probe_frame = 13,
            _ => (),
        }
        let (mut a, id, ticket) = ready(2, 0, &neutral);
        if failure == 4 {
            // Authentication fails for the original after its pass.
            let foreign = a.cipher.seal(id + 1, 0, Part::Audio, &[0; 16]).unwrap();
            a.rows[0].audio = foreign;
        }
        if failure == 5 {
            let invalid = (-0.0_f32).to_le_bytes().repeat(2 * FRAME);
            a.rows[0].audio = a.cipher.seal(id, 0, Part::Audio, &invalid).unwrap();
        }
        let now = if failure == 6 { a.rows[0].until } else { NOW };
        assert!(
            a.open_signal_pair(id, ticket, &other, now)
                .and_then(|s| s.measure())
                .is_none()
        );
        a.finish_signal(id, ticket, Ok(&other));
        omitted(&mut a);
        let doc = page(&mut a);
        let trials = &doc["rows"][0]["signal_trials"];
        assert_eq!(trials["neutral"]["text"], "Activa");
        assert_eq!(trials["other_neutral"]["text"], "Otra");
        assert_eq!(
            trials["neutral"].get("levels").is_some(),
            !matches!(failure, 0 | 2)
        );
        assert_eq!(
            trials["other_neutral"].get("levels").is_some(),
            !matches!(failure, 1 | 3)
        );
    }
}

#[test]
fn neither_a_late_ticket_nor_an_invalid_final_reply_can_publish_a_pair() {
    for failure in [Failure::Interrupted, Failure::Busy] {
        let reply = with_replay("Era válida", 2);
        let (mut a, id, first) = ready(2, 0, &reply);
        let original = a.used;
        let stale = a
            .open_signal_pair(id, first, &reply, NOW)
            .unwrap()
            .measure()
            .unwrap();
        a.finish_signal(id, stale, Err(failure));
        assert_eq!(a.used, original);
        omitted(&mut a);
        let (_, mut current, mut req) = take(&mut a);
        assert!(current.prepare(&mut req));
        assert!(a.open_signal_pair(id, first, &reply, NOW).is_none());
        a.finish_signal(id, stale, Ok(&reply));
        omitted(&mut a);
        let fresh = a
            .open_signal_pair(id, current, &reply, NOW)
            .unwrap()
            .measure()
            .unwrap();
        a.finish_signal(id, fresh, Ok(&result("Texto sin replay")));
        omitted(&mut a);
        assert_eq!(a.used, original - 2 * FRAME * 2 - 16);
        assert_eq!(
            page(&mut a)["rows"][0]["signal_trials"]["other_neutral"]["text"],
            "Texto sin replay"
        );
    }
}

#[test]
fn changed_source_or_expiry_vetoes_a_pair_without_reopening_the_slot() {
    for change in 0..9 {
        let reply = with_replay("Activa", 2);
        let (mut a, id, ticket) = ready(2, 1, &reply);
        assert!(a.open_signal_pair(id + 1, ticket, &reply, NOW).is_none());
        let measured = a
            .open_signal_pair(id, ticket, &reply, NOW)
            .unwrap()
            .measure()
            .unwrap();
        let row = &mut a.rows[0];
        match change {
            0 => row.kind = Source::Published(K::MultiRateWake),
            1 => row.origin = "ambient",
            2 => row.session = Some(1),
            3 => row.interrupted = true,
            4 => row.continuation = true,
            5 => row.duration_ms += 40,
            6 => row.channels = None,
            7 => row.deadline = Instant::now(),
            _ => {
                row.kind = Source::Incomplete { vad_voice_ms: 320 };
            }
        }
        assert!(a.open_signal_pair(id, ticket, &reply, NOW).is_none());
        a.finish_signal(id, measured, Ok(&reply));
        omitted(&mut a);
    }
}

#[test]
#[ignore = "release timing for synthetic ciphertext openings only"]
fn paired_windows_open_cost() {
    use std::{hint::black_box, sync::Mutex, time::Instant};
    let reply = with_replay("Control", 1);
    let (archive, id, ticket) = ready(87, 1, &reply);
    let state = Mutex::new(archive);
    let open = || {
        let guard = state.try_lock().unwrap();
        let scan = guard
            .open_signal_pair(id, ticket, black_box(&reply), NOW)
            .unwrap();
        drop(guard);
        scan
    };
    for _ in 0..10 {
        drop(black_box(open()));
    }
    let mut times = [0_u128; 201];
    for t in &mut times {
        let start = Instant::now();
        let scan = black_box(open());
        *t = start.elapsed().as_nanos();
        drop(scan);
    }
    times.sort_unstable();
    eprintln!(
        "paired_open samples=111360 n=201 p50_ns={} p95_ns={} p99_ns={} max_ns={}",
        times[100], times[190], times[198], times[200]
    );
}
