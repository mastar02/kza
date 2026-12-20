//! Signal-only fixtures. No requests, wall-clock sleeps or real microphones.
#![allow(clippy::unwrap_used)]

mod acoustic;
mod paired_windows;
mod quality;
mod signal_bands;
mod turn_signals;
mod voice_bounds;

use super::signal_trials::{insert, page, result, take};
use super::*;
use nexa_proto::v1::ChannelComparison;

const NOW: u64 = 14_000;
const FRAME: usize = 1280;

fn pair(id: u64, live: usize, frames: usize) -> (AudioUtterance, Vec<u8>) {
    let mut u = clip(id, 12_000, K::Command);
    let n = frames * FRAME;
    u.pcm_f32le = 0.0625_f32.to_le_bytes().repeat(n);
    let mut other = vec![0_i16; n];
    other[0] = -32_441;
    other[4] = i16::MIN;
    other[5] = 32_440;
    let mut energy = vec![2048_u64.pow(2) * n as u64; 2];
    energy[1 - live] = 32_441_u64.pow(2) + 32_768_u64.pow(2) + 32_440_u64.pow(2);
    let mut clipped_samples = vec![0; 2];
    let mut zero_frames = vec![0; 2];
    clipped_samples[1 - live] = 2;
    zero_frames[1 - live] = frames as u32 - 1;
    u.channels = Some(ChannelComparison {
        live_channel: Some(live as u32),
        voice_frames: frames as u32,
        background_frames: 0,
        voice_energy: energy.clone(),
        energy,
        background_energy: vec![0; 2],
        clipped_samples,
        zero_frames,
    });
    (u, other.into_iter().flat_map(i16::to_le_bytes).collect())
}

fn requested() -> (Archive, AudioUtterance, Vec<u8>, u64) {
    let (u, other) = pair(1, 1, 2);
    let mut a = Archive::new().unwrap();
    insert(&mut a, &u);
    let r = a.other_request(0, &u, NOW).unwrap();
    (a, u, other, r.index)
}

fn finish_active(a: &mut Archive) {
    let (id, mut ticket, mut request) = take(a);
    assert!(ticket.prepare(&mut request));
    a.finish_signal(id, ticket, Ok(&result("Control sintético")));
}

fn with_replay(text: &str, frame: u32) -> TranscribeResponse {
    TranscribeResponse {
        wake_replay: Some(nexa_proto::v1::WakeReplay {
            trial_voice: None,
            spanish_pair: None,
            literal_probe: None,
            rates: None,
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.0),
            probe_peak: Some(1.0),
            primary_frame: frame,
            probe_frame: 12,
        }),
        ..result(text)
    }
}

// Compare the entire projection at one instant, including the remaining TTL.
#[tokio::test(start_paused = true)]
async fn signal_replay_stays_on_the_right_view_and_never_supplies_a_missing_intent() {
    let (mut a, u, other, index) = requested();
    assert!(a.attach_other(0, index, &other, NOW));
    a.annotate(0, &u, "Nexa, la luz", false);
    let mut before = page(&mut a)["rows"][0].clone();
    before.as_object_mut().unwrap().remove("signal_trials");
    let sizes = a.used;
    for (i, name) in ["neutral", "other_neutral", "peak", "hp100"]
        .into_iter()
        .enumerate()
    {
        let (id, mut ticket, mut req) = take(&mut a);
        assert!(ticket.prepare(&mut req));
        let n = i as u32 + 1;
        let mut reply = with_replay(if i == 1 { " " } else { "Nexa, apagá la luz" }, n);
        if i == 2 {
            reply.no_speech_prob = 0.95;
        }
        let projection = page(&mut a);
        assert!(
            projection["rows"][0]["signal_trials"][name]
                .get("replay")
                .is_none()
        );
        a.finish_signal(id, ticket, Ok(&reply));
        a.finish_signal(id, ticket, Ok(&with_replay("Tardía", 11)));
        let mut row = page(&mut a)["rows"][0].clone();
        let views = row
            .as_object_mut()
            .unwrap()
            .remove("signal_trials")
            .unwrap();
        let v = &views[name];
        // Computed independently from this S16 pair with signal_views.py
        // in the lab. A rejected text may still have a valid signal.
        let [peak, rms, dc, zeros, run, repeated, near, rails, x2, x4] = [
            [2048, 2048, 2048, 0, 0, 1, 0, 0, 0, 0],
            [32768, 1114, 12, 2557, 2554, 0, 2, 1, 3, 3],
            [8192, 8192, 8192, 0, 0, 1, 0, 0, 0, 2560],
            [8034, 577, 81, 2313, 2313, 0, 0, 0, 0, 0],
        ][i];
        // The alternate channel's two near-rail samples share its first
        // block. The high-pass transient also fits in a single block.
        let [quiet, strong, near_blocks] = [[0, 8, 0], [7, 1, 1], [0, 8, 0], [7, 1, 0]][i];
        assert_eq!(
            v["levels"],
            json!({"samples":2560,"peak_abs":peak,"rms_floor":rms,"bias_abs":dc,
                "zeros":zeros,"zero_run":run,"repeat_frames":repeated,"near_full":near,
                "rails":rails,"x2_limit":x2,"x4_limit":x4,
                "windows":{"blocks":8,"quiet":quiet,"strong":strong,"near_full":near_blocks,
                    "gap_runs":0,"gap_blocks":0,"max_gap":0}}),
            "{name}"
        );
        assert_eq!(
            v["replay"],
            json!({"primary_peak":0.0,"probe_peak":1.0,"primary_ms":80*n,"probe_ms":960})
        );
        if i == 1 || i == 2 {
            assert_eq!(v["status"], "unavailable");
            assert_eq!(v["failure"], if i == 1 { "empty" } else { "quality" });
            assert!(v["text"].is_null() && v["guess"].is_null());
        } else {
            assert_eq!(v["status"], "done");
            assert_eq!(v["guess"]["intent"], "light_off");
        }
        assert_eq!(row, before);
    }
    assert_eq!(
        a.used,
        sizes - super::super::signal_trials::other_reservation(other.len())
    );
    let doc = page(&mut a);
    a.forget(&u.utterance_id);
    assert_eq!(a.used, 0);
    assert!(!a.visible(&doc));
}

#[test]
fn signal_replay_invalid_fields_do_not_suppress_text_or_leak_through_retries() {
    for n in 0..7 {
        let (mut a, _, _, _) = requested();
        let (id, mut ticket, mut req) = take(&mut a);
        assert!(ticket.prepare(&mut req));
        a.finish_signal(id, ticket, Err(Failure::Interrupted));
        let (_, mut next, mut req) = take(&mut a);
        assert!(next.prepare(&mut req));
        a.finish_signal(id, ticket, Ok(&with_replay("Tardía", 1)));
        assert!(
            page(&mut a)["rows"][0]["signal_trials"]["neutral"]
                .get("levels")
                .is_none()
        );
        let mut reply = with_replay("Nexa, apagá la luz", 1);
        let pair = reply.wake_replay.as_mut().unwrap();
        match n {
            0 => pair.recipe = "different".into(),
            1 => pair.primary_peak = Some(f32::NAN),
            2 => pair.probe_frame = 13,
            3 => pair.probe_peak = None,
            4 => pair.primary_frame = 0,
            5 => reply.model_id = "otro".into(),
            _ => reply.avg_logprob = f32::INFINITY,
        }
        a.finish_signal(id, next, Ok(&reply));
        let p = page(&mut a);
        let view = &p["rows"][0]["signal_trials"]["neutral"];
        assert!(view.get("replay").is_none());
        assert!(view.get("levels").is_none());
        assert_eq!(view["status"], if n >= 5 { "unavailable" } else { "done" });
    }
}

#[test]
fn signal_replay_disappears_after_erasure_and_keeps_no_result_for_a_late_response() {
    let (mut a, u, _, _) = requested();
    let (id, mut ticket, mut request) = take(&mut a);
    assert!(ticket.prepare(&mut request));
    let doc = page(&mut a);
    a.forget(&u.utterance_id);
    a.finish_signal(id, ticket, Ok(&with_replay("Tardía", 1)));
    assert!(a.rows.is_empty() && !a.visible(&doc));
    assert_eq!(a.used, 0);
}

#[test]
fn both_directions_are_neutral_same_crop_readings_on_the_one_unmodified_row() {
    for (live, frames) in [(0, 1), (1, 87)] {
        let (u, other) = pair(1, live, frames);
        let mut a = Archive::new().unwrap();
        insert(&mut a, &u);
        let size = a.used;
        let (until, deadline) = (a.rows[0].until, a.rows[0].deadline);
        let mut original = page(&mut a)["rows"][0].clone();
        let request = a.other_request(0, &u, NOW).unwrap();
        assert_eq!(
            request.sha256.as_slice(),
            digest(&SHA256, &u.pcm_f32le).as_ref()
        );
        assert_eq!(request.live, live as u32);
        assert_eq!(request.samples, (frames * FRAME) as u32);
        assert!(a.other_request(0, &u, NOW).is_none());
        assert_eq!(page(&mut a)["rows"][0], original);
        assert!(a.attach_other(0, request.index, &other, NOW + 1));
        assert!(!a.attach_other(0, request.index, &other, NOW + 2));
        assert_eq!(a.rows.len(), 1);
        let charged = a.used;
        assert!(charged >= size + other.len() + 16 + 512 + 16);
        assert_eq!(a.rows[0].bytes, charged);
        let views = &page(&mut a)["rows"][0]["signal_trials"];
        assert_eq!(views.as_object().unwrap().len(), 4);
        assert_eq!(
            views["other_neutral"],
            json!({"status":"pending","text":null,"guess":null})
        );
        let (id, mut ticket, mut request) = take(&mut a);
        assert!(ticket.prepare(&mut request));
        assert_eq!(request.pcm_f32le, u.pcm_f32le);
        a.finish_signal(id, ticket, Ok(&result("Original")));
        let (_, mut token, mut input) = take(&mut a);
        assert!(token.prepare(&mut input));
        let expected: Vec<u8> = other
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&x| (f32::from(i16::from_le_bytes(x)) / 32_768.).to_le_bytes())
            .collect();
        assert_eq!(
            input,
            TranscribeRequest {
                sample_rate: 16_000,
                pcm_f32le: expected,
                mode: SttMode::SignalTrial.into(),
                include_trial_voice: true,
                language: "es".into(),
                beam_size: 5,
                ..Default::default()
            }
        );
        assert!(a.next_signal(NOW, deadline).is_none());
        a.finish_signal(id, token, Ok(&result("Nexa, prendé la luz")));
        assert_eq!(a.used, charged - other.len() - 16);
        assert_eq!(a.rows[0].bytes, a.used);
        assert_eq!((a.rows[0].until, a.rows[0].deadline), (until, deadline));
        let mut row = page(&mut a)["rows"][0].clone();
        let readings = &row["signal_trials"];
        assert_eq!(readings["neutral"]["text"], "Original");
        assert_eq!(readings["other_neutral"]["status"], "done");
        assert_eq!(readings["other_neutral"]["text"], "Nexa, prendé la luz");
        assert_eq!(readings["other_neutral"]["guess"]["intent"], "light_on");
        assert_eq!(readings["peak"]["status"], "pending");
        row.as_object_mut().unwrap().remove("signal_trials");
        original.as_object_mut().unwrap().remove("signal_trials");
        assert_eq!(row, original);
        assert!(!a.attach_other(0, id, &other, NOW + 3));
        a.forget(&u.utterance_id);
        assert_eq!(a.used, 0);
    }
}

#[test]
fn only_the_latest_exact_direct_insert_can_request_once_even_in_rehearsal() {
    let (u, other) = pair(1, 1, 2);
    let mut a = Archive::new().unwrap();
    assert!(a.other_request(0, &u, NOW).is_none());
    assert!(!a.attach_other(0, 1, &other, NOW));
    assert!(a.insert(0, 2000, &u, NOW, None));
    assert!(!a.attach_other(0, 1, &other, NOW));
    assert!(a.other_request(1, &u, NOW).is_none());
    for mismatch in 0..8 {
        let mut changed = u.clone();
        match mismatch {
            0 => changed.room_id = "other".into(),
            1 => changed.utterance_id = "other".into(),
            2 => changed.captured_at_unix_ms += 1,
            3 => changed.audio_start_bound_unix_ms += 1,
            4 => changed.capture_epoch += 1,
            5 => changed.pcm_f32le[0] ^= 1,
            6 => changed.ambiguous_source = true,
            _ => changed.channels.as_mut().unwrap().live_channel = Some(0),
        }
        assert!(a.other_request(0, &changed, NOW).is_none());
        assert!(!a.attach_other(0, 1, &other, NOW));
    }
    let (next, _) = pair(2, 1, 2);
    assert!(a.insert_evaluation(0, 2000, &next, NOW, true));
    assert!(a.other_request(0, &u, NOW).is_none());
    let r = a.other_request(0, &next, NOW).unwrap();
    assert!(a.attach_other(0, r.index, &other, NOW));
    assert_eq!(page(&mut a)["rows"][0]["admitted"], false);
    a.forget(&next.utterance_id);
    assert!(a.other_request(0, &u, NOW).is_none());
}

#[test]
fn first_running_epoch_zero_still_requires_an_exact_parent() {
    let (mut u, other) = pair(1, 0, 2);
    let mut a = Archive::new().unwrap();
    u.capture_epoch = 0;
    assert!(a.insert(0, 2000, &u, NOW, None));
    let mut different_epoch = u.clone();
    different_epoch.capture_epoch = 1;
    assert!(a.other_request(0, &different_epoch, NOW).is_none());
    assert!(!a.attach_other(0, 1, &other, NOW));
    let request = a.other_request(0, &u, NOW).unwrap();
    assert!(a.attach_other(0, request.index, &other, NOW));
    assert!(!a.attach_other(0, request.index, &other, NOW));
}

#[test]
fn a_tied_location_keeps_its_label_and_cannot_supply_an_implicit_room() {
    let (mut u, other) = pair(1, 0, 33);
    let mut a = Archive::new().unwrap();
    u.ambiguous_source = true;
    insert(&mut a, &u);
    a.annotate(0, &u, "Nexa, la luz", false);
    let mut changed = u.clone();
    changed.ambiguous_source = false;
    assert!(a.other_request(0, &changed, NOW).is_none());
    let request = a.other_request(0, &u, NOW).unwrap();
    assert!(a.attach_other(0, request.index, &other, NOW));
    for _ in 0..4 {
        let (id, mut ticket, mut input) = take(&mut a);
        assert!(ticket.prepare(&mut input));
        a.finish_signal(id, ticket, Ok(&result("Nexa, apagá la luz")));
    }
    let row = &page(&mut a)["rows"][0];
    assert_eq!(row["evaluation"]["origin"], "ambiguous");
    assert_eq!(row["admitted"], false);
    for key in ["neutral", "other_neutral", "peak", "hp100"] {
        let trial = &row["signal_trials"][key];
        assert_eq!(trial["status"], "done");
        assert_eq!(trial["guess"]["intent"], "light_off");
        assert!(trial["guess"]["target"].is_null());
    }
}

#[test]
fn unsuitable_origins_never_gain_an_implicit_request() {
    let (clean, pcm) = pair(1, 0, 2);
    for case in 0..16 {
        let mut a = Archive::new().unwrap();
        let mut u = clean.clone();
        match case {
            0 => u.kind = K::Ambient.into(),
            1 => u.kind = K::MultiRateWake.into(),
            2 => u.kind = K::FollowUp.into(),
            3 => u.kind = K::RecoveredCommand.into(),
            4 => u.follow_up_of = "parent".into(),
            5 => u.continues_segment = true,
            6 => u.leading_speech_cut = true,
            7 => {
                u.ambiguous_source = true;
                u.leading_speech_cut = true;
            }
            8 => u.room_id.clear(),
            9 => u.utterance_id.clear(),
            10 => u.captured_at_unix_ms = 0,
            11 => u.audio_start_bound_unix_ms = 0,
            12 => u.channels = None,
            13 => u = pair(1, 0, 88).0,
            14 => u.sample_rate = 8000,
            _ => u.pcm_f32le.truncate(FRAME * 4 - 4),
        }
        let inserted = a.insert(
            0,
            2000,
            &u,
            NOW,
            (u.kind() == K::Ambient).then_some(speech(&[])),
        );
        assert_eq!(inserted, !matches!(case, 9..=11 | 14), "insert case {case}");
        for source in [&u, &clean] {
            assert!(a.other_request(0, source, NOW).is_none(), "case {case}");
        }
        assert!(!a.attach_other(0, 1, &pcm, NOW));
    }
}

#[test]
fn incorrect_size_energy_near_limit_count_or_zero_frames_consume_the_only_response() {
    for case in 0..6 {
        let (mut a, u, other, id) = requested();
        let mut bad = other.clone();
        let mut room = 0;
        match case {
            0 => room = 1,
            1 => bad.truncate(bad.len() - 1),
            2 => bad.extend([0, 0]),
            3 => bad[0] ^= 1,
            // Equal energy, one fewer sample above the threshold.
            // 32441² = 32440² + 254² + 19² + 2².
            4 => bad[..8]
                .copy_from_slice([32440_i16, 254, 19, 2].map(i16::to_le_bytes).as_flattened()),
            // Equal energy and near-limit count, one fewer zero frame.
            _ => bad.copy_within(10..12, FRAME * 2),
        }
        if case == 5 {
            bad[10..12].fill(0);
        }
        let before = a.used;
        assert!(!a.attach_other(room, id, &bad, NOW));
        assert!(!a.attach_other(0, id, &other, NOW));
        assert!(a.other_request(0, &u, NOW).is_none());
        assert_eq!(a.used, before);
        assert!(
            page(&mut a)["rows"][0]["signal_trials"]
                .get("other_neutral")
                .is_none()
        );
    }
}

#[test]
fn storage_limit_applies_before_transfer_including_text_and_cipher_tags() {
    for short in [0, 1] {
        let (u, other) = pair(1, 1, 1);
        let mut a = Archive::new().unwrap();
        insert(&mut a, &u);
        let original = a.used;
        a.max_bytes =
            original + super::super::signal_trials::other_reservation(other.len()) - short;
        let request = a.other_request(0, &u, NOW);
        assert_eq!(request.is_some(), short == 0);
        assert_eq!((a.used, a.rows.len(), a.evicted.rows), (original, 1, 0));
        assert_eq!(a.attach_other(0, a.rows[0].index, &other, NOW), short == 0);
        assert_eq!(a.used, if short == 0 { a.max_bytes } else { original });
    }
}

#[test]
fn response_deadlines_erasure_and_capacity_preserve_the_original_limits() {
    for delta in [Some(1999_u64), Some(2000), None] {
        let (mut a, _, pcm, id) = requested();
        let now = delta.map_or(NOW - 1, |d| NOW + d);
        assert_eq!(a.attach_other(0, id, &pcm, now), delta == Some(1999));
        assert!(!a.attach_other(0, id, &pcm, NOW));
    }
    for expiry in 0..3 {
        let (mut a, u, pcm, id) = requested();
        match expiry {
            0 => a.rows[0].deadline = Instant::now(),
            1 => a.rows[0].until = NOW,
            _ => a.forget(&u.utterance_id),
        }
        assert!(!a.attach_other(0, id, &pcm, NOW));
        assert!(a.rows.is_empty() && a.used == 0);
    }
    let (mut a, _, other, id) = requested();
    let (next, _) = pair(2, 0, 1);
    assert!(a.insert(1, 2000, &next, NOW, None));
    let used = a.used;
    a.max_bytes = used + other.len();
    assert!(!a.attach_other(0, id, &other, NOW));
    assert_eq!((a.used, a.rows.len(), a.evicted.rows), (used, 2, 0));
    a.max_bytes += 4096;
    assert!(!a.attach_other(0, id, &other, NOW));
}

#[tokio::test(start_paused = true)]
async fn rw31_ticket_deadline_precedes_even_an_exhausted_budget() {
    for full in [false, true] {
        let (mut a, _, pcm, id) = requested();
        let original_limit = a.max_bytes;
        if full {
            a.cap_at_current_usage();
        }
        let used = a.used;
        // The row and its request are still current. Only transit expired.
        assert_eq!(
            a.attach_other_until(0, id, &pcm, NOW, Instant::now()),
            Delivery::Rejected
        );
        assert_eq!(a.used, used);
        // The expired ticket consumed the row's single opportunity. A valid
        // deadline and restored space cannot make that same request reusable.
        a.max_bytes = original_limit;
        assert_eq!(
            a.attach_other_until(0, id, &pcm, NOW, Instant::now() + Duration::from_secs(1)),
            Delivery::Rejected
        );
        assert_eq!(a.used, used);
    }
}

#[tokio::test(start_paused = true)]
async fn rw31_fresh_ticket_with_time_left_distinguishes_capacity() {
    for expected in [Delivery::Attached, Delivery::NoSpace] {
        let (mut a, _, pcm, id) = requested();
        let used = a.used;
        if expected == Delivery::NoSpace {
            a.cap_at_current_usage();
        }
        assert_eq!(
            a.attach_other_until(0, id, &pcm, NOW, Instant::now() + Duration::from_secs(1)),
            expected
        );
        let charge = super::super::signal_trials::other_reservation(pcm.len());
        assert_eq!(
            a.used,
            used + usize::from(expected == Delivery::Attached) * charge
        );
    }
}

#[test]
fn unreadable_attachment_is_terminal_and_does_not_fall_back_to_active_audio() {
    let (mut a, _, pcm, id) = requested();
    let base = a.used;
    assert!(a.attach_other(0, id, &pcm, NOW));
    finish_active(&mut a);
    let deadline = a.rows[0].deadline;
    let original = std::mem::replace(&mut a.cipher, Cipher::new().unwrap());
    assert!(a.next_signal(NOW, deadline).is_none());
    a.cipher = original;
    assert_eq!(a.used, base);
    let row = &page(&mut a)["rows"][0];
    assert_eq!(row["signal_trials"]["neutral"]["status"], "done");
    assert_eq!(
        row["signal_trials"]["other_neutral"],
        json!({"status":"unavailable","failure":"storage","text":null,"guess":null})
    );
    assert_eq!(row["signal_trials"]["peak"]["status"], "pending");
}

#[test]
fn retries_keep_sealed_audio_until_terminal_failure_and_ignore_late_results() {
    for (terminal, failure) in ["busy", "timeout", "quality", "empty"]
        .into_iter()
        .enumerate()
    {
        let (mut a, u, pcm, id) = requested();
        let base = a.used;
        assert!(a.attach_other(0, id, &pcm, NOW));
        let charged = a.used;
        finish_active(&mut a);
        let (_, old, _) = take(&mut a);
        a.finish_signal(id, old, Err(Failure::Busy));
        let (_, second, _) = take(&mut a);
        a.finish_signal(id, old, Ok(&result("Respuesta tardía")));
        assert!(a.signal_current(id, second, NOW));
        a.finish_signal(id, second, Err(Failure::Interrupted));
        assert_eq!(a.used, charged);
        let (_, last, _) = take(&mut a);
        match terminal {
            0 => a.finish_signal(id, last, Err(Failure::Busy)),
            1 => a.finish_signal(id, last, Err(Failure::Timeout)),
            2 => a.finish_signal(id, last, Ok(&response("Modelo ajeno"))),
            _ => a.finish_signal(id, last, Ok(&result(" "))),
        }
        assert_eq!(a.used, base);
        assert_eq!(a.rows[0].bytes, base);
        assert_eq!(
            page(&mut a)["rows"][0]["signal_trials"]["other_neutral"],
            json!({"status":"unavailable","failure":failure,"text":null,"guess":null})
        );
        a.finish_signal(id, last, Ok(&result("Segunda respuesta")));
        assert_eq!(a.used, base);
        a.forget(&u.utterance_id);
        assert_eq!(a.used, 0);
    }
}
