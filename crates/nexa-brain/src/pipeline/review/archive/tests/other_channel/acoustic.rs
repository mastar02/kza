//! Synthetic AC9 projections. The only measurements come from the stored row.
mod command_origin;
mod rw159;

use super::super::{incomplete as dropped, signal_trials::paired};
use super::*;
use nexa_proto::v1::TrialVoice;

fn acoustic(a: &Archive) -> Value {
    a.acoustic_page(0, "living", 0, NOW, false).unwrap()
}

fn trial(state: &str, signal: &str, margin: &str) -> Value {
    json!({"trial_state":state,"trial_signal":signal,"trial_margin":margin})
}

fn totals(live: u32, frames: u32, voice: [u64; 2], floor: [u64; 2]) -> ChannelComparison {
    ChannelComparison {
        live_channel: Some(live),
        voice_frames: frames,
        background_frames: frames,
        voice_energy: voice.to_vec(),
        background_energy: floor.to_vec(),
        energy: vec![voice[0] + floor[0], voice[1] + floor[1]],
        clipped_samples: vec![0; 2],
        zero_frames: (0..2)
            .map(|i| frames * (u32::from(voice[i] == 0) + u32::from(floor[i] == 0)))
            .collect(),
    }
}

#[test]
fn simpson_contrast_follows_each_crop_and_the_active_channel() {
    for (live, expected) in [(0, "live"), (1, "other")] {
        let mut a = Archive::new().unwrap();
        for (id, voice, floor) in [(1, [16, 900], [1, 100]), (2, [400, 1], [100, 1])] {
            let (mut u, _) = pair(id, live, 2);
            u.channels = Some(totals(live as u32, 1, voice, floor));
            assert!(a.insert(0, 1_000, &u, NOW, None));
        }
        // Both within-crop ratios favor physical channel zero. Pooling gives
        // 416/101 vs 901/101 and would invert both answers.
        let doc = acoustic(&a);
        assert_eq!(doc["rows"].as_array().unwrap().len(), 2);
        for row in doc["rows"].as_array().unwrap() {
            assert_eq!(row["channel_contrast"], expected);
            assert_eq!(row["rounding_contrast"], "indeterminate");
        }
        let (mut pooled, _) = pair(3, live, 4);
        pooled.channels = Some(totals(live as u32, 2, [416, 901], [101, 101]));
        assert_eq!(
            channels::Paired::validated(&pooled).unwrap().contrast(),
            if live == 0 { "other" } else { "live" }
        );
    }
}

#[test]
fn an_individual_contrast_can_survive_rounding_or_be_near_the_rail() {
    for (live, sign) in [(0, "live"), (1, "other")] {
        let mut a = Archive::new().unwrap();
        let (mut u, _) = pair(1, live, 2);
        let power = |n: u64| (FRAME as u64) * n * n;
        u.channels = Some(totals(
            live as u32,
            1,
            [power(512); 2],
            [power(16), power(32)],
        ));
        assert!(a.insert(0, 1_000, &u, NOW, None));
        let (mut second, _) = pair(2, live, 2);
        let mut near = totals(live as u32, 1, [power(32_767); 2], [power(16), power(32)]);
        near.clipped_samples.fill(FRAME as u32);
        second.channels = Some(near);
        assert!(a.insert(0, 1_000, &second, NOW, None));
        let page = acoustic(&a);
        for i in 0..2 {
            assert_eq!(page["rows"][i]["channel_contrast"], sign);
        }
        assert_eq!(page["rows"][0]["rounding_contrast"], "clipped");
        assert_eq!(page["rows"][1]["rounding_contrast"], sign);
    }
}

#[test]
fn products_wider_than_u64_do_not_round_away_a_unit_of_difference() {
    let (mut u, _) = pair(1, 0, 150);
    let samples = 75 * FRAME as u64;
    let full = samples << 30;
    let mut m = totals(0, 75, [full; 2], [full; 2]);
    m.clipped_samples.fill((2 * samples) as u32);
    u.channels = Some(m);
    assert_eq!(channels::Paired::validated(&u).unwrap().contrast(), "equal");
    let n = (samples - 2) * 20_000_u64.pow(2) + 1;
    assert!(n.checked_mul(n).is_none());
    // (n+1)(n-1) < n*n, well below the resolution of the ordinary dB card.
    u.channels = Some(totals(0, 75, [n + 1, n], [n, n - 1]));
    let pair = channels::Paired::validated(&u).unwrap();
    assert_eq!(pair.card()["power_ratio_db"], json!([0.0, 0.0]));
    assert_eq!(pair.contrast(), "other");
}

#[test]
fn missing_classes_and_zero_energy_are_distinct_on_both_channels() {
    let (mut u, _) = pair(1, 1, 2);
    let contrast = |u: &AudioUtterance| channels::Paired::validated(u).unwrap().contrast();
    assert_eq!(contrast(&u), "unclassified");
    let c = u.channels.as_mut().unwrap();
    c.voice_frames = 0;
    c.background_frames = 2;
    std::mem::swap(&mut c.voice_energy, &mut c.background_energy);
    assert_eq!(contrast(&u), "unclassified");
    for (voice, floor) in [
        ([0, 1], [1, 1]),
        ([1, 0], [1, 1]),
        ([1, 1], [0, 1]),
        ([1, 1], [1, 0]),
    ] {
        u.channels = Some(totals(1, 1, voice, floor));
        assert_eq!(contrast(&u), "zero");
    }
}

#[test]
fn margin_uses_inclusive_counter_boundaries_and_rail_precedence() {
    for (x, expected) in [
        (i16::MIN, "rail"),
        (i16::MAX, "rail"),
        (-32767, "below_two"),
        (-16384, "below_two"),
        (16384, "below_two"),
        (16383, "below_four"),
        (-8192, "below_four"),
        (8192, "below_four"),
        (-8191, "four"),
        (0, "four"),
    ] {
        let sample = (f32::from(x) / 32768.).to_le_bytes();
        let levels = signal_levels::Levels::measure(&sample).unwrap();
        assert_eq!(levels.trial_margin(), expected, "{x}");
    }
}

fn voiced(text: &str, positive: u32, strong: u32, longest: u32) -> TranscribeResponse {
    let mut reply = with_replay(text, 1);
    reply.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
        recipe: "silero80-v1".into(),
        frames: Some(4),
        voiced: Some(positive),
        strong: Some(strong),
        longest: Some(longest),
        bounds: None,
    });
    reply
}

#[tokio::test(start_paused = true)]
async fn acoustic_coverage_survives_rejected_text_but_needs_the_actual_pair_measurement() {
    for measured in [false, true] {
        let mut a = Archive::new().unwrap();
        let (u, other) = pair(1, 1, 4);
        insert(&mut a, &u);
        let id = a.other_request(0, &u, NOW).unwrap().index;
        assert_eq!(
            acoustic(&a)["rows"][0]["trial_coverage"][1],
            trial("absent", "none", "unknown")
        );
        assert!(a.attach_other(0, id, &other, NOW));
        for (slot, reply) in [
            voiced(" ", 3, 3, 3),
            voiced("Control", 1, 0, 0),
            voiced("Control", 0, 0, 0),
            with_replay("Control", 1),
        ]
        .into_iter()
        .enumerate()
        {
            let (_, mut ticket, mut request) = take(&mut a);
            assert!(ticket.prepare(&mut request));
            if slot == 1 && measured {
                ticket = a
                    .open_signal_pair(id, ticket, &reply, NOW)
                    .unwrap()
                    .measure()
                    .unwrap();
            }
            let pending = acoustic(&a);
            assert_eq!(
                pending["rows"][0]["trial_coverage"][slot],
                trial("pending", "none", "unknown")
            );
            assert_eq!(pending["rows"][0]["pair_available"], slot > 1 && measured);
            a.finish_signal(id, ticket, Ok(&reply));
        }
        let expected = json!({"rows":[{
            "room_id":"living","index":1,"at_ms":12_000,"expires_at":a.rows[0].until/1000,
            "kind":"command","older":false,"channel_contrast":"unclassified",
            "rounding_contrast":"unclassified",
            "pair_available":measured,"trial_coverage":[
                trial("unavailable","sustained","four"),
                trial("done","brief","rail"),
                trial("done","quiet","below_four"),
                trial("done","levels","four")
            ]
        }]});
        assert_eq!(acoustic(&a), expected);
        let mut labeled = expected.clone();
        labeled["rows"][0]["command_origin"] = json!("direct");
        assert_eq!(a.acoustic_page(0, "living", 0, NOW, true), Some(labeled));
        let ordinary = a
            .private_page(0, "living", 0, NOW, Detail::SignalBands)
            .unwrap();
        assert_eq!(
            ordinary["rows"][0]["signal_trials"]["other_neutral"]
                .get("paired_windows")
                .is_some(),
            measured
        );
        a.rows[0].duration_ms -= 80;
        assert_eq!(acoustic(&a)["rows"][0]["pair_available"], false);
        assert!(
            a.page(0, "living", 0, NOW).unwrap()["rows"][0]["signal_trials"]["other_neutral"]
                .get("paired_windows")
                .is_none()
        );
    }
}

#[test]
fn brief_requires_no_strong_minimum_and_uses_consecutive_not_total() {
    for (positive, strong, longest, signal) in [
        (1, 0, 0, "brief"),
        (3, 3, 2, "brief"),
        (3, 3, 3, "sustained"),
    ] {
        let mut a = Archive::new().unwrap();
        insert(&mut a, &pair(1, 0, 4).0);
        let (id, mut ticket, mut request) = take(&mut a);
        assert!(ticket.prepare(&mut request));
        a.finish_signal(
            id,
            ticket,
            Ok(&voiced("Control", positive, strong, longest)),
        );
        assert_eq!(
            acoustic(&a)["rows"][0]["trial_coverage"][0],
            trial("done", signal, "four")
        );
    }
}

#[tokio::test(start_paused = true)]
async fn missing_replays_and_levels_never_become_silence_or_open_any_seal() {
    let (mut a, u, _, _) = requested();
    a.annotate(0, &u, "Texto sintético", false);
    assert!(a.rows[0].heard.is_some());
    let (id, t, _) = take(&mut a);
    // Without ticket.prepare the reply supplies a detector but no levels.
    a.finish_signal(id, t, Ok(&with_replay("Control", 1)));
    let (_, mut t, mut request) = take(&mut a);
    assert!(t.prepare(&mut request));
    a.finish_signal(id, t, Ok(&result("Control")));
    let (_, t, _) = take(&mut a);
    a.finish_signal(id, t, Err(Failure::Timeout));
    let page = acoustic(&a);
    assert_eq!(
        page["rows"][0]["trial_coverage"],
        json!([
            trial("done", "detector", "unknown"),
            trial("absent", "none", "unknown"),
            trial("done", "none", "unknown"),
            trial("unavailable", "none", "unknown")
        ])
    );
    let stats = (a.unreadable, a.used, a.rows.len());
    // A fresh key cannot authenticate the sealed row or its successful trials.
    a.cipher = Cipher::new().unwrap();
    assert_eq!(acoustic(&a), page);
    assert_eq!((a.unreadable, a.used, a.rows.len()), stats);
    assert!(a.visible(&page));
    assert_eq!(a.page(0, "living", 0, NOW).unwrap(), json!({"rows":[]}));
    assert_eq!(a.unreadable, 1);
    assert!(!a.visible(&page));
}

#[test]
fn only_incomplete_can_keep_pending_trials_without_channel_metadata() {
    let pending = trial("pending", "none", "unknown");
    let absent = trial("absent", "none", "unknown");
    let mut a = Archive::new().unwrap();
    assert!(a.insert_incomplete(0, 1_000, &dropped::meta(1), &dropped::bytes(), NOW));
    let row = &acoustic(&a)["rows"][0];
    assert_eq!(row["kind"], "incomplete");
    assert_eq!(row["channel_contrast"], "missing");
    assert_eq!(row["rounding_contrast"], "missing");
    assert_eq!(
        row["trial_coverage"],
        json!([pending, absent, pending, pending])
    );
    assert_eq!(row["pair_available"], false);
    for (kind, label) in [
        (K::Command, "command"),
        (K::MultiRateWake, "command"),
        (K::Ambient, "conversation"),
        (K::RecoveredCommand, "recovered"),
        (K::FollowUp, "follow_up"),
    ] {
        for channels in [true, false] {
            let mut a = Archive::new().unwrap();
            let mut u = paired(1, kind);
            if !channels {
                u.channels = None;
            }
            if kind == K::FollowUp {
                u.follow_up_of = "parent".into();
            }
            insert(&mut a, &u);
            let row = &acoustic(&a)["rows"][0];
            assert_eq!(row["kind"], label);
            assert_eq!(
                row["channel_contrast"],
                if channels { "equal" } else { "missing" }
            );
            assert_eq!(
                row["rounding_contrast"],
                if channels { "indeterminate" } else { "missing" }
            );
            let own = if channels { &pending } else { &absent };
            assert_eq!(row["trial_coverage"], json!([own, absent, own, own]));
            assert_eq!(row["pair_available"], false);
            if channels && matches!(kind, K::FollowUp | K::RecoveredCommand) {
                a.rows[0].origin = "direct";
                assert!(a.acoustic_page(0, "living", 0, NOW, false).is_none());
            }
            a.forget(&u.utterance_id);
            assert_eq!(acoustic(&a), json!({"rows":[]}));
        }
    }
}

#[test]
fn a_malformed_last_row_invalidates_the_page() {
    let (mut a, _, other, id) = requested();
    assert!(a.attach_other(0, id, &other, NOW));
    assert!(a.insert(0, 1_000, &clip(2, 12_000, K::Command), NOW, None));
    assert_eq!(acoustic(&a)["rows"].as_array().unwrap().len(), 2);
    a.rows[0].kind = Source::Published(K::RecoveredCommand);
    a.rows[0].origin = "recovered";
    assert!(a.acoustic_page(0, "living", 0, NOW, false).is_none());
    a.rows[0].kind = Source::Published(K::Command);
    a.rows[0].origin = "direct";
    a.rows[0].channels = None;
    assert!(a.acoustic_page(0, "living", 0, NOW, false).is_none());
}

#[tokio::test(start_paused = true)]
async fn acoustic_cursor_room_and_both_clocks_match_the_full_private_page() {
    let mut a = Archive::new().unwrap();
    for i in 1..=29 {
        let u = clip(i, 10_000 + i, K::Command);
        assert!(a.insert(usize::from(i == 26), 1_000, &u, NOW, None));
    }
    // Only 1..=25 remain in this room and time interval.
    a.rows[28].at = NOW + 1;
    a.rows[27].deadline = Instant::now() + Duration::from_secs(5);
    a.rows[26].until = NOW + 5_000;
    a.rows[24].until = NOW + 5_001;
    a.rows[23].deadline = Instant::now() + Duration::from_millis(5_001);
    for (before, expected) in [
        (0, (2..=25).rev().collect::<Vec<u64>>()),
        (2, vec![1]),
        (1, vec![]),
    ] {
        let doc = a.acoustic_page(0, "living", before, NOW, false).unwrap();
        let ordinary = a
            .private_page(0, "living", before, NOW, Detail::SignalBands)
            .unwrap();
        let rows = doc["rows"].as_array().unwrap();
        assert_eq!(rows.len(), expected.len());
        assert_eq!(ordinary["rows"].as_array().unwrap().len(), expected.len());
        for (i, index) in expected.into_iter().enumerate() {
            let row = &rows[i];
            let full = &ordinary["rows"][i];
            assert_eq!(row["index"], index);
            assert_eq!(row["older"], index == 2);
            if index >= 24 {
                assert_eq!(row["expires_at"], 19);
            }
            for key in ["room_id", "index", "kind", "older", "at_ms", "expires_at"] {
                assert_eq!(row[key], full[key]);
            }
            for key in [
                "channel_contrast",
                "rounding_contrast",
                "trial_coverage",
                "pair_available",
            ] {
                assert!(full.get(key).is_none());
            }
        }
    }
    assert_eq!(a.rows.len(), 29);
    tokio::time::advance(Duration::from_millis(1)).await;
    assert_eq!(acoustic(&a)["rows"][0]["index"], 25);
    assert_eq!(acoustic(&a)["rows"][1]["index"], 23);
    let current = acoustic(&a);
    assert_eq!(
        a.acoustic_page(0, "living", 0, u64::MAX, false).unwrap(),
        json!({"rows":[]})
    );
    assert_eq!(a.rows.len(), 29);
    assert!(a.purge(u64::MAX));
    assert!(!a.visible(&current));
    assert_eq!(acoustic(&a), json!({"rows":[]}));
    assert_eq!(a.used, 0);
}
