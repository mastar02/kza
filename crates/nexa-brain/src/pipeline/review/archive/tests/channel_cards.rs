//! Paired measurements leave the archive only inside their own authorized row.
#![allow(clippy::unwrap_used)]

use super::*;
use nexa_proto::v1::ChannelComparison;

fn wire() -> Value {
    let mut fixture: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateReviewWire.json"
    )))
    .unwrap();
    fixture["channels"]["levels_dbfs"] = fixture["levels_dbfs"].take();
    fixture
}

fn input(id: u64) -> AudioUtterance {
    let mut u = clip(id, 10_000 + id, K::Command);
    u.channels = Some(ChannelComparison {
        live_channel: Some(1),
        voice_frames: 12,
        background_frames: 8,
        energy: vec![28_880_001_000, 15_200_000_500],
        voice_energy: vec![28_800_000_000, 7_200_000_000],
        background_energy: vec![80_000_000, 8_000_000_000],
        clipped_samples: vec![2, 1],
        zero_frames: vec![0, 1],
    });
    u
}

#[test]
fn shared_projection_and_causes_stay_local_to_one_clip() {
    use Failure::*;
    let wire = wire();
    assert_eq!(
        json!([
            Empty,
            Quality,
            Timeout,
            Interrupted,
            Busy,
            Operation,
            Storage
        ]),
        wire["failures"]
    );
    let mut a = Archive::new().unwrap();
    let u = input(1);
    assert!(a.insert(0, 2_000, &u, 12_000, None));
    assert!(a.insert(1, 2_000, &clip(2, 11_000, K::Command), 12_000, None));
    let page = a.page(0, "fixture", 0, 13_000).unwrap();
    let row = &page["rows"][0];
    assert_eq!(row["channels"], wire["channels"]);
    assert!(row["admitted"].is_null());
    assert!(row["channels"].to_string().len() <= 256);
    let other = a.page(1, "fixture", 0, 13_000).unwrap();
    assert!(other["rows"][0].get("channels").is_none());
    assert!(a.visible(&page));
    a.forget(&u.utterance_id);
    assert!(!a.visible(&page));
    assert!(a.visible(&other));
    assert!(
        a.page(0, "fixture", 0, 13_000).unwrap()["rows"]
            .as_array()
            .unwrap()
            .is_empty()
    );
}

#[test]
fn missing_energy_is_not_zero_db_and_zero_db_is_not_missing() {
    for both in [false, true] {
        let mut a = Archive::new().unwrap();
        let mut u = input(1);
        let m = u.channels.as_mut().unwrap();
        m.live_channel = Some(0);
        m.voice_frames = 12;
        m.background_frames = if both { 13 } else { 0 };
        m.clipped_samples = vec![0; 2];
        m.zero_frames = vec![0, 25];
        m.energy = vec![25, 0];
        m.voice_energy = vec![12, 0];
        m.background_energy = vec![u64::from(m.background_frames), 0];
        assert!(a.insert(0, 2_000, &u, 12_000, None));
        let page = a.page(0, "fixture", 0, 13_000).unwrap();
        let channels = &page["rows"][0]["channels"];
        assert_eq!(channels["live_channel"], 0);
        assert_eq!(
            channels["power_ratio_db"],
            json!([both.then_some(0.0), null])
        );
        assert_eq!(channels["levels_dbfs"]["voice"], json!([-121.4, null]));
        assert_eq!(
            channels["levels_dbfs"]["background"],
            json!([both.then_some(-121.4), null])
        );
    }
}

#[test]
fn longest_clip_supports_full_scale_and_one_unit_of_background_energy() {
    let max = 1280 * (1_u64 << 30);
    for (voice, floor, db) in [(1, 149, 143.1), (149, 1, -143.1)] {
        let mut u = input(1);
        u.pcm_f32le.resize(MAX_PCM_BYTES, 0);
        let m = u.channels.as_mut().unwrap();
        m.voice_frames = voice;
        m.background_frames = floor;
        m.voice_energy = vec![if voice == 1 { max } else { 1 }, 0];
        m.background_energy = vec![if floor == 1 { max } else { 1 }, 0];
        m.energy = vec![max + 1, 0];
        m.clipped_samples = vec![1280, 0];
        m.zero_frames = vec![148, 150];
        let card = channels::Paired::validated(&u).unwrap().card();
        assert_eq!(card["power_ratio_db"], json!([db, null]));
        let levels = &card["levels_dbfs"];
        assert_eq!(
            levels["voice"],
            json!([if voice == 1 { 0.0 } else { -143.1 }, null])
        );
        assert_eq!(
            levels["background"],
            json!([if floor == 1 { 0.0 } else { -143.1 }, null])
        );
    }
}

#[test]
fn channel_levels_dbfs_distinguish_gain_from_contrast() {
    let mut u = input(1);
    let meta = u.channels.as_mut().unwrap();
    // Same 2:1 RMS contrast on both channels, 4:1 absolute levels.
    // input() supplies one entirely silent frame on the second channel.
    assert_eq!(meta.zero_frames, [0, 1]);
    meta.voice_energy = [4096_u64, 1024].map(|x| x * x * 1280 * 12).into();
    meta.background_energy = [2048_u64, 512].map(|x| x * x * 1280 * 8).into();
    meta.energy = (0..2)
        .map(|i| meta.voice_energy[i] + meta.background_energy[i] + 5)
        .collect();
    meta.clipped_samples = vec![0; 2];
    let card = channels::Paired::validated(&u).unwrap().card();
    assert_eq!(card["power_ratio_db"], json!([6.0, 6.0]));
    assert_eq!(
        card["levels_dbfs"],
        json!({
            "voice": [-18.1, -30.1],
            "background": [-24.1, -36.1]
        })
    );
}

#[test]
fn impossible_input_disables_only_the_pair() {
    for case in 0..4 {
        let mut a = Archive::new().unwrap();
        let mut u = input(1);
        let m = u.channels.as_mut().unwrap();
        match case {
            0 => {
                // Every voice frame on channel 0 is zero, yet no zeros were counted.
                m.energy[0] -= m.voice_energy[0];
                m.voice_energy[0] = 0;
                m.clipped_samples[0] = 0;
            }
            1 => m.zero_frames[0] = 24, // Energy in three classes requires three nonzero frames.
            2 => {
                // Full-scale samples cannot all be below the clipping threshold.
                m.energy[0] = 25 * 1280 * (1_u64 << 30);
                m.voice_energy[0] = 12 * 1280 * (1_u64 << 30);
                m.background_energy[0] = 8 * 1280 * (1_u64 << 30);
                m.clipped_samples[0] = 0;
            }
            _ => m.live_channel = None,
        }
        assert!(a.insert(0, 2_000, &u, 12_000, None));
        a.annotate(0, &u, "lectura", false);
        let page = a.page(0, "fixture", 0, 13_000).unwrap();
        assert!(page["rows"][0].get("channels").is_none());
        assert_eq!(page["rows"][0]["text"], "lectura");
    }
}

#[test]
fn running_reads_never_publish_the_temporary_storage_failure() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert(0, 2_000, &input(1), 12_000, None));
    let (id, _) = a.next("es").unwrap();
    let doc = a.page(0, "fixture", 0, 13_000).unwrap();
    assert_eq!(doc["rows"][0]["check"], "pending");
    assert!(doc["rows"][0]["evaluation"].get("second_failure").is_none());
    a.finish(id, Ok(&response("segunda")));
    assert_eq!(a.comparison(22_000).unwrap().0, id);
    let doc = a.page(0, "fixture", 0, 13_000).unwrap();
    let eval = &doc["rows"][0]["evaluation"];
    assert_eq!(eval["status"], "pending");
    assert!(eval.get("third_failure").is_none());
    let empty = Ok(Ok(TranscribeResponse {
        model_id: comparison::MODEL.into(),
        compression_ratio: 0.0,
        ..response("")
    }));
    a.finish_comparison(id, classify(&empty));
    let doc = a.page(0, "fixture", 0, 13_000).unwrap();
    assert_eq!(doc["rows"][0]["evaluation"]["third_failure"], "empty");
}

#[test]
fn full_page_stays_below_two_mib_even_with_six_byte_json_escapes() {
    use crate::pipeline::review::Purpose;

    let mut a = Archive::new().unwrap();
    let text = "\u{1}".repeat(MAX_TEXT);
    // Trial output forbids control characters. Quotes require two bytes.
    let trial = TranscribeResponse {
        model_id: "whisper-v3-turbo".into(),
        wake_replay: Some(nexa_proto::v1::WakeReplay {
            trial_voice: None,
            // Unsolicited on a signal view, never the original CPU result.
            spanish_pair: None,
            literal_probe: Some(nexa_proto::v1::LiteralProbe {
                recipe: "char-es-wn9-v1".into(),
                samples: Some(32_000),
                label: Some(1),
                band: Some(1),
            }),
            rates: None,
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.333_333_34),
            probe_peak: Some(0.9),
            primary_frame: 24,
            probe_frame: 35,
        }),
        ..response(&"\"".repeat(512))
    };
    let third = TranscribeResponse {
        text: text.clone(),
        ..super::wake_rates::literal_answer(32_000)
    };
    for n in 1..=(MAX_PAGE + 1) {
        let mut u = input(n as u64);
        u.pcm_f32le = 0.0625_f32.to_le_bytes().repeat(32_000);
        assert!(a.insert(0, 2_000, &u, 12_000, None));
        a.annotate(0, &u, &text, false);
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Ok(&response(&text)));
        assert_eq!(a.comparison(22_000).unwrap().0, id);
        a.finish_comparison(id, Ok(&third));
        for _ in 0..3 {
            let mut work = a.next_signal(13_000, a.rows[0].deadline).unwrap();
            let Purpose::Signal(mut ticket) = work.purpose else {
                panic!("missing signal trial");
            };
            assert!(ticket.prepare(&mut work.input));
            assert!(!work.input.include_literal_probe);
            assert_eq!(id, work.id);
            a.finish_signal(id, ticket, Ok(&trial));
        }
    }
    let room = "x".repeat(128);
    let mut page = a
        .private_page(0, &room, 0, 13_000, Detail::LiteralProbe)
        .unwrap();
    Archive::preview(&mut page, &room).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), MAX_PAGE);
    assert!(rows.iter().all(|r| r["channels"] == wire()["channels"]));
    assert!(
        rows.iter()
            .all(|r| r["evaluation"]["literal_probe"] == json!({"label":4,"band":3}))
    );
    assert!(rows.iter().all(|r| {
        ["neutral", "peak", "hp100"].iter().all(|key| {
            r["signal_trials"][key]["text"] == trial.text
                && r["signal_trials"][key]["replay"]["probe_ms"] == 2800
                && r["signal_trials"][key]["levels"]["samples"] == 32_000
        })
    }));
    assert_eq!(rows[MAX_PAGE - 1]["older"], true);
    let encoded = page.to_string();
    assert_eq!(encoded.matches("literal_probe").count(), MAX_PAGE);
    assert!((MAX_PAGE * 3 * MAX_TEXT * 6..2 * 1024 * 1024).contains(&encoded.len()));
    assert!(a.purge(100_000_000));
    assert!(!a.visible(&page));
}
