//! SB1. Synthetic input only. No VAD is needed for this measurement.
use super::super::{incomplete as dropped, signal_trials::paired};
use super::*;

fn read(a: &mut Archive, detail: Detail) -> Value {
    let mut p = a.private_page(0, "living", 0, NOW, detail).unwrap();
    Archive::preview(&mut p, "living").unwrap();
    p
}

#[tokio::test(start_paused = true)]
async fn signal_bands_bind_to_the_rendered_variant_and_are_never_legacy_fields() {
    for kind in [
        Some(K::Command),
        Some(K::MultiRateWake),
        Some(K::Ambient),
        None,
    ] {
        let mut a = Archive::new().unwrap();
        if let Some(kind) = kind {
            insert(&mut a, &paired(1, kind));
        } else {
            assert!(a.insert_incomplete(0, 1_000, &dropped::meta(1), &dropped::bytes(), NOW));
            let (id, _) = a.next("es").unwrap();
            a.finish(id, Ok(&response("Control sintético")));
            let (id, _) = a.comparison(NOW).unwrap();
            a.finish_comparison(id, Err(Failure::Quality));
        }
        let before = (a.used, a.rows[0].until, a.rows[0].deadline);
        for _ in 0..3 {
            let (id, mut t, mut input) = take(&mut a);
            assert!(t.prepare(&mut input));
            a.finish_signal(id, t, Ok(&with_replay("Control sintético", 1)));
        }
        let old = read(&mut a, Detail::VoiceBounds);
        let mut full = read(&mut a, Detail::SignalBands);
        assert_eq!((a.used, a.rows[0].until, a.rows[0].deadline), before);
        for name in ["neutral", "peak", "hp100"] {
            let card = &mut full["rows"][0]["signal_trials"][name];
            assert!(card.get("trial_voice").is_none());
            let levels = card["levels"].as_object_mut().unwrap();
            let bands = levels.remove("bands");
            if name != "hp100" {
                assert_eq!(bands, Some(json!([100, 0, 0, 0])));
            } else if levels["peak_abs"] == 0 {
                assert!(bands.is_none());
            } else {
                assert_ne!(bands.unwrap(), json!([100, 0, 0, 0]));
            }
        }
        assert_eq!(old, full);
        assert!(!old.to_string().contains("bands"));
        assert!(!page(&mut a).to_string().contains("bands"));
    }
}

#[test]
fn signal_bands_distinguish_opposite_channels_with_identical_absolute_levels() {
    let mut a = Archive::new().unwrap();
    let u = paired(1, K::Command);
    insert(&mut a, &u);
    let request = a.other_request(0, &u, NOW).unwrap();
    let other = [2048_i16, -2048_i16]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect::<Vec<_>>()
        .repeat(16_000);
    assert!(a.attach_other(0, request.index, &other, NOW));
    for i in 0..2 {
        let (id, mut t, mut input) = take(&mut a);
        assert!(t.prepare(&mut input));
        if i == 0 {
            assert_eq!(input.pcm_f32le, u.pcm_f32le);
        } else {
            assert_eq!(
                input.pcm_f32le,
                signal_dsp::expand_s16(&other).unwrap().as_slice()
            );
        }
        a.finish_signal(id, t, Ok(&with_replay("Control sintético", 1)));
    }
    let full = read(&mut a, Detail::SignalBands);
    let card = &full["rows"][0]["signal_trials"];
    assert_eq!(card["neutral"]["levels"]["bands"], json!([100, 0, 0, 0]));
    assert_eq!(
        card["other_neutral"]["levels"]["bands"],
        json!([0, 0, 0, 100])
    );
}

#[test]
fn signal_bands_require_both_a_valid_replay_and_nonzero_levels() {
    for silent in [false, true] {
        let mut a = Archive::new().unwrap();
        let mut u = paired(1, K::Command);
        if silent {
            u.pcm_f32le.fill(0);
            let channels = u.channels.as_mut().unwrap();
            channels.energy[0] = 0;
            channels.voice_energy[0] = 0;
            channels.background_energy[0] = 0;
            channels.zero_frames[0] = 25;
        }
        insert(&mut a, &u);
        let (id, mut t, mut input) = take(&mut a);
        assert!(t.prepare(&mut input));
        let reply = if silent {
            with_replay("Control sintético", 1)
        } else {
            result("Control sintético")
        };
        a.finish_signal(id, t, Ok(&reply));
        let full = read(&mut a, Detail::SignalBands);
        let card = &full["rows"][0]["signal_trials"]["neutral"];
        assert_eq!(card["status"], "done");
        assert_eq!(card.get("levels").is_some(), silent);
        assert!(!full.to_string().contains("bands"));
    }
}
