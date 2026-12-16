//! AC6 uses only the signal ticket which produced the AC4 counters.
use super::super::{incomplete as dropped, signal_trials::paired};
use super::*;
use nexa_proto::v1::{TrialVoice, TrialVoiceBounds};

fn reply(frames: u32, at: u32) -> TranscribeResponse {
    let mut r = with_replay("Control sintético", 1);
    r.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
        recipe: "silero80-v1".into(),
        frames: Some(frames),
        voiced: Some(1),
        strong: Some(0),
        longest: Some(0),
        bounds: Some(TrialVoiceBounds {
            first: Some(at),
            last: Some(at),
            first_strong: Some(0),
            last_strong: Some(0),
        }),
    });
    r
}

fn private(a: &mut Archive, detail: Detail) -> Value {
    let mut p = a.private_page(0, "living", 0, NOW, detail).unwrap();
    Archive::preview(&mut p, "living").unwrap();
    p
}

#[tokio::test(start_paused = true)]
async fn bounds_follow_their_own_variant_and_only_extend_the_ac4_projection() {
    for kind in [
        Some(K::Command),
        Some(K::MultiRateWake),
        Some(K::Ambient),
        None,
    ] {
        let mut a = Archive::new().unwrap();
        let frames = if let Some(kind) = kind {
            insert(&mut a, &paired(1, kind));
            25
        } else {
            assert!(a.insert_incomplete(0, 1_000, &dropped::meta(1), &dropped::bytes(), NOW));
            let (id, _) = a.next("es").unwrap();
            a.finish(id, Ok(&response("Control sintético")));
            let (id, _) = a.comparison(NOW).unwrap();
            a.finish_comparison(id, Err(Failure::Quality));
            63 // The trailing 40 ms of a 5,080 ms rejection do not count.
        };
        let before = (a.used, a.rows[0].until, a.rows[0].deadline);
        for at in [1, 2, frames] {
            let (id, mut t, mut input) = take(&mut a);
            assert!(input.include_trial_voice && t.prepare(&mut input));
            assert_eq!(input.pcm_f32le.len() / (4 * FRAME), frames as usize);
            a.finish_signal(id, t, Ok(&reply(frames, at)));
        }
        assert!(a.next_work("es", NOW, a.rows[0].deadline).is_none());
        assert_eq!((a.used, a.rows[0].until, a.rows[0].deadline), before);
        let legacy = private(&mut a, Detail::TurnSignals);
        let mut measured = private(&mut a, Detail::VoiceBounds);
        let views = &mut measured["rows"][0]["signal_trials"];
        for (name, at) in [("neutral", 1), ("peak", 2), ("hp100", frames)] {
            let activity = &mut views[name]["trial_voice"];
            assert_eq!(activity["frames"], frames);
            assert_eq!(
                activity.as_object_mut().unwrap().remove("bounds"),
                Some(json!({"first":at,"last":at,"first_strong":0,"last_strong":0}))
            );
        }
        assert_eq!(measured, legacy);
        assert!(!page(&mut a).to_string().contains("trial_voice"));
    }
}

#[tokio::test(start_paused = true)]
async fn asymmetric_voice_bounds_survive_both_channel_tickets_and_the_json_projection() {
    let mut a = Archive::new().unwrap();
    let mut u = paired(1, K::Command);
    // Only frames 5..=17 clear the RMS floor. Both outer voice endpoints
    // must be weak, even though the two mocked VAD replies differ.
    let samples = (1..=25).flat_map(|n| {
        std::iter::repeat_n(if (5..=17).contains(&n) { 2048_i16 } else { 96 }, FRAME)
    });
    u.pcm_f32le = samples
        .clone()
        .flat_map(|v| (f32::from(v) / 32768.).to_le_bytes())
        .collect();
    let other: Vec<_> = samples.flat_map(|v| (-v).to_le_bytes()).collect();
    let channels = u.channels.as_mut().unwrap();
    let weak = 96_u64.pow(2) * 1280;
    let loud = 2048_u64.pow(2) * 1280;
    channels.voice_energy.fill(13 * loud + 2 * weak);
    channels.background_energy.fill(10 * weak);
    channels.energy.fill(13 * loud + 12 * weak);
    insert(&mut a, &u);
    let request = a.other_request(0, &u, NOW).unwrap();
    assert!(a.attach_other(0, request.index, &other, NOW));

    // Both readings have two outer voiced blocks and two strong runs of
    // lengths 2 and 1. Swapping endpoints or tickets must change the JSON.
    for (first, last, start, end) in [(2, 23, 5, 13), (3, 21, 7, 17)] {
        let (id, mut ticket, mut input) = take(&mut a);
        assert!(input.include_trial_voice && ticket.prepare(&mut input));
        let mut response = with_replay("Control sintético", 1);
        response.wake_replay.as_mut().unwrap().trial_voice = Some(TrialVoice {
            recipe: "silero80-v1".into(),
            frames: Some(25),
            voiced: Some(5),
            strong: Some(3),
            longest: Some(2),
            bounds: Some(TrialVoiceBounds {
                first: Some(first),
                last: Some(last),
                first_strong: Some(start),
                last_strong: Some(end),
            }),
        });
        a.finish_signal(id, ticket, Ok(&response));
    }
    let mut page = private(&mut a, Detail::VoiceBounds);
    let views = &mut page["rows"][0]["signal_trials"];
    for (profile, expected) in [
        (
            "neutral",
            json!({"first":2,"last":23,"first_strong":5,"last_strong":13}),
        ),
        (
            "other_neutral",
            json!({"first":3,"last":21,"first_strong":7,"last_strong":17}),
        ),
    ] {
        let activity = views[profile]["trial_voice"].as_object_mut().unwrap();
        assert_eq!(activity.remove("bounds"), Some(expected), "{profile}");
    }
    assert_eq!(page, private(&mut a, Detail::TurnSignals));
}

#[tokio::test(start_paused = true)]
async fn bounds_cannot_cross_an_interruption_a_wrong_model_or_a_bad_frame_count() {
    let mut a = Archive::new().unwrap();
    insert(&mut a, &paired(1, K::MultiRateWake));
    let (id, mut old, mut input) = take(&mut a);
    assert!(old.prepare(&mut input));
    a.finish_signal(id, old, Err(Failure::Interrupted));
    let (_, mut current, mut input) = take(&mut a);
    assert!(current.prepare(&mut input));
    a.finish_signal(id, old, Ok(&reply(25, 1)));
    assert!(a.signal_current(id, current, NOW));
    // The valid counters of the retry must survive its invalid bounds.
    a.finish_signal(id, current, Ok(&reply(25, 26)));
    a.finish_signal(id, old, Ok(&reply(25, 1)));
    let (_, mut peak, mut input) = take(&mut a);
    assert!(peak.prepare(&mut input));
    let mut wrong = reply(25, 1);
    wrong.model_id = "unrelated-model".into();
    a.finish_signal(id, peak, Ok(&wrong));
    let (_, mut hp, mut input) = take(&mut a);
    assert!(hp.prepare(&mut input));
    a.finish_signal(id, hp, Ok(&reply(24, 2)));
    let page = private(&mut a, Detail::VoiceBounds);
    let views = &page["rows"][0]["signal_trials"];
    assert_eq!(
        views["neutral"]["trial_voice"],
        json!({"frames":25,"voiced":1,"strong":0,"longest":0})
    );
    assert!(views["peak"].get("replay").is_none());
    assert!(views["peak"].get("trial_voice").is_none());
    assert_eq!(views["hp100"]["levels"]["samples"], 32_000);
    assert!(views["hp100"].get("trial_voice").is_none());
    assert_eq!(private(&mut a, Detail::TurnSignals), page);
}
