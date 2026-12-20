//! PX3 uses final, stored origin. A trigger log cannot reconstruct this label.
use super::*;

fn projected(a: &Archive) -> Option<Value> {
    a.acoustic_page(0, "living", 0, NOW, true)
}

#[tokio::test(start_paused = true)]
async fn command_origin_keeps_both_channel_orientations_without_opening_audio_or_text() {
    let power = |n: u64| (FRAME as u64) * n * n;
    for (live, sign) in [(0, "live"), (1, "other")] {
        let mut a = Archive::new().unwrap();
        let (mut u, _) = pair(1, live, 2);
        u.channels = Some(totals(
            live as u32,
            1,
            [power(512); 2],
            [power(16), power(32)],
        ));
        let frame = |s: i16| (f32::from(s) / 32768.).to_le_bytes().repeat(FRAME);
        u.pcm_f32le = [frame(512), frame([16, 32][live])].concat();
        u.leading_speech_cut = true;
        assert!(a.insert(0, 1_000, &u, NOW, None));
        a.annotate(0, &u, "Control sintético", false);
        assert!(a.other_request(0, &u, NOW).is_none());
        assert!(a.rows[0].heard.is_some());
        let stats = (a.unreadable, a.used, a.rows.len());
        let mut expected = acoustic(&a);
        expected["rows"][0]["command_origin"] = json!("cut");
        assert_eq!(expected["rows"][0]["rounding_contrast"], sign);
        assert_eq!(expected["rows"][0]["channel_contrast"], sign);
        // Even a key that cannot open these seals must yield the same
        // projection. The projection has no reason to authenticate text.
        a.cipher = Cipher::new().unwrap();
        assert_eq!(projected(&a).unwrap(), expected);
        assert_eq!((a.unreadable, a.used, a.rows.len()), stats);
    }
}

#[test]
fn command_origin_checks_every_kind_including_the_last_row() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert_incomplete(0, 1_000, &dropped::meta(1), &dropped::bytes(), NOW));
    assert!(a.insert(0, 1_000, &paired(2, K::Ambient), NOW, Some(speech(&[]))));
    let page = projected(&a).unwrap();
    assert_eq!(page["rows"][0]["kind"], "conversation");
    assert_eq!(page["rows"][1]["kind"], "incomplete");
    for row in page["rows"].as_array().unwrap() {
        assert_eq!(row["command_origin"], "not_command");
    }
    for (kind, invalid) in [
        (Source::Incomplete { vad_voice_ms: 240 }, "ambient"),
        (Source::Published(K::Command), "secondary"),
        (Source::Published(K::Command), "unknown"),
        (Source::Published(K::MultiRateWake), "cut"),
        (Source::Published(K::MultiRateWake), "direct"),
        (Source::Published(K::FollowUp), "direct"),
        (Source::Published(K::RecoveredCommand), "ambiguous"),
        (Source::Published(K::Ambient), "secondary"),
    ] {
        a.rows[0].kind = kind;
        a.rows[0].origin = invalid;
        assert!(projected(&a).is_none(), "{invalid}");
    }
}

#[test]
fn command_origin_forbids_even_pending_other_audio_for_a_cut_or_secondary() {
    for (kind, origin) in [(K::Command, "cut"), (K::MultiRateWake, "secondary")] {
        let (mut a, _, other, index) = requested();
        assert_eq!(
            projected(&a).unwrap()["rows"][0]["command_origin"],
            "direct"
        );
        a.rows[0].kind = Source::Published(kind);
        a.rows[0].origin = origin;
        assert!(projected(&a).is_none());
        a.rows[0].kind = Source::Published(K::Command);
        a.rows[0].origin = "ambiguous";
        assert!(a.attach_other(0, index, &other, NOW));
        let page = projected(&a).unwrap();
        assert_eq!(page["rows"][0]["command_origin"], "ambiguous");
        assert_eq!(
            page["rows"][0]["trial_coverage"][1]["trial_state"],
            "pending"
        );
        a.rows[0].kind = Source::Published(kind);
        a.rows[0].origin = origin;
        assert!(projected(&a).is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn read_coverage_takes_stored_states_even_without_an_openable_transcript() {
    let mut a = Archive::new().unwrap();
    assert!(a.insert_incomplete(0, 1_000, &dropped::meta(1), &dropped::bytes(), NOW));
    assert!(a.insert(0, 1_000, &paired(2, K::Ambient), NOW, Some(speech(&[]))));
    let project = |a: &Archive| a.read_coverage_page(0, "living", 0, NOW);
    let expected = |a: &Archive, value: &str| {
        let mut page = projected(a).unwrap();
        assert_eq!(page["rows"].as_array().unwrap().len(), 2);
        for row in page["rows"].as_array_mut().unwrap() {
            row["read_coverage"] = json!({"second": value, "third": value});
        }
        page
    };
    assert_eq!(project(&a).unwrap(), expected(&a, "pending"));
    let mut reply = response("Control sintético");
    for _ in 0..2 {
        let (id, _) = a.next("es").unwrap();
        a.finish(id, Ok(&reply));
    }
    reply.model_id = comparison::MODEL.into();
    for _ in 0..2 {
        let (id, _) = a.comparison(20_000).unwrap();
        a.finish_comparison(id, Ok(&reply));
    }
    assert!(
        a.rows
            .iter()
            .all(|r| r.alternative.is_some() && r.comparison.result.is_some())
    );
    let done = expected(&a, "done");
    let stats = (a.unreadable, a.used, a.rows.len());
    a.cipher = Cipher::new().unwrap();
    assert_eq!(project(&a).unwrap(), done);
    assert_eq!((a.unreadable, a.used, a.rows.len()), stats);

    // An inconsistent origin invalidates the whole page, even at the last row.
    a.rows[0].origin = "ambient";
    assert!(project(&a).is_none());
}
