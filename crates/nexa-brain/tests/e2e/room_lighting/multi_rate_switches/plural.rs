//! VF148. One reviewed group can be addressed in either number. Its
//! membership cannot supply words missing from the other transcription.
use super::*;

const ONE: &str = "Nexa… apagame la luz del escritorio, por favor.";
const MANY: &str = "Nexa… apagame las luces del escritorio, por favor.";

#[tokio::test]
async fn vf148_each_number_reaches_both_leaves_but_a_mixed_pair_reaches_neither() -> Result {
    for (primary, wrong, agreeing) in [
        (ONE, MANY, "¡Nexa, apágame la luz del escritorio por favor!"),
        (
            MANY,
            ONE,
            "¡Nexa, apágame las luces del escritorio por favor!",
        ),
    ] {
        let (mut h, ha) = setup_fixture(Mode::PartiallyOff, true, 60, true).await?;
        let mut events = room_events(&mut h).await?;
        h.capture_clip(primary, multi_rate_clip(&h, "mixed", wrong))
            .await?;
        verify_turn(&mut events, "mixed", false).await?;
        assert!(h.tail.requests.lock().await.is_empty());
        assert!(h.spoken.try_recv().is_err());
        verify_posts(&ha, &[]).await?;
        verify_lamp(&mut h, true).await?;

        h.clock.advance(12);
        h.capture_clip(primary, multi_rate_clip(&h, "agreed", agreeing))
            .await?;
        verify_turn(&mut events, "agreed", true).await?;
        assert_eq!(
            receive(&mut h.spoken).await?,
            "Luz apagada en el escritorio."
        );
        h.playback().await?;
        assert_eq!(h.tail.requests.lock().await.len(), 1);
        verify_lamp(&mut h, false).await?;
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
        h.stop().await?;

        // One service call per reviewed member, including the already-off
        // leaf. Never expand to the room plan or post to the model.
        let posts = ha
            .received_requests()
            .await
            .ok_or("trace")?
            .into_iter()
            .filter(|r| r.method.as_str() == "POST")
            .collect::<Vec<_>>();
        assert_eq!(posts.len(), 2);
        for member in [LAMP, STEADY] {
            assert!(
                posts
                    .iter()
                    .any(|r| r.url.path() == "/api/services/light/turn_off"
                        && r.body_json::<Value>().ok() == Some(json!({"entity_id": member})))
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn vf148_a_subject_correction_or_question_never_confirms_a_plural_switch() -> Result {
    let (mut h, ha, mut events) = lit_fixture().await?;
    let before = h.tail.requests.lock().await.len();
    let vetoes = [
        "Nexa… ¿apagame las luces del escritorio, por favor?",
        "¿Nexa, ¿apagame las luces del escritorio, por favor?",
        "Nexa… ¿¿apagame las luces del escritorio, por favor?",
        "¿¿Nexa, apagame las luces del escritorio, por favor?",
        "Nexa… ella apaga las luces del escritorio, por favor.",
        "Nexa… apagame, no, prendeme las luces del escritorio, por favor.",
        "Nexa… apagame las luces del escritorio, digo, las del living.",
        "Nexa… apagame las luces del living, por favor.",
    ];
    // An alias may denote the same room. It still cannot corroborate
    // different words, nor can a legitimate request to read the state.
    let local = "Nexa, ¿están apagadas las luces del escritorio?";
    let foreign = "Nexa… ¿están apagadas las luces del living?";
    let crossed = vetoes
        .into_iter()
        .chain(["Nexa… apagame las luces del estudio, por favor.", local])
        .flat_map(|s| [(MANY, s), (s, MANY)]);
    let denied = crossed.chain(vetoes.map(|s| (s, s))).chain([
        (foreign, foreign),
        (foreign, local),
        (local, foreign),
    ]);
    for (i, (a, b)) in denied.enumerate() {
        let id = format!("plural-{i}");
        h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
        verify_turn(&mut events, &id, false).await?;
    }
    verify_lamp(&mut h, true).await?;
    assert_eq!(h.tail.requests.lock().await.len(), before);
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    h.stop().await?;
    verify_posts(&ha, &["turn_on"]).await
}

#[tokio::test]
async fn vf148_a_pause_keeps_verified_plural_state_questions_read_only() -> Result {
    const SCOPED: &str = "¿Cómo están las luces del escritorio?";
    const POLAR: &str = "¿Están apagadas las luces del escritorio?";
    for (i, question) in [
        "¿Cómo están las luces?",
        POLAR,
        "¿Están prendidas las luces del escritorio?",
        "¿Las luces del escritorio están apagadas?",
        SCOPED,
    ]
    .into_iter()
    .enumerate()
    {
        let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
        let mut events = room_events(&mut h).await?;
        let plain = format!("Nexa, {question}");
        let marked = format!("Nexa… {question}");
        verify_lamp(&mut h, false).await?;
        let mut pairs = vec![
            ("plain", &plain, &plain, 0.73),
            ("both", &marked, &marked, 0.73),
            ("shadow", &plain, &marked, 0.73),
            ("primary", &marked, &plain, 0.73),
        ];
        if matches!(question, SCOPED | POLAR) {
            pairs.extend([
                ("plain-floor", &plain, &plain, 0.60),
                ("plain-above", &plain, &plain, 0.60_f32.next_up()),
                ("floor", &marked, &marked, 0.60),
                ("above", &marked, &marked, 0.60_f32.next_up()),
            ]);
        }
        for (side, primary, shadow, wake) in pairs {
            h.clock.advance(12);
            let id = format!("plural-read-{i}-{side}");
            let mut clip = multi_rate_clip(&h, &id, shadow);
            clip.wake_score = wake;
            h.capture_clip(primary, clip).await?;
            status_answer(&mut h, &mut events, &id).await?;
        }
        finish_read_only(h, ha).await?;
    }
    Ok(())
}

async fn status_answer(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
) -> Result {
    let turn: Value = serde_json::from_str(&event(events, Event::Turn, id).await?.payload_json)?;
    assert_eq!(turn["kind"], Kind::MultiRateWake.as_str_name(), "{id}");
    assert_eq!(turn["admitted"], true, "{id}");
    assert_eq!(turn["reason"], "verified_multi_rate_query", "{id}");
    assert_eq!(turn["multi_rate_gate"], "matched", "{id}");
    assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{id}");
    assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
    assert_eq!(receive(&mut h.spoken).await?, "La luz está apagada.");
    h.playback().await?;
    Ok(())
}

async fn finish_read_only(mut h: Harness, ha: MockServer) -> Result {
    assert!(h.played.try_recv().is_err());
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
    verify_lamp(&mut h, false).await?;
    h.stop().await?;
    // An answer can reuse the initial catalog. Never require an extra GET.
    let requests = ha.received_requests().await.ok_or("trace")?;
    assert!(!requests.is_empty() && requests.iter().all(|r| r.method.as_str() == "GET"));
    Ok(())
}

#[tokio::test]
async fn vf157_only_the_direct_polar_read_can_use_an_unmarked_verifier() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    let mut events = room_events(&mut h).await?;
    let direct = "Nexa, ¿Están apagadas las luces del escritorio?";
    let outer = "¿Nexa, están apagadas las luces del escritorio?";
    let unmarked = "Nexa, están apagadas las luces del escritorio";
    // Without a paused vocative the existing read-only path requires
    // explicit marks on the primary only. Swapping the readers matters.
    h.capture_clip(direct, multi_rate_clip(&h, "direct", unmarked))
        .await?;
    status_answer(&mut h, &mut events, "direct").await?;
    for (id, a, b) in [
        ("reversed", unmarked, direct),
        ("outer", outer, unmarked),
        ("verifier", unmarked, outer),
        ("neither", unmarked, unmarked),
    ] {
        h.clock.advance(12);
        h.capture_clip(a, multi_rate_clip(&h, id, b)).await?;
        verify_turn(&mut events, id, false).await?;
    }
    finish_read_only(h, ha).await
}

// VF149. A paused yes/no question requires both marks on each reading.
// Keep at least one paused name in every pair, including swapped readings.
#[tokio::test]
async fn vf149_a_paused_state_question_cannot_borrow_marks_or_its_meaning() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    let mut events = room_events(&mut h).await?;
    verify_lamp(&mut h, false).await?;
    let ask = "Nexa… ¿Están apagadas las luces del escritorio?";
    let open = "Nexa… ¿Cómo están las luces del escritorio?";
    let foreign = "Nexa… ¿Cómo están las luces del living?";
    let no_open = "Nexa… Están apagadas las luces del escritorio?";
    let no_close = "Nexa… ¿Están apagadas las luces del escritorio";
    let inverted = "Nexa… ?Están apagadas las luces del escritorio¿";
    let quoted = "Nexa… «¿Están apagadas las luces del escritorio?»";
    let ambiguous = "Nexa… ¿Cómo están las luces del escritorio o del living?";
    let conflicts = [
        "Nexa, Están apagadas las luces del escritorio?",
        "Nexa, ¿Están apagadas las luces del escritorio",
        "Nexa… Están apagadas las luces del escritorio.",
        inverted,
        quoted,
        "Nexa… ¿Está apagada la luz del escritorio?",
        "Nexa… ¿Están prendidas las luces del escritorio?",
        "Nexa… apagá las luces del escritorio.",
    ];
    let crossed = conflicts.into_iter().map(|s| (ask, s)).chain([
        ("Nexa, ¿Están apagadas las luces del escritorio?", no_open),
        (no_open, no_close),
        (open, foreign),
        (open, ambiguous),
    ]);
    // Agreement on malformed wording or an unresolved room is not enough.
    let invalid = [foreign, ambiguous, no_open, no_close, inverted, quoted];
    let outer = "¿Nexa, están apagadas las luces del escritorio?";
    let opposite = "¿Nexa, están prendidas las luces del escritorio?";
    let malformed = [
        "Nexa, están apagadas las luces del escritorio?",
        "¿Nexa, están apagadas las luces del escritorio",
        "¡Nexa, están apagadas las luces del escritorio!",
        "¿Nexa, están apagadas las luces del escritorio!",
        "¿Nexa, ¿están apagadas las luces del escritorio??",
        "¿Nexa, ¿están apagadas las luces del escritorio?",
        "¿¿Nexa, están apagadas las luces del escritorio?",
        "¿Nexa… están apagadas las luces del escritorio?",
        "¿Nexa, están apagadas las luces del escritorio? Apagalas.",
        "Nexa, están apagadas las luces del escritorio.",
        "¿Nexa, están apagadas las luces del living?",
        "¿Nexa, apagá las luces del escritorio?",
        "¿Nexa, prendé las luces del escritorio?",
        "¿Nexa? ¿Prendé las luces del escritorio?",
        "Nexa, ¿Apagá las luces del escritorio?",
        "Nexa, ¿Prendé las luces del escritorio?",
        "Nexa… ¿Apagá las luces del escritorio?",
        "Nexa… ¿Prendé las luces del escritorio?",
        "Nexa... ¿Apagá las luces en el escritorio?",
        "¿Nexa? ¿Apagá las luces del escritorio?",
        "Nexa? ¿Prendé las luces?",
    ];
    // Keep the same words on both sides so the disagreement veto cannot
    // mask a failure to check the opening or final mark of an open question.
    let broken_open = [
        "¿Nexa, ¿cómo están las luces del escritorio?",
        "¿Nexa, cómo están las luces del escritorio!",
        "¿Nexa, cómo están las luces del escritorio",
        "Nexa… ¿¿Cómo están las luces del escritorio?",
    ];
    let denied = crossed
        .flat_map(|(a, b)| [(a, b), (b, a)])
        .chain(
            broken_open
                .into_iter()
                .flat_map(|s| [(open, s), (s, open), (s, s)]),
        )
        .chain([(outer, opposite), (opposite, outer)])
        .chain(
            malformed
                .into_iter()
                .flat_map(|s| [(outer, s), (s, outer), (s, s)]),
        )
        .chain(invalid.map(|s| (s, s)));
    for (i, (a, b)) in denied.enumerate() {
        let id = format!("state-conflict-{i}");
        h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
        verify_turn(&mut events, &id, false).await?;
    }
    finish_read_only(h, ha).await
}

#[tokio::test]
async fn vf149_matched_plural_queries_still_need_a_unique_source_and_wake_floor() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    let mut events = room_events(&mut h).await?;
    verify_lamp(&mut h, false).await?;
    for (i, text) in [
        "Nexa… ¿Cómo están las luces del escritorio?",
        "Nexa… ¿Están apagadas las luces del escritorio?",
        "Nexa, ¿Cómo están las luces del escritorio?",
        "Nexa, ¿Están apagadas las luces del escritorio?",
        "¿Nexa, están apagadas las luces del escritorio?",
    ]
    .into_iter()
    .enumerate()
    {
        for (guard, wake, ambiguous, solo) in [
            ("below", 0.60_f32.next_down(), false, true),
            ("ambiguous", 0.73, true, true),
            ("contested", 0.73, false, false),
        ] {
            let id = format!("state-{i}-{guard}");
            let mut clip = multi_rate_clip(&h, &id, text);
            clip.wake_score = wake;
            clip.ambiguous_source = ambiguous;
            clip.uncontested_wake = solo;
            h.capture_clip(text, clip).await?;
            verify_turn(&mut events, &id, false).await?;
        }
    }
    finish_read_only(h, ha).await
}

#[tokio::test]
async fn vf151_even_unpaused_scoped_questions_reject_conflicting_words() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    let mut events = room_events(&mut h).await?;
    verify_lamp(&mut h, false).await?;
    let plain = "Nexa, ¿Cómo están las luces del escritorio?";
    for (i, (a, b)) in [
        "Nexa, ¿Cómo están las luces del living?",
        "Nexa, ¿Cómo está la luz del escritorio?",
        "Nexa, ¿Cómo están las luces del escritorio y del hall?",
        "Nexa, ¿Cómo están las luces? Del escritorio.",
        "Nexa, «¿Cómo están las luces del escritorio?»",
        "Nexa, ¿Cómo están las luces del escritorio? Apagalas.",
    ]
    .into_iter()
    .flat_map(|s| [(plain, s), (s, plain)])
    .enumerate()
    {
        let id = format!("bad-scope-{i}");
        h.capture_clip(a, multi_rate_clip(&h, &id, b)).await?;
        verify_turn(&mut events, &id, false).await?;
    }
    finish_read_only(h, ha).await
}

#[tokio::test]
async fn vf151_alternate_stops_preserve_local_status_reads_in_both_orders() -> Result {
    let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
    let mut events = room_events(&mut h).await?;
    verify_lamp(&mut h, false).await?;
    let inside = "Nexa, ¿Están apagadas las luces del escritorio?";
    let outside = "¿Nexa, están apagadas las luces del escritorio?";
    for (i, (primary, shadow)) in [
        (
            "Nexa... ¿Cómo están las luces en el escritorio?",
            "Nexa, ¿Cómo están las luces en el escritorio?",
        ),
        (
            "Nexa? Decime cómo están las luces.",
            "Nexa, decime cómo están las luces.",
        ),
        (
            "¿Nexa? Dime cómo está la luz.",
            "Nexa, dime cómo está la luz.",
        ),
        (
            "¿Nexa? ¿Me decís cómo está la luz?",
            "Nexa, ¿me decís cómo está la luz?",
        ),
        (
            "Nexa, ¿Cómo están las luces del escritorio, por favor?",
            "Nexa, cómo están las luces del escritorio por favor",
        ),
        (outside, inside),
        (
            "¿Nexa, cómo están las luces del escritorio?",
            "Nexa… ¿Cómo están las luces del escritorio?",
        ),
        ("¿NEXA,  están apagadas las luces del escritorio?", inside),
    ]
    .into_iter()
    .flat_map(|(a, b)| [(a, b), (b, a), (a, a)])
    .enumerate()
    {
        h.clock.advance(12);
        let id = format!("state-form-{i}");
        h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
            .await?;
        status_answer(&mut h, &mut events, &id).await?;
    }
    finish_read_only(h, ha).await?;
    Ok(())
}
