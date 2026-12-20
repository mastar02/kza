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
    let mut missed = Vec::new();
    for (i, question) in [
        "¿Cómo están las luces?",
        "¿Están apagadas las luces del escritorio?",
        "¿Están prendidas las luces del escritorio?",
        "¿Las luces del escritorio están apagadas?",
    ]
    .into_iter()
    .enumerate()
    {
        let (mut h, ha) = setup_fixture(Mode::Healthy, true, 60, true).await?;
        let mut events = room_events(&mut h).await?;
        let plain = format!("Nexa, {question}");
        let marked = format!("Nexa… {question}");
        for (side, primary, shadow) in [
            ("plain", &plain, &plain),
            ("both", &marked, &marked),
            ("shadow", &plain, &marked),
            ("primary", &marked, &plain),
        ] {
            h.clock.advance(12);
            let id = format!("plural-read-{i}-{side}");
            h.capture_clip(primary, multi_rate_clip(&h, &id, shadow))
                .await?;
            let turn: Value =
                serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            assert!(turn["executed_entity"].is_null() && turn["executed_status"].is_null());
            if turn["admitted"] == false {
                assert_ne!(side, "plain", "{id}");
                assert_eq!(turn["multi_rate_gate"], "outside_pattern", "{id}");
                missed.push(id);
                continue;
            }
            assert_eq!(turn["admitted"], true, "{id}");
            assert_eq!(turn["reason"], "verified_multi_rate_query", "{id}");
            assert_eq!(turn["multi_rate_gate"], "matched", "{id}");
            assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS", "{id}");
            assert_eq!(receive(&mut h.spoken).await?, "La luz está apagada.");
            h.playback().await?;
        }
        assert!(h.tail.requests.lock().await.is_empty());
        assert!(h.spoken.try_recv().is_err() && h.queries.try_recv().is_err());
        verify_lamp(&mut h, false).await?;
        h.stop().await?;
        // An answer can reuse the initial catalog. Never require an extra GET.
        let requests = ha.received_requests().await.ok_or("trace")?;
        assert!(!requests.is_empty() && requests.iter().all(|r| r.method.as_str() == "GET"));
    }
    assert!(missed.is_empty(), "{} denied: {missed:?}", missed.len());
    Ok(())
}
