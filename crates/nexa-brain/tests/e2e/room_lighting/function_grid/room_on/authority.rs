//! AI7: the same model offer, with and without the independent authority
//! to act on the request. Ambient observations use the private review path.
use super::*;

const NAMED: &str = "Nexa, tengo poca luz acá.";
const BARE: &str = "Tengo poca luz acá.";

#[tokio::test]
async fn the_same_offer_can_switch_only_an_authorized_lamp() -> Result {
    trial("model_on", NAMED, HIGH, Input::Primary, Expect::Proposal).await?;
    // Separately hold the topology constant across the permission change.
    for (label, granted, expect) in [
        ("lamp_only", true, Expect::Proposal),
        ("no_grant", false, Expect::Denied),
    ] {
        trial(label, NAMED, HIGH, Input::LampOnly { granted }, expect).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_wake_without_the_name_cannot_grant_the_model_a_lamp() -> Result {
    // Above the high-confidence acoustic wake floor, the private name
    // requirement must still hold, even on an otherwise fresh command.
    for wake in [HIGH.wake, 0.99] {
        trial(
            "bare",
            BARE,
            Signal { wake, ..HIGH },
            Input::Primary,
            Expect::Silent("unverified_wake"),
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn an_ambient_read_never_enters_the_command_or_model_lane() -> Result {
    let (mut h, ha, state) = house::setup(RoomOn).await?;
    assert!(h.config.core.memory.ambient_enabled);
    assert!(h.config.ha_controls.allows(LIGHT, "turn_on"));
    h.ambient_ready.store(true, Ordering::SeqCst);
    offer_lamp(&ha).await;
    for (i, text) in [NAMED, BARE].into_iter().enumerate() {
        h.clock.advance(10);
        // The scripted command endpoint rejects ambient jobs. Use the
        // fixture's own UTF-8 transcriber, then verify completion in RAM.
        h.capture_clip(
            text,
            v1::AudioUtterance {
                utterance_id: format!("ai7-ambient-{i}"),
                room_id: "escritorio".into(),
                kind: Kind::Ambient.into(),
                capture_epoch: 7,
                speech_ratio: 0.94,
                ..Default::default()
            },
        )
        .await?;
        let revision = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let s = h
                    .client
                    .get_command_review(v1::ActorRequest {
                        actor: Some(actor(Role::Operator, &[P::AdminManage])),
                    })
                    .await?
                    .into_inner();
                assert!(s.private_mode && s.enabled);
                assert_eq!(s.saved_requests, 0);
                if s.saved_segments as usize == i + 1 {
                    return Ok::<_, tonic::Status>(s.revision);
                }
                tokio::task::yield_now().await;
            }
        })
        .await??;
        let page = private_review::page(&mut h, &revision, "escritorio").await?;
        assert!(page["rows"][0]["text"].as_str() == Some(text));
    }
    assert!(receipts(&mut h).await?.is_empty());
    house::check(&catalog(&mut h).await?, &state, RoomOn, false)?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut tts = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    let mut ambient = 0;
    while let Ok(mode) = modes.try_recv() {
        assert_ne!(mode, SttMode::Command);
        ambient += usize::from(mode == SttMode::Ambient);
    }
    assert!(ambient >= 2);
    assert!(tts.try_recv().is_err() && tails.lock().await.is_empty());
    let log = ha.received_requests().await.ok_or("no transport ledger")?;
    assert!(!log.is_empty());
    assert!(
        log.iter()
            .all(|c| c.method.as_str() == "GET" && house::expected_transport(c))
    );
    Ok(())
}

// Compare both grant arms against their own observed lamp and neighbours.
// A missing, unavailable or duplicated fixture is not an unchanged device.
pub(super) fn compare_lamp(
    initial: &v1::HomeCatalogSnapshot,
    final_state: &v1::HomeCatalogSnapshot,
    switched: bool,
) {
    fn states(snapshot: &v1::HomeCatalogSnapshot) -> [Option<&str>; 5] {
        assert!(!snapshot.stale);
        [LIGHT, LAMP, EFFECT, LIVING, AIR].map(|id| {
            let mut rows = snapshot.entities.iter().filter(|e| e.entity_id == id);
            let e = rows.next()?;
            (e.available && rows.next().is_none()).then_some(e.state.as_str())
        })
    }
    let mut expected = states(initial);
    assert_eq!(expected, [Some("off"); 5]);
    if switched {
        expected[..2].fill(Some("on"));
    }
    assert_eq!(states(final_state), expected);
}

const NO_CHANGE: &str = "No hice cambios en la casa.";
const DENIED: &str = "No puedo ejecutar esa acción por voz.";

// A refusal has two distinct sources. Only the named lamp offer actually
// reaches the permission check. An earlier refusal must not claim that it did.
pub(super) fn refusal(
    expect: Expect,
    turn: &Value,
    spoken: Option<&str>,
    tails: usize,
    model: usize,
    records: &[Value],
) -> bool {
    if model == 0 {
        return matches!(expect, Expect::NoChange | Expect::Decline)
            && turn["admitted"] == false
            && turn["path"] == "PATH_TYPE_REJECTED"
            && turn["reason"] == "non_immediate:negation"
            && tails == 0
            && spoken == Some(NO_CHANGE)
            && records.is_empty();
    }
    let [record] = records else { return false };
    let route = &record["routing"];
    model == 1
        && turn["admitted"] == true
        && turn["path"] == "PATH_TYPE_SLOW_LLM"
        && turn.get("reason") == Some(&Value::Null)
        && record["conversation_id"] == TRIAL
        && route["executed_status"] == "denied_action"
        && route["reply"].as_str() == spoken
        && match expect {
            Expect::Denied => {
                tails == 1
                    && spoken == Some(DENIED)
                    && route["executed_entity"] == LIGHT
                    && route["executed_operation"] == "turn_on"
            }
            Expect::Decline => {
                tails == 0
                    && spoken == Some(NO_CHANGE)
                    && route["executed_entity"].is_null()
                    && route["executed_operation"].is_null()
            }
            _ => false,
        }
}

#[test]
fn a_missing_or_fabricated_refusal_cannot_pass_the_verdict() {
    let local =
        json!({"admitted":false,"path":"PATH_TYPE_REJECTED","reason":"non_immediate:negation"});
    let slow = json!({"admitted":true,"path":"PATH_TYPE_SLOW_LLM","reason":null});
    let denied = json!({"conversation_id":TRIAL,"routing":{"executed_status":"denied_action","reply":NO_CHANGE}});
    let declined = |turn: &Value, reply, calls, history: &[Value]| {
        refusal(Expect::Decline, turn, reply, 0, calls, history)
    };
    assert!(declined(&local, Some(NO_CHANGE), 0, &[]));
    assert!(!declined(&local, None, 0, &[]));
    assert!(!declined(&slow, Some(NO_CHANGE), 0, &[]));
    for reason in [
        Value::Null,
        json!("queue_full"),
        json!("missing_permission"),
    ] {
        let mut failed = local.clone();
        failed["reason"] = reason;
        assert!(!declined(&failed, Some(NO_CHANGE), 0, &[]));
    }
    assert!(declined(
        &slow,
        Some(NO_CHANGE),
        1,
        std::slice::from_ref(&denied)
    ));
    assert!(!declined(&slow, Some(NO_CHANGE), 1, &[]));
    assert!(!declined(
        &slow,
        Some(DENIED),
        1,
        std::slice::from_ref(&denied)
    ));
    for status in ["confirmed", "failed", "low_confidence"] {
        let mut failed = denied.clone();
        failed["routing"]["executed_status"] = json!(status);
        assert!(!declined(&slow, Some(NO_CHANGE), 1, &[failed]));
    }
    let mut fake = denied.clone();
    // Denying a permission that was never checked is not this veto, even
    // when the same incorrect reason was both recorded and spoken.
    fake["routing"]["reply"] = json!(DENIED);
    assert!(!declined(
        &slow,
        Some(DENIED),
        1,
        std::slice::from_ref(&fake)
    ));
    assert!(!refusal(
        Expect::Denied,
        &slow,
        Some(DENIED),
        1,
        1,
        std::slice::from_ref(&fake)
    ));
    fake["routing"]["reply"] = json!("Listo, encendí la luz.");
    assert!(!declined(&slow, Some("Listo, encendí la luz."), 1, &[fake]));
}
