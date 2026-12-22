//! AF513. Brain already claims a same-room permission before STT. Compare
//! that behavior with and without an actual receipt on the local audio UDS.
//! Links and room crossings are synthetic probes of the receiving contract.
use super::*;
use nexa_brain::clients::{MlClient, StreamOf, UdsMl};
use tokio::sync::Semaphore;

const ORIGIN: &str = "defdb99d-4161-4845-bbeb-63536440a101";
const MIDDLE: &str = "defdb99d-4161-4845-bbeb-63536440a102";
const CHILD: &str = "defdb99d-4161-4845-bbeb-63536440a103";
const LAST: &str = "defdb99d-4161-4845-bbeb-63536440a104";
const OTHER: usize = 3;
const STATUS: &str = "Nexa, ¿cómo está la luz del escritorio?";
const ON: &str = "Prendé la luz";

async fn acknowledge(h: &Harness) -> oneshot::Receiver<std::time::Instant> {
    let (tx, entered) = oneshot::channel();
    let (reply, rx) = oneshot::channel();
    assert!(reply.send(Ok(())).is_ok());
    assert!(h.tail.next_release.lock().await.replace((tx, rx)).is_none());
    entered
}

async fn close(lab: Lab, expected: Option<&v1::AudioUtterance>) -> Result {
    let releases = lab.h.tail.releases.clone();
    lab.close().await?;
    assert_eq!(*releases.lock().await, expected.map(receipt).as_slice());
    Ok(())
}

async fn turn(
    watch: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    u: &v1::AudioUtterance,
    reason: &str,
    admitted: bool,
) -> Result {
    let msg = event(watch, Event::Turn, &u.utterance_id).await?;
    assert_eq!(msg.room_id, u.room_id);
    let data: Value = serde_json::from_str(&msg.payload_json)?;
    assert_eq!(data["kind"], u.kind().as_str_name());
    assert_eq!(data["admitted"], admitted);
    assert_eq!(data["reason"], reason);
    if !admitted {
        for key in ["transcript", "normalized"] {
            assert!(data.get(key).is_some_and(Value::is_null));
        }
    }
    Ok(())
}

// Never use capture_clip here: it would fill in the empty acoustic parent.
async fn interrupt(
    lab: &mut Lab,
    room: usize,
    parent: &str,
    strong: bool,
    reason: &str,
) -> Result<v1::AudioUtterance> {
    let mut u = packet(&lab.h, MIDDLE, Kind::Command, parent);
    u.room_id = ROOMS[room].0.into();
    if strong {
        u.wake_score = 0.92;
    }
    let mut watch = room_events(&mut lab.h).await?;
    let entered = acknowledge(&lab.h).await;
    let step = deliver(lab, u.clone(), false).await?;
    silent(lab, &step, "voice_rejected", 1);
    turn(&mut watch, &u, reason, false).await?;
    if !strong && parent.is_empty() {
        tokio::time::timeout(Duration::from_secs(3), entered).await??;
        assert_eq!(*lab.h.tail.releases.lock().await, [receipt(&u)]);
    }
    Ok(u)
}

#[tokio::test]
async fn an_unrelated_denial_spends_only_the_preexisting_same_room_opportunity() -> Result {
    for (room, parent, strong, conflict) in [
        (DESK, "", false, false),
        (DESK, "", true, false), // same label, gate only, no RPC
        (DESK, ORIGIN, false, false),
        (OTHER, "", false, false),
        (OTHER, ORIGIN, false, false), // crossed acoustic reference
        (OTHER, "", false, true),
        (DESK, ORIGIN, true, false),
        (OTHER, "", true, false),
        (OTHER, ORIGIN, true, false),
    ] {
        let mut lab = Lab::open([true; 4]).await?;
        let start = packet(&lab.h, ORIGIN, Kind::Command, "");
        // The intervening primary uses identical words on every arm.
        // Only a later, valid desk follow-up may restore the desk lamp.
        let linked_here = room == DESK && parent == ORIGIN;
        let reads = vec![read(OFF), read("Apagá la luz del living"), read(ON)];
        lab.h.capture_synthetic_wire(start.clone(), reads).await?;
        let off = lab.observe(&start, false, [true; 4]).await?;
        assert!(off.switch(DESK, false) && off.completed && !off.permit);
        let denied = if linked_here {
            "unverified_light_followup"
        } else {
            "unverified_wake"
        };
        let middle = interrupt(&mut lab, room, parent, strong, denied).await?;
        let mut child = packet(&lab.h, CHILD, Kind::FollowUp, ORIGIN);
        if conflict {
            child.parakeet_shadow_text = BARE.into();
        }
        let mut watch = room_events(&mut lab.h).await?;
        // Six simulated seconds since confirmation on every arm.
        // The original light permission would still have two seconds left.
        let next = deliver(&mut lab, child.clone(), true).await?;
        if room == DESK {
            silent(&lab, &next, "expired_followups", 0);
        } else if conflict {
            silent(&lab, &next, "voice_rejected", 1);
            turn(&mut watch, &child, "unverified_light_followup", false).await?;
        } else {
            assert!(next.hit(DESK, true));
        }
        drop(watch);
        let mut orphan = packet(&lab.h, LAST, Kind::FollowUp, MIDDLE);
        orphan.room_id.clone_from(&middle.room_id);
        let empty = deliver(&mut lab, orphan, true).await?;
        silent(&lab, &empty, "expired_followups", 0);
        let sent = 1 + usize::from(room == OTHER && !conflict);
        assert_eq!((lab.posts, lab.receipts), (sent, sent));
        close(lab, (!strong && parent.is_empty()).then_some(&middle)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_surviving_local_permission_cannot_switch_a_different_room() -> Result {
    const LOCAL: &str = "Prendé la luz del escritorio";
    const AWAY_OFF: &str = "Apagá la luz del living";
    for attempt in [
        Some(AWAY_OFF),
        Some("Prendé la luz del living"),
        Some(LOCAL),
        None,
    ] {
        let mut initial = [true; 4];
        // A wrong-room switch would change the simulated lamp in both directions.
        initial[OTHER] = attempt == Some(AWAY_OFF);
        let mut lab = Lab::open(initial).await?;
        let start = packet(&lab.h, ORIGIN, Kind::Command, "");
        let mut reads = vec![read(OFF), read(BARE)];
        if let Some(text) = attempt {
            reads.push(read(text));
        }
        reads.push(read(LOCAL));
        lab.h.capture_synthetic_wire(start.clone(), reads).await?;
        let off = lab.observe(&start, false, initial).await?;
        assert!(off.switch(DESK, false) && off.completed && !off.permit);
        let confirmed_at = lab.h.clock.now();
        let denied = interrupt(&mut lab, OTHER, "", false, "unverified_wake").await?;
        let child = packet(&lab.h, CHILD, Kind::FollowUp, ORIGIN);
        if let Some(text) = attempt {
            let mut watch = room_events(&mut lab.h).await?;
            let step = deliver(&mut lab, child.clone(), text != AWAY_OFF).await?;
            if text == LOCAL {
                assert!(step.hit(DESK, true));
                turn(&mut watch, &child, "confirmed_light_followup", true).await?;
            } else {
                silent(&lab, &step, "voice_rejected", 1);
                turn(&mut watch, &child, "unverified_light_followup", false).await?;
                assert_eq!((lab.posts, lab.receipts), (1, 1));
            }
        }

        // A second native continuation would already be spent at audiod.
        // Probe Brain separately with a fresh ID and the original parent.
        // One gap frame, 14 captured and eight trimmed quiet frames keep
        // the retry inside eight seconds. With no attempt it must work.
        let mut retry = child;
        retry.utterance_id = LAST.into();
        retry.pcm_f32le.truncate(14 * 1280 * 4);
        retry.audio_start_bound_unix_ms = lab.h.clock.now() as u64 + 80;
        retry.captured_at_unix_ms = retry.audio_start_bound_unix_ms + 5 * 80;
        lab.h.clock.advance_ms((1 + 14 + 8) * 80);
        assert_eq!(lab.h.clock.now() - confirmed_at, 7_840);
        let step = deliver(&mut lab, retry, true).await?;
        if attempt.is_none() {
            assert!(step.hit(DESK, true));
        } else {
            silent(&lab, &step, "expired_followups", 0);
        }
        let sent = 1 + usize::from(attempt.is_none() || attempt == Some(LOCAL));
        assert_eq!((lab.posts, lab.receipts), (sent, sent));
        let pending = lab.h.tail.requests.clone();
        close(lab, Some(&denied)).await?;
        assert!(pending.lock().await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn a_rejection_cannot_turn_a_query_or_prompt_into_switch_permission() -> Result {
    for (prompt, room, asks) in [
        (false, OTHER, true),
        (false, OTHER, false),
        (false, DESK, true),
        (true, OTHER, false),
    ] {
        let mut lab = Lab::open([true; 4]).await?;
        let mut start = packet(&lab.h, ORIGIN, Kind::Command, "");
        let mut watch = room_events(&mut lab.h).await?;
        if prompt {
            start.ambiguous_source = true;
            start.uncontested_wake = false;
            start.parakeet_shadow_text = OFF.into();
        }
        let script = vec![
            read(if prompt { OFF } else { STATUS }),
            read(BARE),
            read(if asks { STATUS } else { OFF }),
        ];
        lab.h.capture_synthetic_wire(start.clone(), script).await?;
        let first = lab.observe(&start, false, [true; 4]).await?;
        assert!(
            first.admitted && first.fast && first.completed && !first.activity() && !first.permit
        );
        assert_eq!(first.tail, prompt);
        let reason = if prompt {
            "ask_explicit_room"
        } else {
            "local_home_state_query"
        };
        turn(&mut watch, &start, reason, true).await?;
        let middle = interrupt(&mut lab, room, "", false, "unverified_wake").await?;
        let child = packet(&lab.h, CHILD, Kind::FollowUp, ORIGIN);
        let next = deliver(&mut lab, child.clone(), false).await?;
        if prompt || room == DESK {
            silent(&lab, &next, "expired_followups", 0);
        } else if asks {
            assert!(
                next.admitted && next.fast && next.completed && !next.activity() && !next.permit
            );
            turn(&mut watch, &child, "local_home_state_query", true).await?;
        } else {
            silent(&lab, &next, "voice_rejected", 1);
            turn(&mut watch, &child, "unverified_wake", false).await?;
        }
        drop(watch);
        assert_eq!((lab.posts, lab.receipts), (0, 0));
        close(lab, Some(&middle)).await?;
    }
    Ok(())
}

#[tokio::test]
async fn ringing_excludes_the_notice_until_the_timer_is_actually_stopped() -> Result {
    let mut lab = Lab::open([true; 4]).await?;
    let timer = packet(&lab.h, ORIGIN, Kind::Command, "");
    let reads = vec![
        read("Nexa, poné un timer de dos segundos"),
        read(BARE),
        read("Nexa, listo"),
        read(BARE),
    ];
    lab.h.capture_synthetic_wire(timer.clone(), reads).await?;
    let start = lab.observe(&timer, false, [true; 4]).await?;
    assert!(start.admitted && start.completed && start.tail && !start.activity());
    let denied = packet(&lab.h, MIDDLE, Kind::Command, "");
    lab.h.brain.poll_household().await?;
    assert!(
        receive(&mut lab.h.spoken)
            .await?
            .contains("Terminó el temporizador")
    );
    lab.h.playback().await?;
    let mut watch = room_events(&mut lab.h).await?;
    let entered = acknowledge(&lab.h).await;
    let step = deliver(&mut lab, denied, false).await?;
    silent(&lab, &step, "voice_rejected", 1);
    missing_name(&mut watch, MIDDLE).await?;
    assert!(lab.h.tail.releases.lock().await.is_empty());

    lab.h
        .capture
        .send(Ok(packet(&lab.h, CHILD, Kind::Command, "")))
        .await?;
    assert_eq!(receive(&mut lab.h.spoken).await?, "Detuve el timbre.");
    lab.h.playback().await?;
    let current = packet(&lab.h, LAST, Kind::Command, "");
    lab.h.capture.send(Ok(current.clone())).await?;
    missing_name(&mut watch, &current.utterance_id).await?;
    tokio::time::timeout(Duration::from_secs(3), entered).await??;
    health(&mut lab.h, &["voice_rejected=2", "voice_failed=0"]).await?;
    assert_eq!((lab.posts, lab.receipts), (0, 0));
    assert!(lab.h.queries.is_empty() && lab.h.observations.is_empty());
    assert!(lab.h.spoken.is_empty() && lab.h.played.is_empty());
    drop(watch);
    close(lab, Some(&current)).await
}

async fn health(h: &mut Harness, fields: &[&str]) -> Result {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let detail = h.client.get_health(v1::Empty {}).await?.into_inner().detail;
            if fields
                .iter()
                .all(|field| detail.split("; ").any(|s| s == *field))
            {
                return Result::Ok(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await?
}

// The ML double has accepted the request on the wire, but Brain cannot
// finish prepare_voice until the test releases its response.
#[derive(Debug)]
struct Held(UdsMl, Arc<Semaphore>);

type Rpc<T> = std::result::Result<T, tonic::Status>;

#[tonic::async_trait]
impl MlClient for Held {
    async fn transcribe(&self, r: v1::TranscribeRequest) -> Rpc<v1::TranscribeResponse> {
        let response = self.0.transcribe(r).await?;
        let _permit = self
            .1
            .acquire()
            .await
            .map_err(|_| tonic::Status::cancelled("test latch"))?;
        Ok(response)
    }
    async fn synthesize(&self, _: v1::SynthesizeRequest) -> Rpc<StreamOf<Rpc<v1::TtsAudioChunk>>> {
        panic!("speech on rejected wake")
    }
    async fn embed_speaker(&self, _: v1::EmbedSpeakerRequest) -> Rpc<v1::SpeakerEmbeddingResponse> {
        panic!("identity on rejected wake")
    }
    async fn embed_text(&self, _: v1::EmbedTextRequest) -> Rpc<v1::BatchEmbeddingResponse> {
        panic!("memory on rejected wake")
    }
}

fn isolate(cfg: &mut nexa_config::LoadedBundle, trap: &MockServer) {
    cfg.core.audio.wake_threshold = 0.40;
    cfg.core.home_assistant.url = trap.uri();
    cfg.core.llm.fast_router_url = format!("{}/fast/v1", trap.uri());
    cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", trap.uri());
}

#[tokio::test]
async fn a_generation_change_during_stt_fences_the_active_and_queued_denials() -> Result {
    let trap = MockServer::start().await;
    let gate = Arc::new(Semaphore::new(0));
    let mut h = Harness::start_clients(
        |cfg| isolate(cfg, &trap),
        false,
        Vec::new(),
        false,
        1,
        |audio, ml| (Arc::new(audio), Arc::new(Held(ml, gate.clone()))),
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    private_review::private_mode(&mut h, false).await?;
    let mut watch = room_events(&mut h).await?;
    let entered = acknowledge(&h).await;
    let releases = h.tail.releases.clone();
    h.capture_synthetic_wire(packet(&h, ORIGIN, Kind::Command, ""), vec![read(BARE); 3])
        .await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let queued = packet(&h, MIDDLE, Kind::Command, "");
    h.capture.send(Ok(queued.clone())).await?;
    // The duplicate is a barrier: Brain reserved the second capture
    // under the old generation, behind the first, before disconnection.
    h.capture.send(Ok(queued)).await?;
    health(
        &mut h,
        &["duplicate_captures=1", "voice_rejected=0", "queue_full=0"],
    )
    .await?;
    h.capture
        .send(Err(tonic::Status::unavailable("synthetic disconnect")))
        .await?;
    health(
        &mut h,
        &[
            "stream_losses=1",
            "voice_stream=connected",
            "voice_rejected=0",
        ],
    )
    .await?;
    assert!(h.modes.is_empty());
    gate.add_permits(1);
    missing_name(&mut watch, ORIGIN).await?;
    missing_name(&mut watch, MIDDLE).await?;

    let current = packet(&h, CHILD, Kind::Command, "");
    h.capture.send(Ok(current.clone())).await?;
    missing_name(&mut watch, CHILD).await?;
    tokio::time::timeout(Duration::from_secs(3), entered).await??;
    health(
        &mut h,
        &["voice_rejected=3", "voice_admitted=0", "voice_failed=0"],
    )
    .await?;
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(h.spoken.is_empty() && h.played.is_empty() && h.queries.is_empty());
    drop(watch);
    h.stop().await?;
    assert_eq!(*releases.lock().await, [receipt(&current)]);
    assert!(trap.received_requests().await.ok_or("trap log")?.is_empty());
    Ok(())
}

#[tokio::test]
async fn evaluation_of_the_same_weak_capture_never_sends_a_release() -> Result {
    let trap = MockServer::start().await;
    let mut h = Harness::start(
        |cfg| {
            isolate(cfg, &trap);
            cfg.core.audio.voice_evaluation_only = true;
        },
        false,
    )
    .await?;
    private_review::private_mode(&mut h, true).await?;
    let mut watch = room_events(&mut h).await?;
    let u = packet(&h, MIDDLE, Kind::Command, "");
    let releases = h.tail.releases.clone();
    h.capture_synthetic_wire(u.clone(), vec![read(BARE)])
        .await?;
    let msg = event(&mut watch, Event::Turn, MIDDLE).await?;
    assert_eq!(msg.room_id, u.room_id);
    assert_eq!(
        serde_json::from_str::<Value>(&msg.payload_json)?,
        json!({"admitted":false,"reason":"voice_evaluation_only"})
    );
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let permissions = [
        P::AdminManage,
        P::VoicesReview,
        P::VoicesRead,
        P::ConversationsRead,
    ];
    let status = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(actor(Role::Operator, &permissions)),
        })
        .await?
        .into_inner();
    assert_eq!(status.voice_evaluation_only, Some(true));
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let page = private_review::page(&mut h, &status.revision, ROOMS[DESK].0).await?;
            if page["rows"][0]["evaluation"]["primary_status"] == "ok" {
                assert_eq!(page["rows"][0]["admitted"], false);
                return Result::Ok(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    assert!(h.spoken.is_empty() && h.played.is_empty() && h.queries.is_empty());
    assert!(h.tail.requests.lock().await.is_empty());
    drop(watch);
    h.stop().await?;
    assert!(releases.lock().await.is_empty());
    assert!(trap.received_requests().await.ok_or("trap log")?.is_empty());
    Ok(())
}
