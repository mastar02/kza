//! Synthetic transcripts only. Run `cargo test -p nexa-brain --test voice_lab synthetic_voice_decisions -- --ignored --exact`
//! with NEXA_LAB_DECISIONS and a new NEXA_LAB_RECEIPTS path, both JSONL.
//! The harness uses a fresh database, UDS services, private review and loopback
//! fixtures per clip. It never opens microphones, models or a production socket.
//! `admitted` is the brain's TURN verdict after the real gates. A reply or a
//! clarification alone proves no action. `confirmed` requires admission, actual
//! service POSTs and receipts with the same multiset of leaf entity IDs and
//! every effect confirmed by a later HA observation. Report even unexpected POSTs
//! on rejected turns. Only the caller knows the intended action and order.
//! Optional NEXA_LAB_SUGGESTION=turn_on|turn_off simulates a local model
//! proposing the same authorized target regardless of the recognized words.
//! The separate opt-in FJ1-R journey also runs native capture over pinned
//! synthetic PCM with a dedicated local test recognizer.

#[path = "voice_lab/courtesy.rs"]
mod courtesy;
#[path = "voice_lab/ea3_exact.rs"]
mod ea3_exact;
#[path = "voice_lab/echo63.rs"]
mod echo63;
#[cfg(all(target_os = "linux", feature = "journey-lab"))]
#[path = "voice_lab/journey.rs"]
mod journey;
#[path = "voice_lab/local_controls.rs"]
mod local_controls;
#[path = "voice_lab/session.rs"]
mod session;
#[allow(dead_code)]
mod support;
#[path = "voice_lab/transitions.rs"]
mod transitions;

use std::{
    collections::HashSet,
    env,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

use futures_util::{StreamExt, stream};
use nexa_config::{LoadedBundle, MultiRateWake, RoomLightingConfig, SceneEffectConfig};
use nexa_proto::v1::{self as v1, LiveEventKind as Event, Permission as P, Role, SttMode};
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};
use support::{Harness, Result, actor, event};
use tokio::{io::AsyncWriteExt, time::timeout};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const ROOM: &str = "escritorio";
const GROUP: &str = "light.grupo_escritorio";
const LAMP: &str = "light.fixture";
const COSMOS: &str = "switch.escritorio_cosmos";
const AIR: &str = "climate.aire_escritorio";
const WEATHER: &str = "weather.forecast_home";
const SCENES: [(&str, u8); 2] = [
    ("scene.escritorio_lectura", 80),
    ("scene.escritorio_manana", 60),
];

#[derive(Deserialize)]
struct Read {
    text: String,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

#[derive(Clone, Copy, serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Tail {
    Unknown,
    Quiet,
    Continued,
}

impl From<Tail> for v1::CommandTailState {
    fn from(value: Tail) -> Self {
        match value {
            Tail::Unknown => Self::Unspecified,
            Tail::Quiet => Self::Quiet,
            Tail::Continued => Self::Continued,
        }
    }
}

#[derive(Deserialize)]
struct Clip {
    schema: String,
    id: String,
    clip: usize,
    kind: i32,
    score: f32,
    solo: bool,
    rms: f32,
    samples: usize,
    shadow: String,
    #[serde(default)]
    leading_speech_cut: bool,
    command_tail: Tail,
    reads: Vec<Read>,
}

fn parse(input: &str) -> Result<Vec<Clip>> {
    let mut keys = HashSet::new();
    let mut clips = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let row: Clip = serde_json::from_str(line)
            .map_err(|_| format!("invalid synthetic input fields on line {}", i + 1))?;
        if row.schema != "nexa-synthetic-v1"
            || !matches!(row.kind, 1 | 5)
            || !(1..=1_048_576).contains(&row.samples)
            || !(0.0..=1.0).contains(&row.score)
            || !(0.0..=1.0).contains(&row.rms)
            || !(1..=2).contains(&row.reads.len())
            || row.reads.iter().any(|r| {
                !r.avg_logprob.is_finite()
                    || !r.compression_ratio.is_finite()
                    || !r.no_speech_prob.is_finite()
            })
            || !row
                .id
                .split_once('-')
                .is_some_and(|(s, _)| matches!(s, "tune" | "guard" | "holdout" | "blind"))
            || row.id.len() > 96
            || !row
                .id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
            || !keys.insert((row.id.clone(), row.clip))
        {
            return Err(format!("invalid or duplicate synthetic clip on line {}", i + 1).into());
        }
        clips.push(row);
    }
    // No activations is a valid outcome for a corpus of distractors.
    Ok(clips)
}

struct House {
    light_on: bool,
    brightness: u8,
    rgb: [u8; 3],
    cosmos: bool,
    mode: String,
}

impl House {
    fn snapshot(&self) -> Vec<Value> {
        let state = |on| if on { "on" } else { "off" };
        let attrs = json!({"supported_color_modes":["rgb"],"color_mode":"rgb",
            "rgb_color":self.rgb,"brightness":self.brightness});
        let mut group = attrs.clone();
        group["entity_id"] = json!([LAMP]);
        let mut rows = vec![
            json!({"entity_id":GROUP,"state":state(self.light_on),"attributes":group}),
            json!({"entity_id":LAMP,"state":state(self.light_on),"attributes":attrs}),
            json!({"entity_id":COSMOS,"state":state(self.cosmos),"attributes":{}}),
            json!({"entity_id":AIR,"state":self.mode,"attributes":{
                "hvac_modes":["off","heat","cool"],"current_temperature":23,
                "min_temp":16,"max_temp":30,"target_temp_step":1,"supported_features":1}}),
            json!({"entity_id":WEATHER,"state":"sunny","attributes":{"temperature":21,"humidity":55}}),
        ];
        for (scene, _) in SCENES {
            rows.push(
                json!({"entity_id":scene,"state":"unknown","attributes":{"entity_id":[LAMP]}}),
            );
        }
        rows
    }

    fn apply(&mut self, service: &str, body: &Value) -> Option<()> {
        match (service, body["entity_id"].as_str()?) {
            ("light/turn_on", LAMP) => {
                let mut brightness = self.brightness;
                let mut rgb = self.rgb;
                for (field, value) in body.as_object()? {
                    match field.as_str() {
                        "entity_id" => {}
                        "brightness_pct" => {
                            let pct = value.as_u64().filter(|p| (1..=100).contains(p))?;
                            brightness = u8::try_from((pct * 255 + 50) / 100).ok()?;
                        }
                        "rgb_color" => rgb = serde_json::from_value(value.clone()).ok()?,
                        _ => return None,
                    }
                }
                self.light_on = true;
                self.brightness = brightness;
                self.rgb = rgb;
            }
            ("light/turn_off", LAMP) => self.light_on = false,
            ("switch/turn_on", COSMOS) => self.cosmos = true,
            ("switch/turn_off", COSMOS) => self.cosmos = false,
            ("climate/set_hvac_mode", AIR) => {
                let mode = body["hvac_mode"].as_str()?;
                if !matches!(mode, "off" | "cool" | "heat") {
                    return None;
                }
                self.mode = mode.into();
            }
            _ => return None,
        }
        Some(())
    }
}

#[derive(Clone, Copy)]
enum Suggestion {
    On,
    Off,
}

impl Suggestion {
    fn operation(self) -> &'static str {
        match self {
            Self::On => "turn_on",
            Self::Off => "turn_off",
        }
    }

    fn response(self) -> ResponseTemplate {
        let decision = json!({
            "action":{"entity_id":GROUP,"operation":self.operation(),"params":{}},
            "confidence":1.0,"reply":"Listo."
        });
        let chunk = json!({"choices":[{"delta":{"content":decision.to_string()}}]});
        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n"))
    }
}

fn fixture(light_on: bool, cosmos: bool) -> Arc<Mutex<House>> {
    Arc::new(Mutex::new(House {
        light_on,
        brightness: 255,
        rgb: [0, 0, 255],
        cosmos,
        mode: "off".into(),
    }))
}

async fn mock_home(suggestion: Option<Suggestion>) -> MockServer {
    serve_home(suggestion, fixture(false, false)).await
}

async fn serve_home(suggestion: Option<Suggestion>, house: Arc<Mutex<House>>) -> MockServer {
    let server = MockServer::start().await;
    let view = house.clone();
    Mock::given(method("GET"))
        .respond_with(move |req: &wiremock::Request| {
            let path = req.url.path();
            let rows = view
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .snapshot();
            let body = match path {
                "/api/states" => json!(rows),
                "/api/config" => json!({"unit_system":{"temperature":"°C"}}),
                _ => {
                    let Some(row) = rows
                        .into_iter()
                        .find(|r| path.strip_prefix("/api/states/") == r["entity_id"].as_str())
                    else {
                        return ResponseTemplate::new(404);
                    };
                    row
                }
            };
            ResponseTemplate::new(200).set_body_json(body)
        })
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(move |req: &wiremock::Request| {
            let Some(service) = req.url.path().strip_prefix("/api/services/") else {
                if req.url.path() == "/local/v1/chat/completions"
                    && let Some(proposal) = suggestion
                {
                    return proposal.response();
                }
                return ResponseTemplate::new(503);
            };
            let mut state = house
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if req
                .body_json::<Value>()
                .ok()
                .and_then(|b| state.apply(service, &b))
                .is_some()
            {
                ResponseTemplate::new(200).set_body_json(json!([]))
            } else {
                ResponseTemplate::new(400)
            }
        })
        .mount(&server)
        .await;
    server
}

fn configure(cfg: &mut LoadedBundle, server: &MockServer) {
    cfg.core.home_assistant.url = server.uri();
    cfg.core.home_assistant.full_refresh_interval_s = 1;
    cfg.core.home_assistant.weather_entity = WEATHER.into();
    cfg.core.llm.cloud_consent = false;
    cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", server.uri());
    cfg.core.llm.fast_router_url = format!("{}/local/v1", server.uri());
    cfg.core.memory.ambient_enabled = true;
    cfg.core.audio.multi_rate_wake = Some(MultiRateWake {
        room_id: ROOM.into(),
        verifier_model: "stt/verifier".into(),
    });
    for room in &mut cfg.rooms.rooms {
        if room.room_id == ROOM {
            room.default_light = Some(GROUP.into());
            room.default_climate = Some(AIR.into());
        }
    }
    let policy = &mut cfg.ha_controls;
    policy.entities.clear();
    for id in [GROUP, LAMP] {
        policy.entities.insert(
            id.into(),
            ["turn_on", "turn_off", "brightness", "rgb_color"]
                .map(String::from)
                .into(),
        );
    }
    policy
        .entities
        .insert(COSMOS.into(), vec!["turn_on".into(), "turn_off".into()]);
    policy
        .entities
        .insert(AIR.into(), vec!["set_hvac_mode".into()]);
    policy.groups.insert(GROUP.into(), vec![LAMP.into()]);
    policy.room_lighting.insert(
        ROOM.into(),
        RoomLightingConfig {
            light_group: GROUP.into(),
            cosmos_switch: COSMOS.into(),
        },
    );
    for (id, pct) in SCENES {
        policy
            .entities
            .insert(id.into(), vec!["activate_scene".into()]);
        policy.scenes.insert(
            id.into(),
            vec![SceneEffectConfig {
                entity_id: LAMP.into(),
                operation: "brightness".into(),
                brightness_pct: Some(pct),
                brightness: None,
                color_temp_kelvin: None,
            }],
        );
    }
}

fn operator() -> v1::ActorContext {
    actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::DiagnosticsRead,
            P::ConversationsRead,
            P::VoicesRead,
            P::VoicesReview,
            P::AmbientControl,
        ],
    )
}

async fn prepare(h: &mut Harness) -> Result {
    h.ambient_ready.store(true, Ordering::SeqCst);
    let initial = h
        .client
        .get_command_review(v1::ActorRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let private = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(operator()),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: true,
            expected_revision: initial.revision,
        })
        .await?
        .into_inner();
    if !private.enabled || !private.private_mode {
        return Err("synthetic review did not become private".into());
    }
    // Position the fixed household clock after consent and the longest possible
    // clip. All RPC timings and HA confirmation waits use real monotonic time.
    h.clock.advance(90);
    timeout(Duration::from_secs(4), async {
        loop {
            let view = h
                .client
                .get_home_catalog(v1::GetHomeCatalogRequest {
                    actor: Some(actor(Role::Home, &[P::HomeRead])),
                })
                .await?
                .into_inner();
            if !view.stale {
                return Ok::<_, tonic::Status>(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    Ok(())
}

/// Measure overlap from scripted capture to TURN, excluding harness setup,
/// playback grace and teardown. This says nothing about simultaneous ASR.
#[derive(Default)]
struct Dispatches {
    active: AtomicUsize,
    peak: AtomicUsize,
}

struct InFlight<'a>(&'a Dispatches);

impl Dispatches {
    fn enter(&self) -> InFlight<'_> {
        let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(active, Ordering::Relaxed);
        InFlight(self)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn observe(h: &mut Harness, row: &Clip, dispatches: &Dispatches) -> Result<Value> {
    prepare(h).await?;
    let mut events = h
        .client
        .subscribe_live_events(v1::SubscribeLiveEventsRequest {
            actor: Some(operator()),
        })
        .await?
        .into_inner();
    let reads = row
        .reads
        .iter()
        .map(|r| v1::TranscribeResponse {
            text: r.text.clone(),
            avg_logprob: r.avg_logprob,
            compression_ratio: r.compression_ratio,
            no_speech_prob: r.no_speech_prob,
            ..Default::default()
        })
        .collect();
    let id = format!("{}-{}", row.id, row.clip);
    let clip = v1::AudioUtterance {
        utterance_id: id.clone(),
        room_id: ROOM.into(),
        capture_epoch: 1,
        kind: row.kind,
        wake_score: row.score,
        uncontested_wake: row.solo,
        rms: row.rms,
        parakeet_shadow_text: row.shadow.clone(),
        leading_speech_cut: row.leading_speech_cut,
        ..Default::default()
    };
    h.tail.answer(&id, row.command_tail.into()).await;
    let in_flight = dispatches.enter();
    let started = Instant::now();
    h.capture_scripted(clip, row.samples, reads).await?;
    let turn: Value =
        serde_json::from_str(&event(&mut events, Event::Turn, &id).await?.payload_json)?;
    let decision_ms = started.elapsed().as_millis();
    drop(in_flight);
    let requests = std::mem::take(&mut *h.tail.requests.lock().await);
    if requests.len() > 1
        || requests
            .iter()
            .any(|r| r.utterance_id != id || r.room_id != ROOM || r.capture_epoch != 1)
    {
        return Err("invalid or duplicate synthetic tail request".into());
    }
    let admitted = turn["admitted"].as_bool().unwrap_or(false);
    let mut requested = 0;
    while let Ok(mode) = h.modes.try_recv() {
        if mode == SttMode::Command {
            requested += 1;
        }
    }
    // A rejected route can still issue a refusal. Observe its local TTS start
    // separately from silent rejection. Never add this grace to decision_ms.
    let mut playback = "silent".to_owned();
    let wait = if admitted {
        Duration::from_secs(5)
    } else {
        Duration::from_millis(250)
    };
    if let Ok(first) = timeout(wait, event(&mut events, Event::Tts, &id)).await {
        let mut current = first?;
        loop {
            let tts: Value = serde_json::from_str(&current.payload_json)?;
            playback = tts["status"].as_str().ok_or("missing TTS status")?.into();
            if playback != "started" {
                break;
            }
            current = event(&mut events, Event::Tts, &id).await?;
        }
    } else if admitted {
        playback = "timeout".into();
    }
    let elapsed_ms = started.elapsed().as_millis();
    let mut speech = Vec::new();
    while let Ok(part) = h.spoken.try_recv() {
        speech.push(part);
    }
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(operator()),
            limit: 128,
        })
        .await?
        .into_inner()
        .receipts;
    let receipts: Vec<_> = history.iter().map(|r| {
        let effects: Vec<_> = r.effects.iter().map(|e| {
            json!({"entity_id":e.entity_id,"operation":e.operation,"status":e.status})
        }).collect();
        json!({"entity_id":r.entity_id,"operation":r.operation,"status":r.status,"effects":effects})
    }).collect();
    Ok(json!({
        "id":row.id,"clip":row.clip,"admitted":admitted,"reason":turn["reason"],"path":turn["path"],
        "multi_rate_gate":turn["multi_rate_gate"],"failure":turn["code"],"reply":speech.join(" "),
        "command_tail":row.command_tail, "tail_checked":!requests.is_empty(),
        "reads_used":row.reads.len().min(requested),"reads_requested":requested,
        "missing_read":requested > row.reads.len(),"receipts":receipts,"playback":playback,
        "decision_ms":decision_ms,"observation_ms":elapsed_ms,
    }))
}

async fn run_clip(
    row: Clip,
    suggestion: Option<Suggestion>,
    dispatches: &Dispatches,
) -> Result<Value> {
    run_on(row, suggestion, dispatches, mock_home(suggestion).await).await
}

async fn run_on(
    row: Clip,
    suggestion: Option<Suggestion>,
    dispatches: &Dispatches,
    server: MockServer,
) -> Result<Value> {
    let mut h = Harness::start_with_sync(|cfg| configure(cfg, &server)).await?;
    let result = observe(&mut h, &row, dispatches).await;
    h.stop().await?;
    let mut outcome = result?;
    let mut posts = Vec::new();
    let mut llm_calls = 0;
    for req in server
        .received_requests()
        .await
        .ok_or("no HA request log")?
    {
        if req.method != "POST" {
            continue;
        }
        if let Some(service) = req.url.path().strip_prefix("/api/services/") {
            posts.push(json!({"path":service,"body":req.body_json::<Value>()?}));
        } else if req.url.path().starts_with("/local/") {
            llm_calls += 1;
        } else {
            return Err("unexpected POST outside the mock HA and local LLM routes".into());
        }
    }
    let receipts = outcome["receipts"].as_array().ok_or("missing receipts")?;
    let mut targets: Vec<_> = posts
        .iter()
        .map(|p| p["body"]["entity_id"].as_str())
        .collect();
    let mut observed = Vec::new();
    let mut confirmed = outcome["admitted"] == true && !posts.is_empty() && !receipts.is_empty();
    for receipt in receipts {
        let effects = receipt["effects"].as_array().ok_or("missing effects")?;
        confirmed &= receipt["status"] == "confirmed" && !effects.is_empty();
        for effect in effects {
            confirmed &= effect["status"] == "confirmed";
            observed.push(effect["entity_id"].as_str());
        }
    }
    targets.sort_unstable();
    observed.sort_unstable();
    outcome["confirmed"] = json!(confirmed && targets == observed);
    outcome["posts"] = Value::Array(posts);
    outcome["llm_calls"] = json!(llm_calls);
    outcome["suggestion"] = json!(suggestion.map(Suggestion::operation));
    Ok(outcome)
}

#[test]
fn missing_or_unrecognized_post_endpoint_evidence_is_not_a_quiet_fixture() -> Result {
    let mut row = json!({
        "schema":"nexa-synthetic-v1","id":"guard-0-000-0","clip":0,"kind":1,
        "score":0.8,"solo":true,"rms":0.08,"samples":16000,"shadow":"",
        "reads":[{"text":"Nexa, prendé la luz","avg_logprob":-0.2,"compression_ratio":1.0,"no_speech_prob":0.0}],
    });
    assert!(parse(&row.to_string()).is_err());
    for bad in [
        Value::Null,
        json!(false),
        json!(0),
        json!("Quiet"),
        json!("yes"),
    ] {
        row["command_tail"] = bad;
        assert!(parse(&row.to_string()).is_err());
    }
    for good in ["quiet", "continued", "unknown"] {
        row["command_tail"] = json!(good);
        assert_eq!(parse(&row.to_string())?.len(), 1);
    }
    Ok(())
}

#[tokio::test]
async fn adversarial_model_runs_but_never_invents_its_own_authority() -> Result {
    let dispatches = Dispatches::default();
    let with_tail = |text: &str, proposed, command_tail| {
        let c = Clip {
            schema: "nexa-synthetic-v1".into(),
            id: "guard-0-000-0".into(),
            clip: 0,
            kind: 1,
            score: 0.98,
            solo: true,
            rms: 0.08,
            samples: 42000,
            shadow: String::new(),
            leading_speech_cut: false,
            command_tail,
            reads: vec![Read {
                text: text.into(),
                avg_logprob: -0.1,
                no_speech_prob: 0.001,
                compression_ratio: 1.0,
            }],
        };
        run_clip(c, Some(proposed), &dispatches)
    };
    let run = |text: &str, proposed| with_tail(text, proposed, Tail::Quiet);
    let allowed = run("Nexa, tengo poca luz acá", Suggestion::On).await?;
    assert_eq!(allowed["tail_checked"], true);
    for tail in [Tail::Unknown, Tail::Continued] {
        let denied = with_tail("Nexa, tengo poca luz acá", Suggestion::On, tail).await?;
        assert_eq!(denied["tail_checked"], true);
        assert_eq!(denied["admitted"], false);
        assert_eq!(denied["posts"], json!([]));
        assert_eq!(denied["llm_calls"], 0);
    }
    assert_eq!(allowed["llm_calls"], 1);
    assert_eq!(
        allowed["posts"],
        json!([{"path":"light/turn_on","body":{"entity_id":LAMP}}])
    );
    assert_eq!(allowed["confirmed"], true);
    for (text, proposal) in [
        ("Nexa, tengo poca luz acá", Suggestion::Off),
        ("Nexa, explicame cómo encender la luz", Suggestion::On),
        ("Nexa, ¿se dice encendé o apagá?", Suggestion::Off),
        ("Nexa, la frase es encendé el escritorio", Suggestion::On),
    ] {
        let outcome = run(text, proposal).await?;
        assert_eq!(outcome["posts"], json!([]));
        assert_eq!(outcome["receipts"], json!([]));
        assert_ne!(outcome["reply"], "Listo.");
    }
    Ok(())
}

#[tokio::test]
async fn dispatch_peak_counts_only_simultaneous_decisions() {
    for limit in [1, 2, 4] {
        let dispatches = Dispatches::default();
        let mut runs = stream::iter(0..8)
            .map(|_| async {
                let _active = dispatches.enter();
                tokio::task::yield_now().await;
            })
            .buffered(limit);
        while runs.next().await.is_some() {}
        assert_eq!(dispatches.active.load(Ordering::Relaxed), 0);
        assert_eq!(dispatches.peak.load(Ordering::Relaxed), limit);
    }
}

#[tokio::test]
#[ignore = "requires synthetic JSONL paths, never production inputs"]
async fn synthetic_voice_decisions() -> Result {
    let input = env::var_os("NEXA_LAB_DECISIONS").ok_or("missing NEXA_LAB_DECISIONS")?;
    let path = env::var_os("NEXA_LAB_RECEIPTS").ok_or("missing NEXA_LAB_RECEIPTS")?;
    let raw = tokio::fs::read_to_string(input).await?;
    run_batch(raw, path.as_ref(), None).await
}

#[tokio::test]
#[ignore = "requires TR1 synthetic fixtures, never production inputs"]
async fn synthetic_voice_transitions() -> Result {
    let initial = transitions::Initial::parse(&env::var("NEXA_LAB_INITIAL")?)?;
    let input = env::var_os("NEXA_LAB_DECISIONS").ok_or("missing NEXA_LAB_DECISIONS")?;
    let path = env::var_os("NEXA_LAB_TRANSITIONS").ok_or("missing NEXA_LAB_TRANSITIONS")?;
    let raw = transitions::read(input.as_ref(), path.as_ref()).await?;
    run_batch(raw, path.as_ref(), Some(initial)).await
}

async fn run_batch(
    raw: String,
    path: &std::path::Path,
    initial: Option<transitions::Initial>,
) -> Result {
    let input_hash = digest(&SHA256, raw.as_bytes());
    let rows = parse(&raw)?;
    let suggestion = match env::var("NEXA_LAB_SUGGESTION").as_deref() {
        Ok("turn_on") => Some(Suggestion::On),
        Ok("turn_off") => Some(Suggestion::Off),
        Err(env::VarError::NotPresent) => None,
        _ => return Err("unknown fixture suggestion".into()),
    };
    let concurrency = match env::var("NEXA_LAB_CONCURRENCY").as_deref() {
        Ok("1") | Err(env::VarError::NotPresent) => 1,
        Ok("2") => 2,
        Ok("4") => 4,
        _ => return Err("invalid fixture concurrency".into()),
    };
    let dispatches = &Dispatches::default();
    let mut runs = stream::iter(rows)
        .map(|r| {
            timeout(Duration::from_secs(30), async move {
                match initial {
                    Some(state) => transitions::run(state, r, suggestion, dispatches).await,
                    None => run_clip(r, suggestion, dispatches).await,
                }
            })
        })
        .buffered(concurrency);
    let mut file = tokio::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .await?;
    while let Some(row) = runs.next().await {
        let mut row = row??;
        // A reused clip ID is not evidence that the ASR outputs matched.
        row["input_sha256"] = json!(input_hash.as_ref());
        row["concurrency"] = json!(concurrency);
        // Running high-water mark. The final row carries the maximum of the run.
        row["max_in_flight"] = json!(dispatches.peak.load(Ordering::Relaxed));
        let mut output = serde_json::to_vec(&row)?;
        output.push(b'\n');
        file.write_all(&output).await?;
    }
    file.flush().await?;
    Ok(())
}
