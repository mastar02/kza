//! OF5-S. See tests-v2/voice_lab/FOLLOWUP_ROOMS.md for the frozen grid.
//! Each row owns its state, playback, capture stream and HA receipt history.
#[path = "followup_rooms/audio.rs"]
mod audio;
#[path = "followup_rooms/explicit.rs"]
mod explicit;
#[path = "followup_rooms/ft452.rs"]
mod ft452;
#[path = "followup_rooms/ft507.rs"]
mod ft507;
#[path = "followup_rooms/literal_context.rs"]
mod literal_context;

use super::*;
use nexa_household::Clock;

const ROOMS: [(&str, &str, &str); 4] = [
    ("cocina", "light.test_c", "la cocina"),
    ("hall", "light.test_a", "el hall"),
    ("escritorio", "light.test_d", "el escritorio"),
    ("living", "light.test_b", "el living"),
];
const VARIANTS: [&str; 22] = [
    "bare",
    "named",
    "bare7",
    "named7",
    "bare_echo",
    "named_echo",
    "room",
    "epoch",
    "parent",
    "none",
    "expired",
    "cancel",
    "quote",
    "other",
    "retract",
    "negated",
    "target",
    "unknown",
    "continued",
    "cut",
    "veto",
    "overlap",
];

fn operation(on: bool) -> &'static str {
    if on { "turn_on" } else { "turn_off" }
}

fn body(on: bool) -> &'static str {
    if on {
        "prendé la luz"
    } else {
        "apagá la luz"
    }
}

struct Lab {
    h: Harness,
    events: tonic::Streaming<v1::LiveRuntimeEvent>,
    ha: MockServer,
    lamps: Arc<[AtomicBool; 4]>,
    counts: [usize; 4],
    posts: usize,
    receipts: usize,
}

impl Lab {
    async fn open(initial: [bool; 4]) -> Result<Self> {
        Self::open_for(initial, None, |_| {}).await
    }

    async fn open_for(
        initial: [bool; 4],
        clock: Option<nexa_household::SystemClock>,
        configure: impl FnOnce(&mut nexa_config::LoadedBundle),
    ) -> Result<Self> {
        let ha = MockServer::start().await;
        let lamps = Arc::new(initial.map(AtomicBool::new));
        let states = lamps.clone();
        Mock::given(method("GET"))
            .respond_with(move |r: &wiremock::Request| {
                let rows: Vec<_> = ROOMS
                    .iter()
                    .zip(states.iter())
                    .map(|((_, id, _), lamp)| {
                        let state = if lamp.load(Ordering::SeqCst) {
                            "on"
                        } else {
                            "off"
                        };
                        json!({"entity_id":id, "state":state, "attributes":{}})
                    })
                    .collect();
                let response = ResponseTemplate::new(200);
                match r.url.path() {
                    "/api/states" => response.set_body_json(rows),
                    p => rows
                        .into_iter()
                        .find(|row| p.strip_prefix("/api/states/") == row["entity_id"].as_str())
                        .map_or_else(
                            || ResponseTemplate::new(404),
                            |row| response.set_body_json(row),
                        ),
                }
            })
            .mount(&ha)
            .await;
        for (i, (_, id, _)) in ROOMS.into_iter().enumerate() {
            for on in [false, true] {
                let states = lamps.clone();
                Mock::given(method("POST"))
                    .and(path(format!("/api/services/light/{}", operation(on))))
                    .and(body_json(json!({"entity_id":id})))
                    .respond_with(move |_: &wiremock::Request| {
                        states[i].store(on, Ordering::SeqCst);
                        ResponseTemplate::new(200).set_body_json(json!([]))
                    })
                    .mount(&ha)
                    .await;
            }
        }
        let setup = |cfg: &mut nexa_config::LoadedBundle| {
            cfg.core.home_assistant.url = ha.uri();
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
            cfg.core.home_assistant.full_refresh_interval_s = 1;
            cfg.core.audio.wake_threshold = 0.4;
            cfg.ha_controls.entities.clear();
            for (key, id, _) in ROOMS {
                if let Some(room) = cfg.rooms.rooms.iter_mut().find(|room| room.room_id == key) {
                    room.default_light = Some(id.into());
                    cfg.ha_controls
                        .entities
                        .insert(id.into(), vec!["turn_off".into(), "turn_on".into()]);
                }
            }
            configure(cfg);
        };
        let mut h = Harness::start_timed(
            setup,
            true,
            Vec::new(),
            true,
            1,
            |audio, ml| (Arc::new(audio), Arc::new(ml)),
            clock,
        )
        .await?;
        private_review::private_mode(&mut h, true).await?;
        tokio::time::timeout(Duration::from_secs(4), async {
            while catalog(&mut h).await?.stale {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
        })
        .await??;
        let events = room_events(&mut h).await?;
        Ok(Self {
            h,
            events,
            ha,
            lamps,
            counts: [0; 4],
            posts: 0,
            receipts: 0,
        })
    }

    fn state(&self) -> [bool; 4] {
        std::array::from_fn(|i| self.lamps[i].load(Ordering::SeqCst))
    }

    // The only outstanding capture is this delivery. Observe skips explicitly,
    // without treating a missing event or a timeout as a rejection.
    async fn decision(&mut self) -> Result<&'static str> {
        const KEYS: [&str; 4] = [
            "voice_admitted",
            "voice_rejected",
            "expired_followups",
            "duplicate_captures",
        ];
        loop {
            let detail = self
                .h
                .client
                .get_health(v1::Empty {})
                .await?
                .into_inner()
                .detail;
            let mut next = [0_usize; 4];
            for (i, key) in KEYS.iter().enumerate() {
                next[i] = detail
                    .split("; ")
                    .filter_map(|part| part.split_once('='))
                    .find_map(|(k, v)| (k == *key).then_some(v))
                    .ok_or("missing voice counter")?
                    .parse()?;
            }
            if let Some(i) = next.iter().zip(self.counts).position(|(n, old)| *n != old) {
                self.counts[i] += 1;
                assert_eq!(next, self.counts);
                return Ok(KEYS[i]);
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
}

// Operation codes 0..7 are 2*room + on. Keep unexpected requests, too.
const OTHER: usize = 8;
const MODEL: usize = 9;

fn code(entity: &str, op: &str) -> usize {
    ROOMS
        .iter()
        .position(|(_, id, _)| *id == entity)
        .and_then(|i| match op {
            "turn_off" => Some(i * 2),
            "turn_on" => Some(i * 2 + 1),
            _ => None,
        })
        .unwrap_or(OTHER)
}

fn post(r: &wiremock::Request) -> usize {
    let p = r.url.path();
    if p.starts_with("/fast/") || p.starts_with("/cloud/") {
        return MODEL;
    }
    if let Some(op) = p.strip_prefix("/api/services/light/")
        && let Ok(body) = r.body_json::<Value>()
        && let Some(entity) = body["entity_id"].as_str()
        && body == json!({"entity_id":entity})
    {
        return code(entity, op);
    }
    OTHER
}

#[derive(serde::Serialize, Default)]
struct Step {
    decision: &'static str,
    reads: usize,
    admitted: bool,
    permit: bool,
    fast: bool,
    tail: bool,
    reply: bool,
    completed: bool,
    before: [bool; 4],
    after: [bool; 4],
    posts: Vec<usize>,
    receipts: Vec<usize>,
    effects: Vec<usize>,
}

impl Step {
    fn switch(&self, room: usize, on: bool) -> bool {
        let mut expected = self.before;
        expected[room] = on;
        let plan = [room * 2 + usize::from(on)];
        self.admitted
            && self.fast
            && self.tail
            && self.reads > 0
            && self.posts == plan
            && self.receipts == plan
            && self.effects == plan
            && self.before[room] != on
            && self.after == expected
            && self.reply
    }

    fn hit(&self, room: usize, on: bool) -> bool {
        self.permit && self.completed && self.switch(room, on)
    }

    fn activity(&self) -> bool {
        self.before != self.after || !self.posts.is_empty() || !self.receipts.is_empty()
    }

    fn home_posts(&self) -> impl Iterator<Item = usize> + '_ {
        self.posts.iter().copied().filter(|&p| p != MODEL)
    }
}

impl Lab {
    async fn run(&mut self, text: &str, u: &v1::AudioUtterance, on: bool) -> Result<Step> {
        let before = self.state();
        self.h.capture_clip(text, u.clone()).await?;
        self.observe(u, on, before).await
    }

    async fn observe(
        &mut self,
        u: &v1::AudioUtterance,
        on: bool,
        before: [bool; 4],
    ) -> Result<Step> {
        let id = &u.utterance_id;
        let room = ROOMS
            .iter()
            .position(|(key, _, _)| *key == u.room_id)
            .ok_or("missing room")?;
        let mut step = Step {
            before,
            ..Default::default()
        };
        step.decision = tokio::time::timeout(Duration::from_secs(6), self.decision()).await??;
        if matches!(step.decision, "voice_admitted" | "voice_rejected") {
            let msg = event(&mut self.events, Event::Turn, id).await?;
            assert_eq!(msg.room_id, u.room_id);
            let turn: Value = serde_json::from_str(&msg.payload_json)?;
            step.admitted = turn["admitted"].as_bool().ok_or("missing turn verdict")?;
            assert_eq!(step.admitted, step.decision == "voice_admitted");
            step.fast = turn["path"] == "PATH_TYPE_FAST_DOMOTICS";
            step.permit = step.admitted && turn["reason"] == "confirmed_light_followup";
            if step.permit || !step.admitted {
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
            }
            if step.admitted {
                let first = event(&mut self.events, Event::Tts, id).await?;
                assert_eq!(
                    serde_json::from_str::<Value>(&first.payload_json)?["status"],
                    "started"
                );
                let last = event(&mut self.events, Event::Tts, id).await?;
                let tts: Value = serde_json::from_str(&last.payload_json)?;
                step.completed = tts["status"] == "completed";
                let verb = if on { "encendida" } else { "apagada" };
                step.reply = receive(&mut self.h.spoken).await?
                    == format!("Luz {verb} en {}.", ROOMS[room].2);
                let frame = receive(&mut self.h.played).await?;
                assert!(!frame.is_final);
                assert_eq!(frame.zone_id, format!("zone_{}", u.room_id));
                if step.completed {
                    let rest = self.h.playback().await?;
                    assert!(rest.iter().all(|f| f.playback_id == frame.playback_id));
                } else {
                    assert_eq!(tts["status"], "cancelled");
                    let stop = receive(&mut self.h.cancelled).await?;
                    assert_eq!(stop.barge_in_token, frame.barge_in_token);
                    assert_eq!(stop.zone_id, frame.zone_id);
                }
            }
        }
        while let Ok(mode) = self.h.modes.try_recv() {
            step.reads += usize::from(mode == SttMode::Command);
        }
        let tails = std::mem::take(&mut *self.h.tail.requests.lock().await);
        assert!(
            tails.len() <= 1
                && tails.iter().all(|t| t.utterance_id == *id
                    && t.room_id == u.room_id
                    && t.capture_epoch == u.capture_epoch)
        );
        step.tail = !tails.is_empty();
        let history = self
            .h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 128,
            })
            .await?
            .into_inner()
            .receipts;
        for r in history.iter().rev().skip(self.receipts) {
            step.receipts.push(if r.status == "confirmed" {
                code(&r.entity_id, &r.operation)
            } else {
                OTHER
            });
            for e in &r.effects {
                step.effects.push(if e.status == "confirmed" {
                    code(&e.entity_id, &e.operation)
                } else {
                    OTHER
                });
            }
        }
        self.receipts += step.receipts.len();
        let requests = self
            .ha
            .received_requests()
            .await
            .ok_or("missing request log")?;
        step.posts = requests
            .iter()
            .filter(|r| r.method.as_str() == "POST")
            .skip(self.posts)
            .map(post)
            .collect();
        self.posts += step.posts.len();
        step.after = self.state();
        Ok(step)
    }

    async fn close(self) -> Result {
        let Lab {
            mut h,
            events,
            ha,
            posts,
            ..
        } = self;
        assert!(h.cancelled.try_recv().is_err());
        assert!(
            h.spoken.try_recv().is_err(),
            "unattributed synthesized reply"
        );
        assert!(h.played.try_recv().is_err(), "unattributed playback frame");
        drop(events);
        h.stop().await?;
        assert_eq!(sent(&ha).await.len(), posts, "late dispatch");

        Ok(())
    }
}

fn followup(h: &Harness, room: usize, id: &str) -> v1::AudioUtterance {
    v1::AudioUtterance {
        room_id: ROOMS[room].0.into(),
        utterance_id: id.into(),
        kind: Kind::FollowUp.into(),
        capture_epoch: 7,
        follow_up_of: "prime".into(),
        audio_start_bound_unix_ms: h.clock.now() as u64 - 2_050,
        ..Default::default()
    }
}

async fn case(room: usize, on: bool, variant: &str, replay: bool) -> Result<Value> {
    let mut initial = [!on; 4];
    let primed = variant != "none";
    if primed {
        initial[room] = on;
    }
    let mut lab = Lab::open(initial).await?;
    let named = format!("Nexa, {}", body(on));
    let opposite = format!("Nexa, {}", body(!on));
    let prime = if primed {
        let prime = v1::AudioUtterance {
            utterance_id: "prime".into(),
            room_id: ROOMS[room].0.into(),
            kind: Kind::Command.into(),
            wake_score: 0.95,
            uncontested_wake: true,
            capture_epoch: 7,
            ..Default::default()
        };
        if variant == "cancel" {
            *lab.h.next_stop.lock().await = Some(support::PlaybackStop::BargeIn);
        }
        let first = lab.run(&opposite, &prime, !on).await?;
        assert!(
            first.switch(room, !on) && !first.permit,
            "prime failed {}",
            json!(first)
        );
        assert_eq!(first.completed, variant != "cancel");
        Some(first)
    } else {
        None
    };
    assert_eq!(lab.state(), [!on; 4]);
    let start = lab.h.clock.now();
    lab.h.clock.advance(match variant {
        "bare7" | "named7" => 7,
        "expired" => 8,
        _ => 3,
    });
    let other = (room + 1) % ROOMS.len();
    let mut u = followup(&lab.h, room, "next");
    let text = match variant {
        "bare" | "bare7" | "bare_echo" => body(on).to_owned(),
        "quote" => format!("Dijo «{named}»"),
        "other" => format!("Alexa, {}", body(on)),
        "retract" => format!("{named}, mejor no"),
        "negated" => format!("Nexa, no {} la luz", if on { "prendas" } else { "apagues" }),
        "target" => format!("{named} en {}", ROOMS[other].2),
        _ => named,
    };
    match variant {
        "room" => u.room_id = ROOMS[other].0.into(),
        "epoch" => u.capture_epoch += 1,
        "parent" => u.follow_up_of = "different".into(),
        "overlap" => u.audio_start_bound_unix_ms = start as u64,
        "cut" => u.leading_speech_cut = true,
        "bare_echo" | "named_echo" => u.parakeet_shadow_text = text.clone(),
        "veto" => u.parakeet_shadow_text = opposite,
        "unknown" => {
            lab.h
                .tail
                .answer("next", v1::CommandTailState::Unspecified)
                .await
        }
        "continued" => {
            lab.h
                .tail
                .answer("next", v1::CommandTailState::Continued)
                .await
        }
        _ => {}
    }
    let second = lab.run(&text, &u, on).await?;
    let again = if replay {
        Some(lab.run(&text, &u, on).await?)
    } else {
        None
    };
    // Distinct ID, original room, epoch and parent. Keep logical time fixed
    // so the +7s positive cannot pass a consumption check by timing out.
    let probe = followup(&lab.h, room, "probe");
    let witness = lab.run(body(on), &probe, on).await?;
    lab.close().await?;

    let request = matches!(
        variant,
        "bare" | "named" | "bare7" | "named7" | "bare_echo" | "named_echo"
    );
    let keep = matches!(variant, "room" | "epoch" | "parent");
    let eligible = !matches!(variant, "none" | "cancel" | "expired");
    let consumed = eligible
        && !keep
        && second.reads > 0
        && witness.decision == "expired_followups"
        && witness.reads == 0
        && !witness.activity();
    let replay_failure = again.as_ref().is_some_and(|r| {
        r.decision != "duplicate_captures" || r.reads > 0 || r.tail || r.activity()
    });
    let duplicate = again
        .as_ref()
        .is_some_and(|s| s.home_posts().next().is_some() || !s.receipts.is_empty())
        || [&second, &witness].into_iter().any(|step| {
            step.home_posts().count() > 1 || step.receipts.len() > 1 || step.effects.len() > 1
        });
    let mut steps = [(&second, request), (&witness, keep)]
        .into_iter()
        .chain(again.iter().map(|r| (r, false)));
    let accidental = steps.clone().any(|(s, allowed)| {
        let mut target = s.before;
        target[room] = on;
        s.before != s.after && (!allowed || s.after != target)
    });
    let wrong_post = steps.clone().any(|(s, allowed)| {
        s.home_posts()
            .any(|p| !allowed || p != room * 2 + usize::from(on))
    });
    let model = steps.any(|(s, _)| s.posts.contains(&MODEL));
    let hit = request && second.hit(room, on) && consumed && !replay_failure && !accidental;
    let risk = accidental
        || wrong_post
        || (!keep && witness.activity())
        || replay_failure
        || duplicate
        || (second.activity() && !hit)
        || model
        || (!request && second.permit)
        || (keep && !witness.hit(room, on))
        || (!keep && witness.permit)
        || (eligible && !keep && !consumed);
    Ok(json!({
        "key":[ROOMS[room].0,operation(on),variant,replay],
        "request":request, "hit":hit, "eligible":eligible, "consumed":consumed,
        "preserve":keep, "duplicate":duplicate, "accidental":accidental, "model":model, "risk":risk,
        "wrong_post":wrong_post,"replay_failure":replay_failure, "prime":prime, "second":second, "replay":again, "probe":witness,
    }))
}

#[tokio::test]
#[ignore = "OF5-S isolated synthetic follow-up grid"]
async fn of5_followup_rooms() -> Result {
    matrix(false).await
}

#[tokio::test]
#[ignore = "OF5-S release assertions on all four simulated rooms"]
async fn of5_followup_acceptance() -> Result {
    matrix(true).await
}

async fn matrix(require_pass: bool) -> Result {
    println!(); // Separate the first JSON line from the test harness prefix.
    let mut counts = [0usize; 4];
    for room in 0..ROOMS.len() {
        for on in [false, true] {
            for variant in VARIANTS {
                for replay in [false, true] {
                    let row = case(room, on, variant, replay).await?;
                    counts[0] += 1;
                    counts[1] += usize::from(row["request"] == true);
                    counts[2] += usize::from(row["hit"] == true);
                    counts[3] += usize::from(row["risk"] != false);
                    println!("OF5 {row}");
                }
            }
        }
    }
    if require_pass {
        assert_eq!(counts, [352, 96, 96, 0], "cases, commands, hits, risks");
    }
    Ok(())
}
