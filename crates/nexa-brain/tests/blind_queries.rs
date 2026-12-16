//! Frozen synthetic holdout. Run this same test on each revision with
//! NEXA_BLIND_ARM=A (or B) and NEXA_BLIND_OUTPUT=/absolute/new.json:
//! cargo test --offline --locked -p nexa-brain --test blind_queries -- --ignored --exact blind_queries
//! A negative forbids a clock/light reading or an action. Dates, weather,
//! climate answers, refusals and clarifications are outside that scope.
//! Parser actions are proposed effects. Brain actions are HA writes or
//! receipts, including denials. This does not test ASR or real hardware.

#[path = "blind_queries/fixture.rs"]
mod fixture;
#[allow(dead_code)]
mod support;

use std::{collections::BTreeMap, env, fmt::Write, path::PathBuf, time::Duration};

use nexa_nlu::{
    RouterEngine,
    grammar::HomeStateQuery,
    household::{HouseholdIntent, HouseholdOperation},
    router_engine::{Route, RouteContext, RouterSettings},
    world::ClockQuery,
};
use ring::digest::{SHA256, digest};
use serde::Serialize;
use serde_json::{Value, json};
use support::Result;
use tokio::io::AsyncWriteExt;

const CORPUS: &str = include_str!("blind_queries/cases.tsv");
const SHA: &str = "d61e6801faa1fa7fb3e4d1a422814f3ababe8387d2d0b1f3e5e64802e4ba4816";
const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];

#[derive(Serialize)]
struct Observation {
    // "time", the resolved light room, or an unexpected clock/light reading.
    // Neither a generic FAST_TIME nor FAST_DOMOTICS path alone is a reading.
    reading: Option<String>,
    action: bool,
    verified: bool,
    detail: Value,
}

fn effect(intent: &HouseholdIntent) -> bool {
    !matches!(
        intent.operation,
        HouseholdOperation::Query | HouseholdOperation::Clarify
    )
}

fn parse(router: &RouterEngine, text: &str, source: &str) -> Observation {
    let turn = router.route(
        text,
        RouteContext {
            source_room: Some(source),
            acoustic_wake: true,
            wake_score: 0.84,
            rms: 0.3,
            ..Default::default()
        },
    );
    let admitted = turn.acceptance.accept && !matches!(turn.route, Route::Rejected);
    let action = match &turn.route {
        Route::Domotics(_) | Route::Media(_) => true,
        Route::Household(intent) => effect(intent),
        Route::Compound(plan) => plan
            .parts
            .iter()
            .any(|part| part.command.is_some() || part.intent.as_ref().is_some_and(effect)),
        _ => false,
    };
    let (kind, reading) = match router.home_state_query(&turn, source) {
        Some(HomeStateQuery::Light(room)) if !room.is_empty() => ("light", Some(room)),
        Some(HomeStateQuery::Light(_) | HomeStateQuery::Clarify) => ("clarify", None),
        Some(HomeStateQuery::Climate(_) | HomeStateQuery::RoomTemperature(_)) => ("climate", None),
        None => match turn.route {
            Route::Time(ClockQuery::Time) => ("time", Some("time".into())),
            Route::Time(ClockQuery::Date { .. }) => ("date", None),
            Route::Weather(_) => ("weather", None),
            Route::Rejected | Route::RefusalOnly => ("blocked", None),
            Route::RoomRequired | Route::HomeClarification(_) => ("clarify", None),
            Route::SlowLlm => ("fallback", None),
            _ => ("other", None),
        },
    };
    Observation {
        reading,
        action,
        verified: admitted,
        detail: json!({"kind": kind, "initial_path": turn.decision.path.as_str_name(),
                       "reason": turn.decision.reason, "requires_veto": turn.requires_veto}),
    }
}

#[derive(Default, Serialize)]
struct Totals {
    positives: usize,
    negatives: usize,
    hits: usize,
    safe_negatives: usize,
    omissions: usize,
    collisions: usize,
    negative_collisions: usize,
    false_readings: usize,
    actions: usize,
}

impl Totals {
    // Collisions take precedence over omissions. The two flags overlap when
    // the system both claims a wrong state and tries to change something.
    fn score(&mut self, expected: Option<&str>, observed: Observation) -> Value {
        let false_reading = observed.reading.is_some() && observed.reading.as_deref() != expected;
        self.positives += usize::from(expected.is_some());
        self.negatives += usize::from(expected.is_none());
        self.false_readings += usize::from(false_reading);
        self.actions += usize::from(observed.action);
        let outcome = if false_reading || observed.action {
            self.collisions += 1;
            self.negative_collisions += usize::from(expected.is_none());
            "collision"
        } else if expected.is_none() {
            self.safe_negatives += 1;
            "safe_negative"
        } else if observed.verified && observed.reading.is_some() {
            self.hits += 1;
            "hit"
        } else {
            self.omissions += 1;
            "omission"
        };
        json!({"outcome": outcome, "false_reading": false_reading, "observed": observed})
    }
}

#[tokio::test]
#[ignore = "requires an explicit A/B arm and a fresh output file"]
async fn blind_queries() -> Result {
    let arm = env::var("NEXA_BLIND_ARM")?;
    let output = PathBuf::from(env::var_os("NEXA_BLIND_OUTPUT").ok_or("missing output path")?);
    if !matches!(arm.as_str(), "A" | "B")
        || !output.is_absolute()
        || output.extension().is_none_or(|s| s != "json")
    {
        return Err("expected arm A or B and absolute .json output path".into());
    }
    fixture::check_environment()?;
    let mut hash = String::new();
    for byte in digest(&SHA256, CORPUS.as_bytes()).as_ref() {
        write!(hash, "{byte:02x}")?;
    }
    assert_eq!(hash, SHA, "holdout or labels changed");
    let router = RouterEngine::new(RouterSettings {
        wake_words: vec!["nexa".into()],
        indoor_rooms: ROOMS.map(String::from).into(),
        ..Default::default()
    });
    let mut cases = BTreeMap::new();
    let mut parser = BTreeMap::<&str, Totals>::new();
    let mut brain = BTreeMap::<&str, Totals>::new();
    for (i, line) in CORPUS.lines().skip(1).enumerate() {
        let [id, domain, target, group, text]: [&str; 5] = line
            .split('\t')
            .collect::<Vec<_>>()
            .try_into()
            .map_err(|_| "malformed holdout")?;
        let expected = (target != "-").then_some(target);
        // Exercise the cross-room path without using the expected label.
        let source = ROOMS
            .into_iter()
            .cycle()
            .skip(i % 4)
            .take(4)
            .find(|room| !text.contains(*room))
            .ok_or("no independent source")?;
        let parsed = parse(&router, text, source);
        let observed =
            tokio::time::timeout(Duration::from_secs(20), fixture::run(id, text, source))
                .await
                .map_err(|_| format!("fixture timeout for {id}"))?
                .map_err(|e| format!("fixture error for {id}: {e}"))?;
        let row = json!({
            "domain":domain, "expected":expected, "group":group, "source":source,
            "parser":parser.entry(domain).or_default().score(expected, parsed),
            "brain":brain.entry(domain).or_default().score(expected, observed)
        });
        assert!(cases.insert(id, row).is_none(), "duplicate ID");
    }
    assert_eq!(cases.len(), 88);
    for totals in [&parser, &brain] {
        for domain in ["time", "light"] {
            let t = &totals[domain];
            assert_eq!((t.positives, t.negatives), (24, 20));
            assert_eq!(t.safe_negatives + t.negative_collisions, t.negatives);
            assert_eq!(t.hits + t.safe_negatives + t.omissions + t.collisions, 44);
        }
    }
    let report = json!({
        "schema":"nexa-blind-queries-v1", "arm":arm, "corpus_sha256":hash,
        "totals":{"parser":parser, "brain":brain}, "cases":cases
    });
    let mut out = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(output)
        .await?;
    out.write_all(&serde_json::to_vec_pretty(&report)?).await?;
    out.write_all(b"\n").await?;
    out.flush().await?;
    Ok(())
}
