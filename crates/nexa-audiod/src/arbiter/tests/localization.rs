//! Observe the real public result and the private trace independently.
use super::*;
use serde_json::{Value, json};
use std::io::Write;
use tracing::Level;

// With just one dispatch, tracing-core 0.1.36 registers a new callsite
// against the emitting thread's default. An unrelated election with no
// subscriber can cache Interest::never despite our scoped subscriber.
// Run each assertion body exactly once, with its own callsite cache.
fn isolated(name: &str, check: impl FnOnce()) {
    const CHILD: &str = "NEXA_TEST_SOURCE_TRACE";
    let (_, module) = module_path!().split_once("::").unwrap();
    let case = format!("{module}::{name}");
    let done = format!("{CHILD}={case}");
    if let Some(selected) = std::env::var_os(CHILD) {
        assert_eq!(selected, std::ffi::OsStr::new(&case));
        check();
        println!("{done}");
        return;
    }

    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .env_clear()
        .env(CHILD, &case)
        .args(["--exact", &case, "--nocapture"])
        .output()
        .unwrap();
    // libtest also exits successfully when an exact filter matches no test.
    assert!(
        result.status.success() && String::from_utf8_lossy(&result.stdout).contains(&done),
        "{result:?}"
    );
}

macro_rules! isolated_test {
    ($name:ident, $check:ident) => {
        #[test]
        fn $name() {
            isolated(stringify!($name), $check);
        }
    };
}

#[derive(Clone)]
struct Log {
    bytes: Arc<Mutex<Vec<u8>>>,
    arbiter: WakeArbiter,
}

impl Write for Log {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        assert!(
            self.arbiter.state.try_lock().is_ok(),
            "trace under election lock"
        );
        self.bytes.lock().unwrap().write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn capture(level: Level, f: impl FnOnce(&WakeArbiter, Instant)) -> Vec<Value> {
    let arbiter = WakeArbiter::default();
    let bytes = Arc::new(Mutex::new(Vec::new()));
    let log = Log {
        bytes: bytes.clone(),
        arbiter: arbiter.clone(),
    };
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_max_level(level)
        .without_time()
        .with_target(false)
        .with_writer(move || log.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || f(&arbiter, Instant::now()));
    let data = bytes.lock().unwrap();
    serde_json::Deserializer::from_slice(&data)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .collect()
}

fn expect(level: &str, cause: &str, counts: [u8; 5]) -> Value {
    let [peers, voices, unvoiced, rejected, missing] = counts;
    json!({"level": level, "fields": {
        "message": "wake source evidence", "cause": cause, "peers": peers,
        "voiced_peers": voices, "unvoiced_peers": unvoiced,
        "rejected_peers": rejected, "unaccounted_peers": missing,
    }})
}

fn winner(claim: WakeClaim, at: Instant, alone: bool, ambiguous: bool) {
    let (verdict, pending, actual) = claim.finish_capture(0., at, true);
    assert!(pending.is_none());
    assert_eq!(verdict, ArbitrationOutcome::Won);
    assert_eq!(actual, SourceEvidence { alone, ambiguous });
}

isolated_test!(
    a_fifteen_four_one_election_reports_partial_voice_in_either_order,
    partial_voice
);
fn partial_voice() {
    for yielded in [false, true] {
        let rows = capture(Level::INFO, |arb, t| {
            let lead = voiced(arb, "source_marker", t, 0.15);
            let mid = voiced(arb, "other_marker", t, 0.04);
            let far = arb.begin("private_marker", t, 0.97, 0.01);
            for vad in [0.95, 0.95, 0.49, 0.95, 0.95] {
                far.observe_frame(0.01, vad, 0.01);
            }
            let mut peers = Some([mid, far]);
            if yielded {
                for peer in peers.take().unwrap() {
                    assert!(matches!(
                        peer.finish(0., t),
                        ArbitrationOutcome::Yielded { .. }
                    ));
                }
            }
            winner(lead, t, false, true);
            drop(peers);
        });
        assert_eq!(rows, [expect("INFO", "peer_unvoiced", [2, 1, 1, 0, 0])]);
    }
}

isolated_test!(
    an_unfinished_peer_only_reports_the_cause_and_counts,
    unfinished_lead
);
fn unfinished_lead() {
    for (initial, label) in [(0.02, "unfinished_lead"), (0.07, "narrow_lead")] {
        let rows = capture(Level::INFO, |arb, t| {
            let lead = voiced(arb, "source_marker", t, 0.08);
            let peer = voiced(arb, "other_marker", t, initial);
            for level in [0.12, 0.11] {
                peer.observe_frame(level, 0.91, 0.01);
            }
            winner(lead, t, false, true);
            assert!(matches!(
                peer.finish(0.12, t),
                ArbitrationOutcome::Yielded { .. }
            ));
        });
        assert_eq!(rows, [expect("INFO", label, [1, 1, 0, 0, 0])]);
    }
}

isolated_test!(
    only_normal_ambiguous_wins_appear_at_info_and_no_voice_levels_escape,
    event_levels
);
fn event_levels() {
    for (room, peer, label, ambiguous) in [
        (0.08, 0., "solo", false),
        (0.08, 0.03, "clear_lead", false),
        (0.08, 0.08, "voice_tie", true),
        (0.08, 0.07, "narrow_lead", true),
        (0., 0.03, "winner_unvoiced", true),
    ] {
        for level in [Level::INFO, Level::DEBUG] {
            let rows = capture(level, |arb, t| {
                let lead = if room == 0. {
                    // The two-room fallback can select a raw peak with no
                    // sustained voice. This is not proof about its room.
                    arb.begin("private_marker", t, 0.8, 0.12)
                } else {
                    voiced(arb, "private_marker", t, room)
                };
                let other = (peer != 0.).then(|| voiced(arb, "other_marker", t, peer));
                winner(lead, t, peer == 0., ambiguous);
                drop(other);
            });
            if !ambiguous && level == Level::INFO {
                assert!(rows.is_empty());
            } else {
                let n = u8::from(peer != 0.);
                assert_eq!(
                    rows,
                    [expect(
                        if ambiguous { "INFO" } else { "DEBUG" },
                        label,
                        [n, n, 0, 0, 0]
                    )]
                );
            }
        }
    }
}

isolated_test!(
    dropped_rejected_and_replaced_claims_never_supply_localization,
    retired_peers
);
fn retired_peers() {
    for (exit, reason, counts) in [
        ("drop", "peer_unaccounted", [1, 0, 0, 0, 1]),
        ("silent", "peer_rejected", [1, 0, 0, 1, 0]),
        ("incomplete", "peer_rejected", [1, 0, 0, 1, 0]),
        ("return", "peer_unaccounted", [2, 1, 0, 0, 1]),
        ("many", "peer_unaccounted", [4, 0, 0, 0, 4]),
    ] {
        let rows = capture(Level::INFO, |arb, t| {
            let lead = voiced(arb, "source", t, 0.09);
            let peer = arb.begin("peer", t, 0.9, 0.01);
            match exit {
                "silent" => peer.reject_silence(),
                "incomplete" => peer.reject_endpoint(),
                _ => drop(peer),
            }
            if exit == "many" {
                for _ in 0..12 {
                    drop(arb.begin("peer", t, 0.9, 0.01));
                }
            }
            let resumed = (exit == "return")
                .then(|| voiced(arb, "peer", t + Duration::from_millis(320), 0.02));
            winner(lead, t + Duration::from_secs(1), false, true);
            drop(resumed);
        });
        assert_eq!(rows, [expect("INFO", reason, counts)], "{exit}");
    }
}

isolated_test!(
    recovery_is_restricted_debug_only_and_never_claims_measured_voices,
    recovery
);
fn recovery() {
    for level in [Level::INFO, Level::DEBUG] {
        let rows = capture(level, |arb, t| {
            let (loud, hold) = competing_pair(arb, t);
            loud.reject_silence();
            assert_eq!(
                hold.poll(t + Duration::from_secs(2), false),
                Some(ArbitrationOutcome::Won)
            );
        });
        if level == Level::INFO {
            assert!(rows.is_empty());
        } else {
            assert_eq!(
                rows,
                [json!({"level":"DEBUG","fields":{
                    "message":"wake source evidence", "cause":"restricted_recovery", "peers":1
                }})]
            );
        }
    }
}

isolated_test!(
    only_the_decisive_prefix_veto_changes_the_reported_cause,
    prefix_causes
);
fn prefix_causes() {
    for (earlier, overflow, prior, cause) in [
        (2., false, "", "clear_lead"),
        (8., false, "", "voiced_prefix"),
        (2., true, "", "prefix_overflow"),
        (8., true, "", "voiced_prefix"),
        (8., false, "narrow", "narrow_lead"),
        (8., false, "pending", "unfinished_lead"),
        (8., true, "replaced", "replaced_voice"),
    ] {
        let ambiguous = cause != "clear_lead";
        for yielded in [false, true] {
            if yielded && prior == "pending" {
                continue; // an unfinished pair only exists in a live peer
            }
            let rows = capture(Level::DEBUG, |arb, t| {
                let at = t + Duration::from_millis(240);
                let lead = voiced(arb, "private_marker", at, 0.04);
                let peer = arb.begin_with_floor(
                    "other_marker",
                    FrameTime::new(at, at).with_preroll(Some((t, t + Duration::from_millis(160)))),
                    0.75,
                    0.02,
                    VoiceLead {
                        open: [8.; 2],
                        earlier,
                    },
                    1.,
                );
                for _ in 0..3 {
                    peer.observe_frame(if prior == "narrow" { 0.03 } else { 0.02 }, 0.95, 0.01);
                }
                if prior == "pending" {
                    for _ in 0..2 {
                        peer.observe_frame(0.08, 0.95, 0.01);
                    }
                }
                // Saturation itself is exercised in trigger_phase::drain.
                // Isolate how a lost observation is reported on this wire.
                if overflow {
                    let mut state = arb.state.lock().unwrap();
                    let claim = state.claims.iter_mut().find(|c| c.id == lead.id).unwrap();
                    claim.pending_earlier = None;
                    if prior == "replaced" {
                        claim.replaced = None;
                    }
                }
                if yielded {
                    assert!(matches!(
                        peer.finish(0., at),
                        ArbitrationOutcome::Yielded { .. }
                    ));
                }
                winner(lead, at, false, ambiguous);
            });
            let level = if ambiguous { "INFO" } else { "DEBUG" };
            assert_eq!(rows, [expect(level, cause, [1, 1, 0, 0, 0])]);
        }
    }
}
