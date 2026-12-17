//! Consumers of the sealed PR5-A cache. Keep policy comparisons in
//! separate tests here, outside the producer and its inventory.
use super::*;

#[tokio::test(flavor = "current_thread")]
async fn four_independent_consumers_drain_the_same_trace_through_the_final_frame() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let (input, motion) = super::super::tests::fixture();
    tokio::time::timeout(
        Duration::from_secs(5),
        consume(
            std::array::from_fn(|_| input.clone()),
            [&motion; 4],
            [3, 1, 2, 0],
        ),
    )
    .await
    .unwrap();
}

use crate::{ROOMS, Service, StreamExt, UtteranceKind};
use nexa_proto::v1::MicrophoneRoomStatus;
use tracing_subscriber::layer::SubscriberExt;

#[path = "pipeline/approval.rs"]
mod approval;
#[path = "pipeline/arrival.rs"]
mod arrival;
#[path = "pipeline/noise.rs"]
mod noise;
#[path = "pipeline/witness.rs"]
mod witness;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Policy {
    Desk,
    AllPr3,
    AllPr4,
    DeskPr4,
    AllPr6r,
    AllPr6d,
}

const POLICIES: [Policy; 4] = [
    Policy::Desk,
    Policy::AllPr3,
    Policy::AllPr4,
    Policy::DeskPr4,
];

impl Policy {
    fn tempo(self, room: usize) -> bool {
        room == 0
            || matches!(
                self,
                Self::AllPr3 | Self::AllPr4 | Self::AllPr6r | Self::AllPr6d
            )
    }

    fn arbiter(self) -> WakeArbiter {
        match self {
            Self::Desk => WakeArbiter::default(),
            Self::AllPr3 => WakeArbiter::synthetic_secondary(),
            Self::DeskPr4 | Self::AllPr4 => WakeArbiter::synthetic_room_veto(),
            Self::AllPr6r => WakeArbiter::synthetic_room_contrast(false),
            Self::AllPr6d => WakeArbiter::synthetic_room_contrast(true),
        }
    }
}

fn slot(room: &str) -> usize {
    ROOMS.iter().position(|&name| name == room).unwrap()
}

async fn settle(service: &Service, watch: &witness::Watch) -> Vec<MicrophoneRoomStatus> {
    let start = Instant::now();
    loop {
        let status = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(status.microphones.len(), 4);
        if watch.0.lock().unwrap().ready(&status.microphones)
            || start.elapsed() >= Duration::from_millis(1850)
        {
            return status.microphones;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

struct Channels<'a> {
    inputs: Arc<[Input; 4]>,
    motions: [&'a Motion; 4],
}

impl<'a> Channels<'a> {
    fn rotate(inputs: &[Input; 4], motions: [&'a Motion; 4], rotation: usize) -> Self {
        let role = |room: usize| (room + 4 - rotation) % 4;
        let motions = std::array::from_fn(|room| motions[role(room)]);
        let inputs = std::array::from_fn(|room| {
            let mut input = inputs[role(room)].clone();
            motions[room].bind(&mut input);
            input
        });
        Self {
            inputs: Arc::new(inputs),
            motions,
        }
    }

    async fn trial(&self, policy: Policy, order: [usize; 4]) -> Value {
        let service = simulated_service();
        let mut events = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
            .await
            .unwrap()
            .into_inner();
        let watch = witness::Watch::default();
        let _scope =
            tracing::subscriber::set_default(tracing_subscriber::registry().with(watch.clone()));
        let calls = approval::Calls::default();
        let verifier = Arc::new(SharedShadow::new(approval::Approve {
            calls: calls.clone(),
            inputs: self.inputs.clone(),
        }));
        let arbiter = policy.arbiter();
        let audits: [Audit; 4] = std::array::from_fn(|_| Audit::default());
        let mut drivers: [Driver; 4] = std::array::from_fn(|room| {
            let input = self.inputs[room].clone();
            if policy.tempo(room) {
                Driver::spawn_with(
                    room,
                    input,
                    service.clone(),
                    arbiter.clone(),
                    |primary| self.motions[room].playback(primary, audits[room].clone()),
                    verifier.clone(),
                )
            } else {
                Driver::spawn_with(
                    room,
                    input,
                    service.clone(),
                    arbiter.clone(),
                    std::convert::identity,
                    verifier.clone(),
                )
            }
        });
        for driver in &mut drivers {
            assert_eq!(driver.ready.recv().await, Some(0));
        }
        let start = Instant::now();
        for frame in 0..self.motions[0].vad.len() {
            watch.0.lock().unwrap().frame = frame;
            for room in order {
                drivers[room].advance(frame, false).await;
            }
        }
        assert!(start.elapsed() < Duration::from_millis(1500));
        let snapshot = settle(&service, &watch).await;
        let rooms = watch
            .0
            .lock()
            .unwrap()
            .rows(&snapshot, self.motions, policy);
        let count: u64 = snapshot
            .iter()
            .map(|m| m.wake.as_ref().unwrap().published)
            .sum();
        let mut received = Vec::new();
        for _ in 0..count {
            received.push(events.next().await.unwrap().unwrap());
        }
        for driver in &drivers {
            driver.shutdown.send_replace(true);
        }
        for driver in drivers {
            driver.worker.await.unwrap();
        }
        drop(service);
        assert!(
            events.next().await.is_none(),
            "unaccounted late publication"
        );
        for (room, audit) in audits.iter().enumerate() {
            if policy.tempo(room) {
                audit.verify(self.motions[room]);
            }
        }
        let calls = calls.lock().unwrap();
        let publications = approval::published(&self.inputs, &calls, &rooms, &received);
        let mut row = json!({"arm":policy,"order":order,"rooms":rooms,"calls":*calls,"published":publications});
        let observations = watch.0.lock().unwrap();
        if matches!(policy, Policy::AllPr6r | Policy::AllPr6d) {
            row["vetoes"] = json!(observations.vetoes);
        } else {
            assert!(observations.vetoes.is_empty());
        }
        row
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR5-B. Use tests-v2/voice_lab/array_tempo_matrix.py on sealed PR5-A"]
async fn synthetic_array_tempo_matrix() {
    replay_matrix(|_| POLICIES).await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR6. Use tests-v2/voice_lab/array_contrast.py on sealed PR5-A and PR5-B"]
async fn synthetic_array_contrast() {
    replay_matrix(|reverse| {
        let mut arms = [Policy::AllPr6r, Policy::AllPr6d];
        if reverse {
            arms.reverse();
        }
        arms
    })
    .await;
}

async fn replay_matrix<const N: usize>(policies: impl Fn(bool) -> [Policy; N]) {
    let root = path("NEXA_TEMPO_ROOT");
    assert_eq!(root.canonicalize().unwrap(), root);
    assert!(!root.ancestors().any(|p| p.join(".git").exists()));
    let cache = path("NEXA_TEMPO_CACHE");
    let out = path("NEXA_TEMPO_OUT");
    private(&root, &cache);
    private(&root, &out);
    assert_ne!(cache, out);
    let matrix = Matrix::load(&root, &cache, &argument("NEXA_TEMPO_PLAN_SHA256"));
    let mut traces = BTreeMap::new();
    for motion in lines::<Motion>(&checked(
        &cache.join("trace.jsonl"),
        &argument("NEXA_TEMPO_TRACE_SHA256"),
    )) {
        motion.validate();
        assert!(traces.insert(motion.pcm_sha256.clone(), motion).is_none());
    }
    let links = lines::<Link>(&checked(
        &cache.join("links.jsonl"),
        &argument("NEXA_TEMPO_LINKS_SHA256"),
    ));
    assert_eq!(links.len(), matrix.plan.trials.len());
    let mut used = BTreeSet::new();
    let mut writer = std::io::BufWriter::new(output(&out.join("observed.jsonl")));
    for (index, (t, link)) in matrix.plan.trials.iter().zip(&links).enumerate() {
        assert_eq!(index, link.index);
        let inputs = matrix.channels(t);
        let motions = link.pcm_sha256.each_ref().map(|key| {
            used.insert(key);
            &traces[key]
        });
        for rotation in [0, 3] {
            let channels = Channels::rotate(&inputs, motions, rotation);
            for reverse in [false, true] {
                let mut order = t.order.map(|role| (role + rotation) % 4);
                if reverse {
                    order.reverse();
                }
                for policy in policies(reverse) {
                    let mut row =
                        tokio::time::timeout(Duration::from_secs(8), channels.trial(policy, order))
                            .await
                            .unwrap();
                    row["index"] = json!(index);
                    row["rotation"] = json!(rotation);
                    row["reverse"] = json!(reverse);
                    writeln!(writer, "{row}").unwrap();
                }
            }
        }
        writer.flush().unwrap();
    }
    assert_eq!(used.len(), traces.len());
}

#[tokio::test(flavor = "current_thread")]
async fn short_trace_with_four_unfinished_primaries_reports_four_pending_endpoints() {
    let _fixture = crate::verified::PIPELINE_FIXTURE.lock().await;
    let (input, motion) = super::super::tests::fixture();
    let inputs = std::array::from_fn(|_| input.clone());
    let channels = Channels::rotate(&inputs, [&motion; 4], 3);
    for policy in POLICIES {
        let row =
            tokio::time::timeout(Duration::from_secs(8), channels.trial(policy, [3, 1, 0, 2]))
                .await
                .unwrap();
        assert_eq!(row["published"], json!([]));
        for (room, evidence) in row["rooms"].as_array().unwrap().iter().enumerate() {
            assert_eq!(evidence["tempo"], policy.tempo(room));
            assert_eq!(evidence["pending_capture"], 1);
            assert_eq!(evidence["pending_send"], 0);
            assert_eq!(evidence["opens"][0]["frame"], 4);
            assert_eq!(evidence["opens"][0]["tempo"], false);
        }
    }
}

#[test]
fn contrast_observes_missing_evidence_and_leaves_pr4_untouched() {
    let watch = witness::Watch::default();
    let _scope =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(watch.clone()));
    let t = Instant::now();
    for p in [Policy::AllPr4, Policy::AllPr6r, Policy::AllPr6d] {
        assert!((0..4).all(|room| p.tempo(room)));
        let a = p.arbiter();
        let _ = a.begin(ROOMS[2], t, 0.8, 0.05).finish(0.04, t);
    }
    let expected = json!({"room":2,"tempo":false,"input":"","reference":false,"relative":false,"allowed":false});
    let v = watch.0.lock().unwrap();
    assert_eq!(v.vetoes, [expected.clone(), expected]);
    assert_eq!(json!(Policy::AllPr6r), "all_pr6r");
    assert_eq!(json!(Policy::AllPr6d), "all_pr6d");
}
