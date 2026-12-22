//! No extra wake when a warmed, eligible probe repeatedly crosses 0.90.
use super::*;
use nexa_proto::v1::PrivateWakeCoverage;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use tonic::transport::server::UdsConnectInfo;

#[derive(Clone, Default)]
pub(super) struct Crossings(Arc<AtomicUsize>, Arc<AtomicBool>);

impl Crossings {
    pub(super) fn trigger(&self) {
        self.1.store(true, Ordering::Release);
    }

    pub(super) fn count(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

impl WakeEngine for Crossings {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if self.1.swap(false, Ordering::AcqRel) {
            Ok(0.9)
        } else {
            Detector.wake_score(samples)
        }
    }

    fn review_crossing(&mut self, permit: &crate::traits::PrivateProbe) -> Option<bool> {
        assert!(permit.active());
        Some(self.0.fetch_add(1, Ordering::AcqRel) % 100 == 50)
    }
}

type Service = AudioService<Ma1260, Simulation>;

pub(super) async fn frames(service: &Service) -> u64 {
    let snapshot = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(snapshot.microphones[0].private_coverage.is_none());
    snapshot.microphones[0].frames_captured
}

pub(super) async fn silence(service: &Service, feed: &mpsc::Sender<f32>, count: u64) {
    let wanted = frames(service).await + count;
    for _ in 0..count {
        feed.send(0.).await.unwrap();
    }
    while frames(service).await < wanted {
        sleep(Duration::from_millis(2)).await;
    }
}

pub(super) async fn view(
    service: &Service,
    peer: Option<UdsConnectInfo>,
    headers: &[&str],
) -> Option<PrivateWakeCoverage> {
    let mut request = Request::new(Empty {});
    if let Some(peer) = peer {
        request.extensions_mut().insert(peer);
    }
    for value in headers {
        request
            .metadata_mut()
            .append("x-nexa-probe-coverage", value.parse().unwrap());
    }
    service
        .get_microphones(request)
        .await
        .unwrap()
        .into_inner()
        .microphones[0]
        .private_coverage
}

const MODES: [&str; 11] = [
    "pc1", "pc2", "am1", "hf4", "hf5", "hf6", "hf9", "hf10", "hf12", "hf16", "hf18",
];

pub(super) async fn verify_absent(service: &Service, socket: &UnixStream) {
    for mode in MODES {
        assert!(
            view(service, Some(socket.connect_info()), &[mode])
                .await
                .is_none(),
            "{mode}"
        );
    }
}

pub(super) async fn verify_views(service: &Service, socket: &UnixStream) {
    let owner = || Some(socket.connect_info());
    let report = view(service, owner(), &["pc1"]).await.unwrap();
    // The first primary fired within the excluded warm-up. The second
    // crosses well after it and at least 12 frames from a probe peak.
    assert_eq!(
        report,
        PrivateWakeCoverage {
            measured_frames: 750,
            primary_frames: 1,
            primary_alone: 1,
            probe_frames: 7,
            probe_alone: 7,
            ..Default::default()
        }
    );
    let mut expanded = view(service, owner(), &["pc2"]).await.unwrap();
    assert_eq!(
        expanded.starts.take(),
        Some(nexa_proto::v1::PrivateWakeStarts {
            observed: 1,
            quiet_observed: 1,
            no_speech: 1,
            quiet_no_speech: 1,
            ..Default::default()
        })
    );
    assert_eq!(expanded, report);
    // The mono fixture never supplied a stereo pair. Zero counts must
    // be present for hf4, with the same ten counters but no starts.
    assert_eq!(
        view(service, owner(), &["hf4"]).await,
        Some(PrivateWakeCoverage {
            channel_floor: Some(Default::default()),
            ..report
        })
    );
    for mode in ["hf5", "hf6", "hf9", "hf10", "hf12", "hf16", "hf18"] {
        assert!(view(service, owner(), &[mode]).await.is_none());
    }
    verify_headers(service, socket).await;
    // The grant is still live. Rejections above must be header/peer checks.
    assert_eq!(view(service, owner(), &["pc1"]).await, Some(report));
    let ordinary = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &ordinary.microphones[0];
    assert!(mic.private_coverage.is_none());
    let totals = mic.wake.as_ref().unwrap();
    assert_eq!(
        (
            totals.detected,
            totals.incomplete,
            totals.no_speech,
            totals.published
        ),
        (2, 1, 1, 0)
    );
}

pub(super) async fn verify_headers(service: &Service, socket: &UnixStream) {
    let owner = || Some(socket.connect_info());
    assert!(view(service, owner(), &[]).await.is_none());
    // These checks run with a complete private block and a live listener,
    // both on the mono service and on each orientation of the stereo source.
    let am1 = view(service, owner(), &["am1"]).await.unwrap();
    let mut common = am1;
    assert!(common.ambient.take().unwrap().unknown > 0);
    assert_eq!(Some(common), view(service, owner(), &["pc1"]).await);
    let hf12 = view(service, owner(), &["hf12"]).await;
    let hf16 = view(service, owner(), &["hf16"]).await;
    let hf18 = view(service, owner(), &["hf18"]).await;
    if service.paired.as_ref().unwrap().peer.is_some() {
        let mut pairs = hf18.unwrap();
        assert!(
            pairs
                .channel_floor
                .as_mut()
                .unwrap()
                .voice_pairs
                .take()
                .is_some()
        );
        assert_eq!(Some(pairs), hf16);
        let previous = hf12.unwrap();
        let mut extended = hf16.unwrap();
        assert!(
            extended
                .channel_floor
                .as_mut()
                .unwrap()
                .mixed_voice
                .take()
                .is_some()
        );
        assert_eq!(extended, previous);
        assert!(pairs.ambient.is_none());
        for mode in MODES
            .into_iter()
            .filter(|mode| !matches!(*mode, "hf18" | "am1"))
        {
            let legacy = view(service, owner(), &[mode]).await.unwrap();
            assert!(legacy.ambient.is_none(), "{mode}");
            assert!(
                legacy.channel_floor.is_none_or(
                    |f| f.voice_pairs.is_none() && (mode == "hf16" || f.mixed_voice.is_none())
                ),
                "{mode}"
            );
        }
    } else {
        assert!(hf12.is_none());
        assert!(hf16.is_none());
        assert!(hf18.is_none());
    }
    for mode in MODES {
        let mut missing = socket.connect_info();
        missing.peer_cred = None;
        assert!(
            view(service, Some(missing), &[mode]).await.is_none(),
            "{mode}"
        );
        assert!(view(service, None, &[mode]).await.is_none(), "{mode}");
    }
    for invalid in [
        "",
        "other",
        "AM1",
        " am1",
        "am1 ",
        "am1,pc1",
        "pc1,am1",
        "am1,am1",
        "HF4",
        "hf4 ",
        " hf4",
        "hf4,pc1",
        "pc2,hf4",
        "hf4,hf4",
        "HF5",
        "hf5 ",
        " hf5",
        "hf5,hf4",
        "pc2,hf5",
        "hf5,hf5",
        "HF6",
        "hf6 ",
        " hf6",
        "hf5,hf6",
        "hf6,hf6",
        "HF9",
        " hf9",
        "hf9 ",
        "hf6,hf9",
        "hf9,hf9",
        "HF10",
        " hf10",
        "hf10 ",
        "hf9,hf10",
        "hf10,hf9",
        "hf10,hf10",
        "HF12",
        " hf12",
        "hf12 ",
        "hf10,hf12",
        "hf12,hf10",
        "hf12,hf12",
        "HF16",
        " hf16",
        "hf16 ",
        "hf12,hf16",
        "hf16,hf12",
        "hf16,hf16",
        "HF18",
        " hf18",
        "hf18 ",
        "hf16,hf18",
        "hf18,hf16",
        "hf18,hf18",
    ] {
        assert!(
            view(service, owner(), &[invalid]).await.is_none(),
            "{invalid}"
        );
    }
    let values = || MODES.into_iter().chain(["hf20", "other"]);
    for one in values() {
        for two in values() {
            assert!(
                view(service, owner(), &[one, two]).await.is_none(),
                "{one}/{two}"
            );
        }
    }
    // Missing credentials and malformed modes failed while the grant was live.
    assert_eq!(view(service, owner(), &["am1"]).await, Some(am1));
}
