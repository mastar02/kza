//! No extra wake when a warmed, eligible probe repeatedly crosses 0.90.
use super::*;
use nexa_proto::v1::PrivateWakeCoverage;
use std::sync::atomic::{AtomicBool, AtomicUsize};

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

async fn frames(service: &Service) -> u64 {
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
    socket: Option<&UnixStream>,
    header: &str,
) -> Option<PrivateWakeCoverage> {
    let mut request = Request::new(Empty {});
    if let Some(s) = socket {
        request.extensions_mut().insert(s.connect_info());
    }
    request
        .metadata_mut()
        .insert("x-nexa-probe-coverage", header.parse().unwrap());
    service
        .get_microphones(request)
        .await
        .unwrap()
        .into_inner()
        .microphones[0]
        .private_coverage
}

pub(super) async fn verify_views(service: &Service, socket: &UnixStream) {
    let report = view(service, Some(socket), "pc1").await.unwrap();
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
    assert!(view(service, None, "pc1").await.is_none());
    let mut expanded = view(service, Some(socket), "pc2").await.unwrap();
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
    assert!(view(service, None, "pc2").await.is_none());
    for (one, two) in [("pc1", "pc2"), ("pc2", "pc2"), ("other", "pc2")] {
        let mut repeated = Request::new(Empty {});
        repeated.extensions_mut().insert(socket.connect_info());
        for value in [one, two] {
            repeated
                .metadata_mut()
                .append("x-nexa-probe-coverage", value.parse().unwrap());
        }
        let response = service
            .get_microphones(repeated)
            .await
            .unwrap()
            .into_inner();
        assert!(response.microphones[0].private_coverage.is_none());
    }
    assert!(view(service, Some(socket), "other").await.is_none());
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
