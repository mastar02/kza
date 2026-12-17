use super::*;
use nexa_proto::v1::{PrivateChannelFloor, PrivatePeerVoice, PrivateRawPairs, PrivateSoftPairs};

fn voice(opportunities: u64) -> PrivatePeerVoice {
    PrivatePeerVoice {
        opportunities,
        ..Default::default()
    }
}

// A 100-frame floor run and two soft windows consume 150 frames, even
// though none was assessed. Add unspent frames of each band separately.
fn report(low_left: u64, soft_left: u64, mixed: u64) -> PrivateWakeCoverage {
    PrivateWakeCoverage {
        measured_frames: 750,
        starts: Some(Default::default()),
        channel_floor: Some(PrivateChannelFloor {
            paired_frames: 150 + low_left + soft_left,
            low_frames: 100 + low_left,
            sustained: 26,
            runs: 1,
            peer_voice: Some(voice(2)),
            early_voice: Some(voice(2)),
            soft: Some(PrivateSoftPairs {
                frames: 50 + soft_left,
                ..Default::default()
            }),
            soft_voice: Some(voice(2)),
            raw_pairs: Some(PrivateRawPairs {
                live_zero: 100 + low_left,
                ..Default::default()
            }),
            mixed_voice: Some(voice(mixed)),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[test]
fn exclusive_view_preserves_zero_unassessed_and_positive_without_leaking_to_older_modes() {
    let mut absent = report(1, 24, 0);
    absent.channel_floor.as_mut().unwrap().mixed_voice = None;
    assert_eq!(project_coverage(absent, "hf16"), None);
    for (opportunities, assessed, speech_like, valid) in [
        (0, 0, 0, true),
        (1, 0, 0, true),
        (1, 1, 1, true),
        (2, 0, 0, false),
        (1, 2, 0, false),
        (1, 0, 1, false),
    ] {
        let mut full = absent;
        full.channel_floor.as_mut().unwrap().mixed_voice = Some(PrivatePeerVoice {
            opportunities,
            assessed,
            speech_like,
        });
        assert_eq!(
            project_coverage(full, "hf16"),
            valid.then_some(PrivateWakeCoverage {
                starts: None,
                ..full
            })
        );
        for mode in ["pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "hf10", "hf12"] {
            let old = project_coverage(absent, mode).unwrap();
            assert_eq!(project_coverage(full, mode), Some(old), "{mode}");
        }
        assert_eq!(project_coverage(full, "hf16 "), None);
    }
}

#[test]
fn requires_the_entire_valid_hf12_prefix_and_closed_block() {
    let mut full = hf12_report();
    full.channel_floor.as_mut().unwrap().mixed_voice = Some(voice(0));
    for n in [0, 749, 750, 751, 269_250, 269_999, 270_000, u64::MAX] {
        let sample = PrivateWakeCoverage {
            measured_frames: n,
            ..full
        };
        assert_eq!(
            project_coverage(sample, "hf16").is_some(),
            matches!(n, 750 | 269_250)
        );
    }
    for i in 0..11 {
        let mut broken = full;
        let f = broken.channel_floor.as_mut().unwrap();
        match i {
            0 => f.peer_voice = None,
            1 => f.early_voice = None,
            2 => f.soft = None,
            3 => f.soft_voice = None,
            4 => f.raw_pairs = None,
            5 => f.raw_pairs.as_mut().unwrap().mismatch = 1,
            6 => f.soft.as_mut().unwrap().peer_raised = 1,
            7 => f.soft.as_mut().unwrap().frames = 3,
            8 => f.paired_frames = 751,
            9 => f.paired_frames = 0,
            _ => broken.channel_floor = None,
        }
        assert_eq!(project_coverage(broken, "hf16"), None, "mutation {i}");
    }
}

#[test]
fn unavailable_windows_still_spend_both_homogeneous_budgets() {
    for (low, soft, max) in [
        (0, 25, 0),
        (25, 0, 0),
        (12, 12, 0),
        (1, 24, 1),
        (24, 1, 1),
        (49, 1, 1),
        (1, 49, 1),
        (25, 24, 1),
        (2, 48, 2),
        (48, 2, 2),
    ] {
        assert!(project_coverage(report(low, soft, max), "hf16").is_some());
        let excess = report(low, soft, max + 1);
        assert!(project_coverage(excess, "hf12").is_some());
        assert_eq!(project_coverage(excess, "hf16"), None, "{low}, {soft}");
    }
    // Only the live flag drives selection. A one-frame discrepancy from
    // the raw S16 classification neither grants nor removes a window.
    for (low, raw_zero) in [(0, 101), (1, 100)] {
        let mut full = report(low, 25, 1);
        let raw = full
            .channel_floor
            .as_mut()
            .unwrap()
            .raw_pairs
            .as_mut()
            .unwrap();
        raw.live_zero = raw_zero;
        raw.mismatch = 1;
        assert!(project_coverage(full, "hf12").is_some());
        assert_eq!(project_coverage(full, "hf16").is_some(), low == 1);
    }
}

#[test]
fn rejects_inconsistent_run_totals_and_voice_counts_even_with_room_for_more_windows() {
    let full = report(50, 25, 0);
    assert!(project_coverage(full, "hf16").is_some());
    for i in 0..16 {
        let mut broken = full;
        let f = broken.channel_floor.as_mut().unwrap();
        match i {
            0 => f.runs = 0,
            1 => f.runs = u64::MAX,
            2 => f.sustained = u64::MAX,
            3 => f.peer_quiet = 27,
            4 => f.peer_strong = 1,
            5 => f.peer_voice = Some(voice(1)),
            6 => f.peer_voice = Some(voice(3)),
            7 => f.early_voice = Some(voice(1)),
            8 => f.early_voice = Some(voice(5)),
            9 => f.peer_voice.as_mut().unwrap().assessed = 3,
            10 => f.peer_voice.as_mut().unwrap().speech_like = 1,
            11 => f.early_voice.as_mut().unwrap().assessed = 3,
            12 => f.early_voice.as_mut().unwrap().speech_like = 1,
            13 => f.soft_voice = Some(voice(4)),
            14 => f.soft_voice.as_mut().unwrap().assessed = 3,
            _ => f.soft_voice.as_mut().unwrap().speech_like = 1,
        }
        assert_eq!(project_coverage(broken, "hf16"), None, "mutation {i}");
    }
}

#[test]
fn crossing_counts_cannot_borrow_frames_or_wrap() {
    let full = PrivateWakeCoverage {
        primary_frames: 450,
        probe_frames: 400,
        both_frames: 100,
        primary_alone: 349,
        probe_alone: 299,
        together: 99,
        censored_primary: 1,
        censored_probe: 1,
        censored_both: 1,
        ..report(0, 0, 0)
    };
    assert!(project_coverage(full, "hf16").is_some());
    for i in 0..7 {
        let mut broken = full;
        match i {
            0 => broken.primary_frames += 1,
            1 => broken.both_frames = 401,
            2 => broken.primary_alone = u64::MAX,
            3 => broken.probe_alone = u64::MAX,
            4 => broken.together = u64::MAX,
            5 => broken.censored_both += 1,
            _ => broken.probe_frames = u64::MAX,
        }
        assert_eq!(project_coverage(broken, "hf16"), None, "mutation {i}");
        assert!(project_coverage(broken, "hf12").is_some());
    }
}

#[test]
fn mixed_arithmetic_is_wide_even_before_the_block_size_check() {
    let half = u64::MAX / 2;
    let mut f = PrivateChannelFloor {
        paired_frames: u64::MAX,
        low_frames: half,
        soft: Some(PrivateSoftPairs {
            frames: u64::MAX - half,
            ..Default::default()
        }),
        peer_voice: Some(voice(0)),
        early_voice: Some(voice(0)),
        soft_voice: Some(voice(0)),
        mixed_voice: Some(voice(u64::MAX / 25)),
        ..Default::default()
    };
    assert!(valid_mixed_voice(&f));
    f.mixed_voice = Some(voice(u64::MAX / 25 + 1));
    assert!(!valid_mixed_voice(&f));
    f.mixed_voice = Some(voice(0));
    f.soft_voice = Some(voice(u64::MAX));
    assert!(!valid_mixed_voice(&f));
    f.soft_voice = Some(voice(0));
    f.early_voice = Some(voice(u64::MAX));
    assert!(!valid_mixed_voice(&f));
}

#[tokio::test]
async fn a_previous_private_snapshot_cannot_supply_an_unauthorized_request() {
    let mut capture = CaptureControl::restore(CaptureState::default(), true).unwrap();
    capture.acknowledge_resumed(0).unwrap();
    let service = AudioService::new(
        Arc::new(Mutex::new(capture)),
        Ma1260::new(Ma1260Connection::Simulation),
        Simulation,
        [],
    )
    .unwrap();
    // Seed a previously projected snapshot. Every RPC must start clean,
    // including an opt-in without credentials and the next public read.
    service
        .update_microphones(vec![MicrophoneRoomStatus {
            room_id: "living".into(),
            state: MicCaptureState::Receiving as i32,
            last_frame_unix_ms: crate::runtime::unix_ms(),
            private_coverage: Some(project_coverage(report(1, 24, 1), "hf16").unwrap()),
            ..Default::default()
        }])
        .unwrap();
    for opt_in in [true, false] {
        let mut request = Request::new(Empty {});
        if opt_in {
            request
                .metadata_mut()
                .insert("x-nexa-probe-coverage", "hf16".parse().unwrap());
        }
        let snapshot = service.get_microphones(request).await.unwrap().into_inner();
        assert_eq!(snapshot.microphones.len(), 1);
        assert_eq!(snapshot.microphones[0].private_coverage, None);
    }
}
