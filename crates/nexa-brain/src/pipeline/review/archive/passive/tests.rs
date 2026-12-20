//! Adversarial controls on a single synthetic archive. No model access.
use super::*;
use crate::pipeline::review::Purpose;
use nexa_proto::v1::{ChannelComparison, ReviewIncomplete};

const NOW: u64 = 14_000;
const COST: usize = BASE + signal_trials::RESERVATION + 2 * COMMAND_BYTES;

fn command(id: usize) -> AudioUtterance {
    let samples = COMMAND_BYTES / 2;
    let energy = vec![2048_u64.pow(2) * samples as u64; 2];
    AudioUtterance {
        utterance_id: format!("rw29-{id}"),
        room_id: "fixture".into(),
        sample_rate: 16_000,
        kind: UtteranceKind::Command.into(),
        audio_start_bound_unix_ms: NOW - 800,
        captured_at_unix_ms: NOW - 720,
        pcm_f32le: 0.0625_f32.to_le_bytes().repeat(samples),
        speech_ratio: 1.0,
        channels: Some(ChannelComparison {
            live_channel: Some(0),
            voice_frames: 10,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn archive(rows: usize) -> Archive {
    let mut a = Archive::new().unwrap();
    a.enable_rw29();
    a.cap_synthetic_bytes(rows * COST);
    a
}

fn completed() -> Archive {
    let mut a = archive(3);
    let u = command(0);
    assert!(a.insert(0, 1000, &u, NOW, None));
    a.annotate(0, &u, "ensayo", true);
    let mut response = TranscribeResponse {
        model_id: "whisper-v3-turbo".into(),
        text: "ensayo".into(),
        compression_ratio: 1.0,
        avg_logprob: -0.2,
        no_speech_prob: 0.1,
        ..Default::default()
    };
    let (id, _) = a.next("es").unwrap();
    a.finish(id, Ok(&response));
    let (id, _) = a.comparison(NOW).unwrap();
    response.model_id = comparison::MODEL.into();
    a.finish_comparison(id, Ok(&response));
    response.model_id = "whisper-v3-turbo".into();
    for _ in 0..3 {
        assert_eq!(finished(&a.rows[0]), None);
        let work = a.next_signal(NOW, a.rows[0].deadline).unwrap();
        let Purpose::Signal(ticket) = work.purpose else {
            panic!("signal")
        };
        a.finish_signal(work.id, ticket, Ok(&response));
    }
    assert_eq!(finished(&a.rows[0]), Some(true));
    a
}

fn displace(a: &mut Archive) {
    for i in 1..=3 {
        assert!(a.insert(0, 1000, &command(i), NOW, None));
    }
    assert_eq!((a.rows.len(), a.evicted.rows, a.used), (3, 1, 3 * COST));
}

#[test]
fn rw29_pressure_includes_the_incoming_body_and_row_before_admission() {
    let mut a = completed();
    displace(&mut a);
    assert_eq!(a.rw29_report(NOW).unwrap()["extra_visible"], 1);
    assert!(!a.insert(0, 1000, &command(0), NOW, None));
    assert!(a.other_request(0, &command(0), NOW).is_none());
    // The next insertion must reclaim the reserved slot before sealing.
    assert!(a.insert(0, 1000, &command(4), NOW, None));
    let report = a.rw29_report(NOW).unwrap();
    assert_eq!(report["extra_visible"], 0);
    assert_eq!(report["capacity"], 1);
    assert_eq!(
        report["peak_reserved_bytes"],
        3 * (COST - COMMAND_BYTES) + unit()
    );

    let mut tight = archive(2);
    for i in 0..2 {
        assert!(tight.insert(0, 1000, &command(i), NOW, None));
    }
    // Insufficient staging even with zero extra visibility. Refuse this
    // unsupported calendar without evicting any active row.
    assert!(!tight.insert(0, 1000, &command(2), NOW, None));
    assert_eq!(
        (tight.count, tight.used, tight.evicted.rows),
        (2, 2 * COST, 0)
    );
    let mut store = Store::default();
    assert!(store.fit(MAX_ROWS, COST, 0, COST).is_some());
    assert!(store.fit(MAX_ROWS + 1, 0, 0, COST).is_none());
    assert!(store.fit(1, COST + 1, 0, COST).is_none());
}

#[test]
fn rw29_waiting_attached_unfinished_and_failed_do_not_enter_passive_storage() {
    let mut a = completed();
    let request = a.other_request(0, &command(0), NOW).unwrap();
    assert_eq!(finished(&a.rows[0]), None);
    let other = 2048_i16.to_le_bytes().repeat(COMMAND_BYTES / 2);
    assert!(a.attach_other(0, request.index, &other, NOW));
    assert_eq!(finished(&a.rows[0]), None);
    for state in [
        Check::Ready,
        Check::Running,
        Check::Failed(Failure::Timeout),
    ] {
        let mut a = completed();
        a.rows[0].comparison.check = state;
        displace(&mut a);
        assert_eq!(a.rw29_count(), 0);
    }
    let mut a = completed();
    a.rows[0].primary_status = Some(PrimaryStatus::Pending);
    displace(&mut a);
    assert_eq!(a.rw29_count(), 0);
}

#[test]
fn rw29_a_mismatched_room_disappears_without_changing_active_work() {
    let mut a = completed();
    displace(&mut a);
    let before = (a.used, a.rows.len(), a.evicted);
    a.passive.as_mut().unwrap().rows[0].room += 1;
    let report = a.rw29_report(NOW).unwrap();
    assert_eq!(report["unreadable"], 1);
    assert_eq!(report["extra_visible"], 0);
    assert_eq!(a.rw29_count(), 0);
    assert_eq!(before, (a.used, a.rows.len(), a.evicted));
}

#[test]
fn rw29_excludes_incomplete_and_noncanonical_inputs_from_both_populations() {
    let mut a = Archive::new().unwrap();
    a.enable_rw29();
    let mut u = command(0);
    u.pcm_f32le[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
    assert!(!a.insert(0, 1000, &u, NOW, None));
    let msg = ReviewIncomplete {
        room_id: "fixture".into(),
        utterance_id: "synthetic".into(),
        audio_start_bound_unix_ms: NOW - 5300,
        captured_at_unix_ms: NOW - 5100,
        issued_at_unix_ms: NOW - 1,
        samples: 5080 * 16,
        vad_voice_ms: 240,
        ..Default::default()
    };
    let pcm = 0.0625_f32.to_le_bytes().repeat(msg.samples as usize);
    assert!(!a.insert_incomplete(0, 1000, &msg, &pcm, NOW));
    assert_eq!((a.count, a.used, a.rw29_count()), (0, 0, 0));
    let mut baseline = Archive::new().unwrap();
    assert!(baseline.insert(0, 1000, &u, NOW, None));
    assert!(baseline.insert_incomplete(0, 1000, &msg, &pcm, NOW));
}
