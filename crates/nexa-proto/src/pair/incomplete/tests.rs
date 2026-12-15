#![allow(clippy::unwrap_used)]
use super::*;

fn grant() -> ReviewGrant {
    ReviewGrant {
        session: vec![9; 16],
        capture_epoch: Some(0),
        since_unix_ms: 1_000,
        issued_at_unix_ms: 9_000,
        room_ids: ROOMS.map(String::from).to_vec(),
        ..Default::default()
    }
}

fn meta(room: &str) -> ReviewIncomplete {
    ReviewIncomplete {
        room_id: room.into(),
        utterance_id: "15000000-8000-0000-0000-000000000000".into(),
        captured_at_unix_ms: 4_200,
        audio_start_bound_unix_ms: 2_000,
        vad_voice_ms: 240,
        ..Default::default()
    }
}

fn signal(ms: usize) -> Vec<f32> {
    (0..ms * 16).map(|i| f32::from(i as i16) / 32768.).collect()
}

#[test]
fn one_use_per_room_per_renewal_including_partial_final_frame() {
    let mut g = grant();
    assert!(!enabled(&g));
    let mut keys = issue(&mut g).unwrap();
    assert!(enabled(&g) && issue(&mut g).is_none());
    for (room, ms) in ROOMS.into_iter().zip([5080, 6280, 6680, 7000]) {
        let samples = signal(ms);
        let packet = seal(&g, meta(room), &samples).unwrap();
        assert!(packet.encoded_len() + 20 < 224 * 1024);
        assert_eq!(packet.samples as usize, samples.len());
        assert_eq!(format!("{packet:?}"), "[private review]");
        let mut wire = ReviewIncomplete::decode(packet.encode_to_vec().as_slice()).unwrap();
        let pcm = keys.open(&mut wire).unwrap();
        assert!(wire.body.is_empty());
        assert_eq!(pcm.len(), samples.len() * 2);
        for (i, pair) in pcm.chunks_exact(2).enumerate() {
            assert_eq!(pair, (i as i16).to_le_bytes());
        }
        assert!(keys.open(&mut packet.clone()).is_none());
    }
}

#[test]
fn rejects_missing_or_ambiguous_scope_and_unkeyed_legacy_peer() {
    let cases: &[fn(&mut ReviewGrant)] = &[
        |g| g.capture_epoch = None,
        |g| g.since_unix_ms = 0,
        |g| g.since_unix_ms = 9001,
        |g| g.session.fill(0),
        |g| g.session.clear(),
        |g| g.room_ids.clear(),
        |g| g.room_ids[1] = g.room_ids[0].clone(),
        |g| g.room_ids[1] = "any".into(),
    ];
    for change in cases {
        let mut g = grant();
        change(&mut g);
        assert!(issue(&mut g).is_none() && !enabled(&g));
    }
    let mut g = grant();
    let pcm = signal(6280);
    assert!(seal(&g, meta("hall"), &pcm).is_none());
    let _keys = issue(&mut g).unwrap();
    let mut short = g.clone();
    short.incomplete_keys.pop();
    assert!(!enabled(&short));
    let mut duplicate = g.clone();
    duplicate.incomplete_keys[0] = duplicate.incomplete_keys[2].clone();
    assert!(!enabled(&duplicate));
    g.incomplete_keys[2].fill(0);
    assert!(!enabled(&g));
}

#[test]
fn only_complete_evidence_of_a_limit_and_exact_signed_samples() {
    let mut g = grant();
    let _keys = issue(&mut g).unwrap();
    let mut pcm = signal(6280);
    let invalid: &[fn(&mut ReviewIncomplete)] = &[
        |m| m.room_id = "extra".into(),
        |m| m.utterance_id.clear(),
        |m| m.samples = 10,
        |m| m.captured_at_unix_ms = 1000,
        |m| m.audio_start_bound_unix_ms = 1000,
        |m| m.captured_at_unix_ms = 9001,
        |m| m.issued_at_unix_ms = 9000,
        |m| m.vad_voice_ms = 200,
        |m| m.vad_voice_ms = 241,
        |m| m.vad_voice_ms = 5040,
        |m| m.exchange_key.push(7),
        |m| m.body.push(9),
    ];
    for change in invalid {
        let mut m = meta("hall");
        change(&mut m);
        assert!(seal(&g, m, &pcm).is_none());
    }
    for ms in [0, 5000, 5120, 6279, 7001, 7080] {
        assert!(seal(&g, meta("hall"), &signal(ms)).is_none());
    }
    for bad in [f32::NAN, f32::NEG_INFINITY, 1., 0.1234567, -0.] {
        pcm[16] = bad;
        assert!(seal(&g, meta("hall"), &pcm).is_none());
    }
}

#[test]
fn altered_ciphertext_metadata_and_window_cannot_be_used() {
    let pcm = signal(6280);
    let mutations: &[fn(&mut ReviewIncomplete)] = &[
        |m| m.room_id = "cocina".into(),
        |m| m.utterance_id.replace_range(..1, "4"),
        |m| m.samples += 1280,
        |m| m.captured_at_unix_ms += 1,
        |m| m.audio_start_bound_unix_ms += 1,
        |m| m.vad_voice_ms += 40,
        |m| m.issued_at_unix_ms += 1,
        |m| m.exchange_key[31] ^= 128,
        |m| m.body[0] ^= 1,
        |m| m.body.truncate(16),
    ];
    for change in mutations {
        let mut g = grant();
        let mut keys = issue(&mut g).unwrap();
        let mut packet = seal(&g, meta("hall"), &pcm).unwrap();
        change(&mut packet);
        assert!(keys.open(&mut packet).is_none());
    }
    let scope_changes: &[fn(&mut ReviewGrant)] = &[
        |g| g.session[0] ^= 1,
        |g| g.capture_epoch = Some(1),
        |g| g.since_unix_ms -= 1,
        |g| g.room_ids.swap(0, 1),
        |g| g.incomplete_keys[0][0] ^= 1,
    ];
    for change in scope_changes {
        let mut g = grant();
        let mut keys = issue(&mut g).unwrap();
        let mut packet = seal(&g, meta("hall"), &pcm).unwrap();
        change(&mut keys.grant);
        assert!(keys.open(&mut packet).is_none());
    }
    let mut first = grant();
    let mut second = first.clone();
    let mut k = issue(&mut first).unwrap();
    let mut other = issue(&mut second).unwrap();
    let mut packet = seal(&first, meta("hall"), &pcm).unwrap();
    assert!(other.open(&mut packet.clone()).is_none());
    let mut changed = packet.clone();
    changed.body[0] ^= 1;
    assert!(k.open(&mut changed).is_none() && k.open(&mut packet).is_none());
}
