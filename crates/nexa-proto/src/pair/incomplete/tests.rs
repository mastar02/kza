#![allow(clippy::unwrap_used)]
use super::*;

#[test]
fn measured_s16_is_sliced_at_the_same_half_frame_in_both_orientations() {
    for prefix in 1..=25 {
        let samples = signal(prefix * 80 + 5000);
        let sum: u64 = (0..samples.len())
            .map(|n| u64::from((n as i16).unsigned_abs()).pow(2))
            .sum();
        let mut g = grant();
        g.cap_levels = true;
        let mut keys = issue(&mut g).unwrap();
        for live in [0, 1] {
            let mut energies = [0, 0];
            energies[live] = sum;
            let mut pkt = seal_with_levels(
                &g,
                meta(ROOMS[live]),
                &samples,
                Some((live as u8, energies)),
            )
            .unwrap();
            assert_eq!(pkt.body.len(), samples.len() * 2 + 3 + 16);
            assert!(pkt.encoded_len() + 20 < 224 * 1024);
            assert_eq!(format!("{pkt:?}"), "[private review]");
            let mut retry = pkt.clone();
            let result = keys.open_with_levels(&mut pkt).unwrap();
            assert_eq!(format!("{result:#?}"), "[private review]");
            assert!(pkt.body.is_empty());
            let energy = result.levels.unwrap();
            assert_eq!(energy[0], live as u8);
            assert_eq!(energy[live + 1], level(sum, samples.len() as u32).unwrap());
            assert_eq!(energy[2 - live], 0);
            assert_eq!(result.pcm.len(), samples.len() * 2);
            assert!(
                result
                    .pcm
                    .chunks_exact(2)
                    .enumerate()
                    .all(|(n, b)| b == (n as i16).to_le_bytes())
            );
            assert!(keys.open_with_levels(&mut retry).is_none());
        }
    }
}

#[test]
fn full_scale_quiet_and_single_lsb_have_distinct_codes() {
    let n = 112_000;
    assert_eq!(level(1, n), Some(142));
    assert_eq!(level(0, n), Some(0));
    assert_eq!(level(112_000 << 30, n), Some(1));
    assert_eq!(level(112_000 << 28, n), Some(7));
    assert_eq!(level(112_000 << 26, n), Some(13));
    assert_eq!(level((112_000 << 30) + 1, n), None);
    assert_eq!(level(u64::MAX, n), None);
    assert_eq!(level(1, 0), None);
    let mut g = grant();
    g.cap_levels = true;
    let mut keys = issue(&mut g).unwrap();
    let mut pcm = vec![0.; n as usize];
    for (index, (sample, total, other, levels)) in [
        (0., 0, 0, [0, 0, 0]),
        (-1., 112_000 << 30, 1, [0, 1, 142]),
        (0.5, 112_000 << 28, 112_000 << 26, [0, 7, 13]),
    ]
    .into_iter()
    .enumerate()
    {
        pcm.fill(sample);
        let mut packet =
            seal_with_levels(&g, meta(ROOMS[index]), &pcm, Some((0, [total, other]))).unwrap();
        let opened = keys.open_with_levels(&mut packet).unwrap();
        assert_eq!(*opened.levels.unwrap(), levels);
    }
}

#[test]
fn legacy_or_missing_or_inconsistent_levels_keep_the_exact_mono_eligible() {
    let samples = vec![0.; 81_280];
    for (negotiated, diagnostic) in [
        (false, Some((0, [0, 1]))),
        (true, None),
        (true, Some((2, [0, 0]))),
        (true, Some((1, [0, 1]))),
        (true, Some((0, [0, u64::MAX]))),
    ] {
        let mut g = grant();
        g.cap_levels = negotiated;
        let mut keys = issue(&mut g).unwrap();
        let mut packet = seal_with_levels(&g, meta(ROOMS[0]), &samples, diagnostic).unwrap();
        assert_eq!(packet.body.len(), samples.len() * 2 + 16);
        let opened = keys.open_with_levels(&mut packet).unwrap();
        assert!(opened.levels.is_none());
        assert_eq!(opened.pcm.len(), samples.len() * 2);
        assert!(opened.pcm.iter().all(|&v| v == 0));
    }
}

#[test]
fn an_unnegotiated_or_tampered_measurement_never_survives() {
    let samples = vec![0.; 81_280];
    for (sent, received, mono) in [
        (true, false, false),
        (false, true, true),
        (true, false, true),
    ] {
        let mut g = grant();
        g.cap_levels = received;
        let mut keys = issue(&mut g).unwrap();
        let mut sender = g.clone();
        sender.cap_levels = sent;
        let mut packet = seal_with_levels(
            &sender,
            meta(ROOMS[0]),
            &samples,
            (!mono).then_some((1, [0, 0])),
        )
        .unwrap();
        assert!(keys.open_with_levels(&mut packet).is_none());
        assert!(packet.body.is_empty());
    }
    let mut g = grant();
    g.cap_levels = true;
    let mut keys = issue(&mut g).unwrap();
    for (i, room) in ROOMS.into_iter().enumerate() {
        let mut packet = seal_with_levels(&g, meta(room), &samples, Some((0, [0, 0]))).unwrap();
        let mut retry = packet.clone();
        match i {
            0 => packet.body[samples.len() * 2 + 1] ^= 1,
            1 => packet.body.push(0),
            2 => packet.body.truncate(samples.len() * 2 + 16),
            _ => packet.body[0] ^= 1,
        }
        assert!(keys.open_with_levels(&mut packet).is_none());
        assert!(keys.open(&mut retry).is_none());
    }
}

#[test]
fn expected_grant_bytes_without_negotiation_and_opaque_debug_with_it() {
    let mut g = grant();
    let mut keys = issue(&mut g).unwrap();
    let legacy = g.encode_to_vec();
    g.cap_levels = true;
    let advertised = g.encode_to_vec();
    assert!(advertised.starts_with(&legacy));
    assert!(!ReviewGrant::decode(legacy.as_slice()).unwrap().cap_levels);
    assert!(
        ReviewGrant::decode(advertised.as_slice())
            .unwrap()
            .cap_levels
    );
    assert_eq!(format!("{g:?}"), "[private review]");
    let mut packet = seal(&g, meta(ROOMS[0]), &signal(5080)).unwrap();
    assert!(keys.open(&mut packet).is_none());
    let mut g = grant();
    g.cap_levels = true;
    let mut keys = issue(&mut g).unwrap();
    let mut measured =
        seal_with_levels(&g, meta(ROOMS[1]), &vec![0.; 81_280], Some((1, [1, 0]))).unwrap();
    assert_eq!(keys.open(&mut measured).unwrap().len(), 81_280 * 2);
}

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
