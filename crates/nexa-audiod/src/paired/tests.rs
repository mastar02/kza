//! End-to-end through both synthetic interleaved capture orientations.
//! All bytes are test constants. No microphones, playback or live sockets.
#![allow(clippy::unwrap_used)]
mod hf128;
mod leases;
mod socket;
use super::*;
use crate::ring::{CaptureConsumer, capture_ring};
use zeroize::Zeroizing;

const ID: &str = "58f82e1e-58a2-4187-a073-485d6af7e3ea";
const ROOM: &str = "living";
const DEMAND: Option<u64> = Some(9);
const NOW: u64 = 11_000;
const N: usize = FRAME_SAMPLES;

fn grant() -> ReviewGrant {
    ReviewGrant {
        session: vec![7; 16],
        capture_epoch: Some(0),
        issued_at_unix_ms: NOW,
        since_unix_ms: 10_000,
        room_ids: vec![ROOM.into()],
        incomplete_keys: Vec::new(),
        cap_levels: false,
    }
}

fn capture(
    tx: &mut CaptureProducer,
    rx: &mut CaptureConsumer,
    live: usize,
    n: usize,
) -> (AudioUtterance, Totals, Vec<u8>) {
    let mut u = AudioUtterance {
        utterance_id: ID.into(),
        room_id: ROOM.into(),
        kind: UtteranceKind::Command.into(),
        sample_rate: 16000,
        audio_start_bound_unix_ms: 10_110,
        captured_at_unix_ms: 10_900,
        ..Default::default()
    };
    let mut expected = Vec::new();
    let mut totals = Totals::default();
    for j in 0..n {
        let mut raw = Vec::with_capacity(N * 2);
        let mut mono = Vec::with_capacity(N);
        for i in 0..N {
            let pair = [(i as i16) + 1, -(j as i16) - 2];
            raw.extend(pair);
            let f = f32::from(pair[live]) / 32768.;
            mono.push(f);
            u.pcm_f32le.extend(f.to_le_bytes());
            expected.extend(pair[1 - live].to_le_bytes());
        }
        let before = tx.stereo_snapshot(Some(0));
        tx.try_push_compared(&mono, &raw, live, before).unwrap();
        let mut frame = [0.; N];
        assert_eq!(rx.try_read(&mut frame), N);
        assert_eq!(mono, &frame);
        let stats = rx
            .take_channels(DEMAND)
            .unwrap()
            .classify(0.8, false)
            .unwrap();
        totals = totals.append(stats, N).unwrap();
    }
    u.channels = totals.report(N * n);
    (u, totals, expected)
}

fn fetch(u: &AudioUtterance) -> (ReviewFetch, pair::Opener) {
    let mut request = ReviewFetch {
        session: grant().session,
        capture_epoch: Some(u.capture_epoch),
        room_id: u.room_id.clone(),
        utterance_id: u.utterance_id.clone(),
        captured_at_unix_ms: u.captured_at_unix_ms,
        audio_start_bound_unix_ms: u.audio_start_bound_unix_ms,
        samples: (u.pcm_f32le.len() / 4) as u32,
        live_channel: u.channels.as_ref().unwrap().live_channel.unwrap(),
        active_sha256: digest(&SHA256, &u.pcm_f32le).as_ref().to_vec(),
        ticket: 1,
        exchange_key: Vec::new(),
    };
    let key = pair::request(&mut request).unwrap();
    (request, key)
}

struct Lab {
    hub: Hub,
    window: Window,
    source: Registration,
    tx: CaptureProducer,
    rx: CaptureConsumer,
}

fn setup() -> Lab {
    let hub = Hub::default();
    let (mut tx, mut rx) = capture_ring();
    let source = hub
        .register(&mut tx, ROOM, 0, watch::channel(false).1)
        .unwrap();
    rx.compare_during(DEMAND);
    let mut window = Window::new(hub.clone(), 0);
    window.refresh(grant(), NOW).unwrap();
    Lab {
        hub,
        window,
        source,
        tx,
        rx,
    }
}

#[test]
fn only_the_matching_winning_crop_can_be_read_once_from_the_other_channel() {
    for (live, frames, ambiguous) in [(0, 1, false), (1, 87, false), (1, 33, true)] {
        let mut lab = setup();
        let (mut u, totals, expected) = capture(&mut lab.tx, &mut lab.rx, live, frames);
        u.ambiguous_source = ambiguous;
        let (req, key) = fetch(&u);
        assert!(lab.window.reply(&req, NOW).is_none());
        lab.hub.note(&u, totals);
        let response = lab.window.reply(&req, NOW).unwrap();
        assert_eq!(key.open(response).unwrap(), Zeroizing::new(expected));
        assert!(lab.window.reply(&req, NOW).is_none());
    }
}

#[test]
fn a_burst_can_be_served_in_reverse_without_overwriting_an_earlier_binding() {
    let mut lab = setup();
    let (mut u, totals, expected) = capture(&mut lab.tx, &mut lab.rx, 0, 33);
    u.ambiguous_source = true;
    let (first, first_key) = fetch(&u);
    lab.hub.note(&u, totals);
    let (mut v, next, second_pcm) = capture(&mut lab.tx, &mut lab.rx, 0, 5);
    v.utterance_id = "1d0a2f86-03f4-4ad6-aada-e183ceb22271".into();
    let (second, second_key) = fetch(&v);
    lab.hub.note(&v, next);
    let right = lab.window.reply(&second, NOW).unwrap();
    let left = lab.window.reply(&first, NOW).unwrap();
    assert_eq!(first_key.open(left).unwrap().as_slice(), expected);
    assert_eq!(second_key.open(right).unwrap().as_slice(), second_pcm);
    assert!(lab.window.reply(&first, NOW).is_none());
    assert!(lab.window.reply(&second, NOW).is_none());
}

#[test]
fn a_stale_or_foreign_capability_cannot_select_a_slice() {
    for i in 0..13 {
        let mut lab = setup();
        let (mut u, totals, _) = capture(&mut lab.tx, &mut lab.rx, 0, 2);
        u.ambiguous_source = matches!(i, 3 | 7);
        lab.hub.note(&u, totals);
        let (mut bad, _) = fetch(&u);
        match i {
            0 => bad.session[2] ^= 1,
            1 => bad.capture_epoch = None,
            2 => bad.capture_epoch = Some(1),
            3 => bad.room_id = "hall".into(),
            4 => bad.utterance_id = "e6d67727-85c6-4e27-867e-1db8abbc4f89".into(),
            5 => bad.captured_at_unix_ms -= 1,
            6 => bad.audio_start_bound_unix_ms += 1,
            7 => bad.active_sha256[0] ^= 1,
            8 => bad.samples /= 2,
            9 => bad.live_channel = 1,
            10 => bad.exchange_key.clear(),
            11 => lab.window.renewed -= Duration::from_secs(2),
            _ => {
                lab.hub
                    .sources
                    .lock()
                    .unwrap()
                    .get_mut(ROOM)
                    .unwrap()
                    .slots
                    .iter_mut()
                    .flatten()
                    .next()
                    .unwrap()
                    .expires = Instant::now()
            }
        }
        assert!(lab.window.reply(&bad, NOW).is_none(), "{i}");
    }
}

#[test]
fn conversation_cut_carryover_or_recovered_capture_get_no_slot() {
    for i in 0..11 {
        let mut lab = setup();
        let (mut u, totals, _) = capture(&mut lab.tx, &mut lab.rx, 0, 1);
        let (request, _) = fetch(&u);
        match i {
            0 => u.kind = UtteranceKind::Ambient.into(),
            1 => u.kind = UtteranceKind::MultiRateWake.into(),
            2 => u.kind = UtteranceKind::FollowUp.into(),
            3 => {
                u.kind = UtteranceKind::RecoveredCommand.into();
                u.ambiguous_source = true;
            }
            4 => u.leading_speech_cut = true,
            5 => u.continues_segment = true,
            6 => u.follow_up_of = ID.into(),
            7 => u.channels = None,
            8 => u.audio_start_bound_unix_ms = 10_000,
            9 => u.capture_epoch = 1,
            _ => u.channels.as_mut().unwrap().energy[0] = 0,
        }
        lab.hub.note(&u, totals);
        assert!(lab.window.reply(&request, NOW).is_none(), "{i}");
        assert!(
            lab.hub.sources.lock().unwrap()[ROOM]
                .slots
                .iter()
                .all(Option::is_none)
        );
    }
}

#[test]
fn revoke_on_disconnect_even_if_no_more_frames_and_start_with_fresh_keys() {
    let mut lab = setup();
    let (u, totals, _) = capture(&mut lab.tx, &mut lab.rx, 0, 2);
    let (request, _) = fetch(&u);
    lab.hub.note(&u, totals);
    let ring = lab.hub.sources.lock().unwrap()[ROOM].ring.clone();
    let old = lab.window.lease.unwrap();
    drop(lab.window);
    assert!(ring.read(totals, old.number).is_none());
    assert!(!ring.grant(old.number));
    let mut resumed = Window::new(lab.hub.clone(), 0);
    resumed
        .refresh(
            ReviewGrant {
                session: vec![8; 16],
                ..grant()
            },
            NOW,
        )
        .unwrap();
    assert!(resumed.reply(&request, NOW).is_none());
    lab.hub.note(&u, totals);
    let request = ReviewFetch {
        session: vec![8; 16],
        ..request
    };
    assert!(resumed.reply(&request, NOW).is_none());
    let (next, counts, _) = capture(&mut lab.tx, &mut lab.rx, 0, 1);
    lab.hub.note(&next, counts);
    drop(lab.source);
    assert!(lab.hub.sources.lock().unwrap().is_empty());
    assert!(ring.read(counts, resumed.lease.unwrap().number).is_none());
}

#[test]
fn stale_peers_or_old_sources_cannot_cancel_new_instances() {
    let lab = setup();
    let mut watchers = lab.hub.listeners.subscribe();
    let old = lab.hub.add(12).unwrap();
    let current = lab.hub.add(12).unwrap();
    drop(old);
    assert_eq!(
        watchers.borrow_and_update().get(&12),
        Some(&current.instance)
    );
    drop(current);
    assert!(watchers.borrow().is_empty());
    let (mut tx, _rx) = capture_ring();
    let reg = lab
        .hub
        .register(&mut tx, ROOM, 2, watch::channel(false).1)
        .unwrap();
    drop(lab.source);
    assert_eq!(lab.hub.sources.lock().unwrap()[ROOM].epoch, 2);
    drop(reg);
    assert!(lab.hub.sources.lock().unwrap().is_empty());
}

#[test]
fn reject_incomplete_or_expired_grants_and_never_extend_an_old_window() {
    for i in 0..11 {
        let mut lab = setup();
        let mut g = grant();
        g.issued_at_unix_ms += 1;
        match i {
            0 => g.capture_epoch = None,
            1 => g.capture_epoch = Some(1),
            2 => g.since_unix_ms = 0,
            3 => g.since_unix_ms += 1,
            4 => g.session.truncate(15),
            5 => g.session[15] ^= 1,
            6 => g.room_ids.push("other".into()),
            7 => g.room_ids.push(ROOM.into()),
            8 => g.room_ids = vec!["cocina".into()],
            9 => g.issued_at_unix_ms = NOW,
            _ => g.issued_at_unix_ms += 1,
        }
        assert!(lab.window.refresh(g, NOW + 1).is_none(), "{i}");
    }
    let mut lab = setup();
    assert!(
        lab.window
            .refresh(
                ReviewGrant {
                    issued_at_unix_ms: NOW + 1,
                    ..grant()
                },
                NOW + 2001
            )
            .is_none()
    );
    lab.window
        .refresh(
            ReviewGrant {
                issued_at_unix_ms: NOW + 1,
                ..grant()
            },
            NOW + 2,
        )
        .unwrap();
}
