use super::*;
use crate::v1::{
    ReviewDirective, ReviewFrame, review_directive::Body as Directive, review_frame::Body as Frame,
};

type Check<T = ()> = Result<T, &'static str>;

fn fixture() -> ReviewFetch {
    ReviewFetch {
        session: vec![1; 16],
        utterance_id: "ad508e4f-1a21-462a-9f37-1be1c8cb9994".into(),
        room_id: "room_A-1".into(),
        capture_epoch: Some(0),
        captured_at_unix_ms: 1032,
        audio_start_bound_unix_ms: 512,
        live_channel: 0,
        samples: FRAME,
        active_sha256: vec![2; 32],
        exchange_key: Vec::new(),
        ticket: 3,
    }
}

fn bytes(len: usize) -> Zeroizing<Vec<u8>> {
    Zeroizing::new((0..len).map(|i| i as u8).collect())
}

fn paired(fetch: &ReviewFetch) -> Check<ReviewSealed> {
    seal(fetch, bytes(fetch.samples as usize * 2)).ok_or("sealing failed")
}

#[test]
fn crosses_both_oneofs_exactly_at_boot_and_at_the_frame_limit() -> Check {
    for (samples, channel, epoch) in [(FRAME, 0, 0), (MAX_SAMPLES, 1, 42)] {
        let mut fetch = ReviewFetch {
            samples,
            ticket: u64::MAX,
            live_channel: channel,
            capture_epoch: Some(epoch),
            room_id: "a".repeat(64),
            ..fixture()
        };
        let pending = request(&mut fetch).ok_or("request failed")?;
        assert_eq!(fetch.exchange_key.len(), 32);
        let directive = ReviewDirective {
            body: Some(Directive::Fetch(fetch)),
        };
        let received = ReviewDirective::decode(directive.encode_to_vec().as_slice())
            .map_err(|_| "bad directive")?;
        let Some(Directive::Fetch(fetch)) = received.body else {
            return Err("missing fetch");
        };
        let sealed = paired(&fetch)?;
        assert_eq!(sealed.ticket, fetch.ticket);
        assert_eq!(sealed.exchange_key.len(), 32);
        assert!(sealed.exchange_key != fetch.exchange_key);
        let len = samples as usize * 2;
        assert_eq!(sealed.body.len(), len + 16);
        assert!(sealed.body[..len] != bytes(len)[..]);
        let frame = ReviewFrame {
            body: Some(Frame::Sealed(sealed)),
        };
        if samples == MAX_SAMPLES {
            assert_eq!(frame.encoded_len(), 222_789);
        }
        let received =
            ReviewFrame::decode(frame.encode_to_vec().as_slice()).map_err(|_| "bad frame")?;
        let Some(Frame::Sealed(reply)) = received.body else {
            return Err("missing response");
        };
        let pcm = pending.open(reply).ok_or("opening failed")?;
        assert!(pcm[..] == bytes(len)[..]);
    }
    Ok(())
}

#[test]
fn invalid_fields_fail_at_both_boundaries_without_populating_a_key() -> Check {
    let mut valid = fixture();
    let _pending = request(&mut valid).ok_or("request failed")?;
    let invalid: &[fn(&mut ReviewFetch)] = &[
        |f| f.ticket = 0,
        |f| f.capture_epoch = None,
        |f| f.session = vec![1; 15],
        |f| f.session = vec![1; 17],
        |f| f.session.fill(0),
        |f| f.active_sha256 = vec![2; 31],
        |f| f.active_sha256 = vec![2; 33],
        |f| f.utterance_id.clear(),
        |f| f.utterance_id = "00000000-0000-0000-0000-000000000000".into(),
        |f| f.utterance_id.make_ascii_uppercase(),
        |f| f.utterance_id.replace_range(8..9, "0"),
        |f| f.utterance_id.replace_range(1..2, "g"),
        |f| f.utterance_id.push(' '),
        |f| f.room_id.clear(),
        |f| f.room_id = "a".repeat(65),
        |f| f.room_id = "sala/1".into(),
        |f| f.room_id.push('\n'),
        |f| f.room_id.push('ñ'),
        |f| f.live_channel = 2,
        |f| f.audio_start_bound_unix_ms = 0,
        |f| f.audio_start_bound_unix_ms = f.captured_at_unix_ms + 1,
        |f| f.captured_at_unix_ms = 0,
        |f| f.samples = 0,
        |f| f.samples = FRAME - 1,
        |f| f.samples = FRAME + 1,
        |f| f.samples = MAX_SAMPLES + FRAME,
        |f| f.samples = u32::MAX,
    ];
    for change in invalid {
        let mut fetch = fixture();
        change(&mut fetch);
        let before = fetch.clone();
        assert!(request(&mut fetch).is_none());
        assert_eq!(fetch, before);
        fetch.exchange_key.clone_from(&valid.exchange_key);
        let len = fetch.samples.min(MAX_SAMPLES + FRAME) as usize * 2;
        assert!(seal(&fetch, bytes(len)).is_none());
    }
    Ok(())
}

#[test]
fn exact_sizes_and_contributory_keys_are_required() -> Check {
    let mut fetch = fixture();
    let len = fetch.samples as usize * 2;
    assert!(seal(&fetch, bytes(len)).is_none());
    let _pending = request(&mut fetch).ok_or("request failed")?;
    let before = fetch.clone();
    assert!(request(&mut fetch).is_none());
    assert_eq!(fetch, before);
    for bad_len in [0, len - 1, len + 1, len * 2] {
        assert!(seal(&fetch, bytes(bad_len)).is_none());
    }
    let mut low_order = vec![0u8; 32];
    low_order[0] = 1;
    for key in [vec![2; 31], vec![2; 33], vec![0; 32], low_order] {
        fetch.exchange_key = key;
        assert!(seal(&fetch, bytes(len)).is_none());
    }
    Ok(())
}

#[test]
fn any_change_to_the_pending_fetch_invalidates_the_response() -> Check {
    let mutations: &[fn(&mut ReviewFetch)] = &[
        |f| f.session[1] ^= 1,
        |f| f.utterance_id.replace_range(0..1, "f"),
        |f| f.room_id.push('2'),
        |f| f.capture_epoch = Some(1),
        |f| f.captured_at_unix_ms += 1,
        |f| f.audio_start_bound_unix_ms -= 1,
        |f| f.live_channel = 1,
        |f| f.samples = 2 * FRAME,
        |f| f.active_sha256[31] ^= 1,
        |f| f.exchange_key[31] ^= 0x80,
        |f| f.ticket += 1,
    ];
    for change in mutations {
        let mut fetch = fixture();
        let pending = request(&mut fetch).ok_or("request failed")?;
        change(&mut fetch);
        let mut reply = paired(&fetch)?;
        // Also rule out rewriting the clear ticket after sealing.
        reply.ticket = fixture().ticket;
        assert!(pending.open(reply).is_none());
    }
    Ok(())
}

#[test]
fn rejects_corrupted_swapped_or_truncated_envelopes() -> Check {
    let mutations: &[fn(&mut ReviewSealed)] = &[
        |r| r.ticket = 0,
        |r| r.ticket += 1,
        |r| r.exchange_key.fill(0),
        |r| r.exchange_key[31] ^= 0x80,
        |r| r.exchange_key.truncate(31),
        |r| r.exchange_key.push(0),
        |r| r.body[0] ^= 1,
        |r| r.body[FRAME as usize * 2] ^= 1,
        |r| r.body.clear(),
        |r| r.body.truncate(r.body.len() - 1),
        |r| r.body.push(0),
    ];
    for change in mutations {
        let mut fetch = fixture();
        let pending = request(&mut fetch).ok_or("request failed")?;
        let mut reply = paired(&fetch)?;
        change(&mut reply);
        assert!(pending.open(reply).is_none());
    }

    let mut a = fixture();
    let mut b = fixture();
    let first = request(&mut a).ok_or("first")?;
    let second = request(&mut b).ok_or("second")?;
    assert!(a.exchange_key != b.exchange_key);
    let left = paired(&a)?;
    let another = paired(&a)?;
    assert!(left.exchange_key != another.exchange_key);
    assert!(left.body != another.body);
    assert!(first.open(paired(&b)?).is_none());
    assert!(second.open(left).is_none());
    Ok(())
}

// Test AAD independently of key derivation. Mutating the ordinary fetch
// before calling seal() would also change HKDF and mask missing AAD.
#[test]
fn untouched_key_requires_exact_fetch_as_associated_data() -> Check {
    let mut fetch = fixture();
    let pending = request(&mut fetch).ok_or("request failed")?;
    let reply = paired(&fetch)?;
    let key = derive(
        PURPOSE,
        pending.private,
        &reply.exchange_key,
        &pending.fetch,
        &reply.exchange_key,
    )
    .ok_or("derivation failed")?;
    let mut body = Zeroizing::new(reply.body);
    fetch.live_channel = 1;
    let other = fetch.encode_to_vec();
    assert!(
        key.open_in_place(
            single_nonce(),
            aead::Aad::from(other.as_slice()),
            &mut body[..],
        )
        .is_err()
    );
    Ok(())
}
