//! HF128-S. Compare two alternative crops in independent synthetic labs.
//! Exercise the normal peer read and its one-shot binding separately from
//! the energy totals. This does not model subscription, transport or ASR.
use super::*;

const W0: usize = 18;
const FRAMES: usize = W0 + 1 + 25 + 9;
const FIRST: u64 = NOW + 1;
const MS: u64 = N as u64 * 1000 / crate::dsp::SAMPLE_RATE as u64;
const _: () = assert!(N as u64 * 1000 == 80 * crate::dsp::SAMPLE_RATE as u64);
const END: u64 = FIRST + FRAMES as u64 * MS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    NoTicket(usize),
    FlippedChannel(usize),
    Generation(usize),
    Gap(usize),
    Bound(u64),
    Withdraw,
}

#[derive(Debug, PartialEq, Eq)]
enum ResultKind {
    NoTotals,
    NoSpan,
    NoSlot,
    Revoked,
    Read,
}

// The 50-frame control from primary_handoff_tests::hf128. Relative to W0,
// voice occupies -14..=-12 and +1..=25. Distinct peer markers identify
// every frame including the first three and the final quiet frame.
fn capture_at(
    lab: &mut Lab,
    live: usize,
    width: usize,
    fault: Fault,
) -> (AudioUtterance, Option<Totals>) {
    let offset = W0 - width;
    let mut demand = DEMAND;
    let mut u = AudioUtterance {
        utterance_id: ID.into(),
        room_id: ROOM.into(),
        kind: UtteranceKind::Command.into(),
        sample_rate: crate::dsp::SAMPLE_RATE,
        captured_at_unix_ms: FIRST + W0 as u64 * MS,
        audio_start_bound_unix_ms: u64::MAX,
        ..Default::default()
    };
    let mut totals = Some(Totals::default());
    for i in 0..FRAMES {
        let at = FIRST + MS * i as u64;
        if i > 0 && i % 12 == 0 {
            lab.window
                .refresh(
                    ReviewGrant {
                        issued_at_unix_ms: at,
                        ..grant()
                    },
                    at,
                )
                .unwrap();
        }
        let bound = match fault {
            Fault::Bound(value) if i == 0 => value,
            _ => at,
        };
        if fault == Fault::Generation(i) {
            demand = Some(DEMAND.unwrap().checked_add(1).unwrap());
            lab.rx.compare_during(demand);
        }
        if fault == Fault::Gap(i) {
            // A partial read in the backlog must never enter either crop.
            lab.tx.try_push(&[0.; N / 2]).unwrap();
            lab.tx.mark_discontinuity();
            assert_eq!(lab.rx.discard_if_discontinuous().unwrap(), Some(N / 2));
        }
        let live = if fault == Fault::FlippedChannel(i) {
            1 - live
        } else {
            live
        };
        let speech = matches!(i, 4..=6 | 19..=43);
        let code = if speech { 256_i16 } else { 32 };
        let mut pair = [code; 2];
        pair[1 - live] = -(i as i16 + 1);
        let mono = [f32::from(code) / 32768.; N];
        let margin = (fault != Fault::NoTicket(i)).then_some(0);
        let before = lab.tx.stereo_snapshot(margin);
        lab.tx
            .try_push_compared(&mono, &pair.repeat(N), live, before)
            .unwrap();
        let mut frame = [0.; N];
        assert_eq!(lab.rx.try_read(&mut frame), N);
        assert!(frame == mono);
        assert!(lab.rx.take_arrival().is_some());
        let measured = lab
            .rx
            .take_channels(demand)
            .unwrap()
            .classify(if speech { 0.8 } else { 0.01 }, false)
            .unwrap();
        if i >= offset {
            u.audio_start_bound_unix_ms = u.audio_start_bound_unix_ms.min(bound);
            u.pcm_f32le
                .extend(frame.into_iter().flat_map(f32::to_le_bytes));
            // Deliberately challenge the peer guard with the stale frame in
            // the gap case. Live capture also discards the entire history.
            if let Some(t) = totals {
                totals = t.append(measured, N);
                if totals.is_none() {
                    // A flipped first frame can only disagree on the next.
                    match fault {
                        Fault::FlippedChannel(n) => assert_eq!(i, n.max(offset + 1)),
                        Fault::Generation(n) => assert_eq!(i, n),
                        _ => panic!("unexpected totals loss at {i}"),
                    }
                }
            }
        }
    }
    assert_eq!(u.pcm_f32le.len(), (FRAMES - offset) * N * 4);
    u.channels = totals.and_then(|t| t.report(u.pcm_f32le.len() / 4));
    (u, totals)
}

fn occupied(lab: &Lab) -> usize {
    lab.hub.sources.lock().unwrap()[ROOM]
        .slots
        .iter()
        .flatten()
        .count()
}

// The normal request builder requires a channel and a known start. Use
// a complete independent control to challenge an absent binding, without
// adding fields to the unavailable observation.
fn assert_unavailable(lab: &Lab, u: &AudioUtterance, live: usize, width: usize) {
    let (control, _) = capture_at(&mut setup(), live, width, Fault::None);
    assert!(control.pcm_f32le == u.pcm_f32le);
    assert_eq!(control.captured_at_unix_ms, u.captured_at_unix_ms);
    assert_eq!(control.utterance_id, u.utterance_id);
    let (req, _) = fetch(&control);
    assert_eq!(occupied(lab), 0);
    assert!(lab.window.reply(&req, END).is_none());
}

fn observe(live: usize, width: usize, fault: Fault) -> ResultKind {
    let mut lab = setup();
    let (u, totals) = capture_at(&mut lab, live, width, fault);
    let Some(totals) = totals else {
        assert!(u.channels.is_none());
        assert_unavailable(&lab, &u, live, width);
        return ResultKind::NoTotals;
    };
    let report = u.channels.as_ref().unwrap();
    assert_eq!(report.live_channel, Some(live as u32));
    assert_eq!(report.voice_frames, 28);
    assert_eq!(report.background_frames, (width + 7) as u32);
    let live_energy = 28 * 256_u64.pow(2) + (width + 7) as u64 * 32_u64.pow(2);
    let peer_energy: u64 = (W0 - width + 1..=FRAMES).map(|n| (n * n) as u64).sum();
    assert_eq!(report.energy[live], N as u64 * live_energy);
    assert_eq!(report.energy[1 - live], N as u64 * peer_energy);
    lab.hub.note(&u, totals);
    if let Fault::Bound(value) = fault
        && width == W0
    {
        assert_eq!(u.audio_start_bound_unix_ms, value);
        if value <= grant().since_unix_ms {
            assert!(totals.ring_mark().is_some());
            assert_unavailable(&lab, &u, live, width);
            return ResultKind::NoSlot;
        }
    } else {
        assert_eq!(
            u.captured_at_unix_ms - u.audio_start_bound_unix_ms,
            width as u64 * MS
        );
    }
    let (req, key) = fetch(&u);
    assert_eq!(occupied(&lab), 1);
    if totals.ring_mark().is_none() {
        assert!(lab.window.reply(&req, END).is_none());
        assert_eq!(occupied(&lab), 0);
        return ResultKind::NoSpan;
    }
    if fault == Fault::Withdraw {
        let ring = lab.hub.sources.lock().unwrap()[ROOM].ring.clone();
        assert!(ring.still_current(&totals));
        let new = Window::new(lab.hub.clone(), 0);
        assert_eq!(occupied(&lab), 1);
        assert!(ring.still_current(&totals));
        drop(std::mem::replace(&mut lab.window, new));
        assert!(!ring.still_current(&totals));
        assert_eq!(occupied(&lab), 0);
        assert!(lab.window.reply(&req, END).is_none());
        return ResultKind::Revoked;
    }
    let reply = lab.window.reply(&req, END).unwrap();
    let other = key.open(reply).unwrap();
    assert_eq!(other.len(), u.pcm_f32le.len() / 2);
    let (blocks, tail) = other.as_chunks::<{ N * 2 }>();
    assert!(tail.is_empty());
    for (index, block) in blocks.iter().enumerate() {
        let code = -((W0 - width + index + 1) as i16);
        assert!(
            block
                .as_chunks::<2>()
                .0
                .iter()
                .all(|s| *s == code.to_le_bytes())
        );
    }
    assert_eq!(occupied(&lab), 0);
    assert!(lab.window.reply(&req, END).is_none());
    ResultKind::Read
}

#[test]
fn independent_crops_recover_exactly_their_own_peer_or_abstain() {
    use ResultKind::*;
    for live in 0..=1 {
        let check = |fault, base, wide| {
            assert_eq!(observe(live, 15, fault), base, "{live} {fault:?}");
            assert_eq!(observe(live, 18, fault), wide, "{live} {fault:?}");
        };
        check(Fault::None, Read, Read);
        check(Fault::Withdraw, Revoked, Revoked);
        let since = grant().since_unix_ms;
        for bound in [0, since - 1, since] {
            check(Fault::Bound(bound), Read, NoSlot);
        }
        check(Fault::Bound(since + 1), Read, Read);
        check(Fault::NoTicket(W0 + 1), NoSpan, NoSpan);
        for i in 0..3 {
            check(Fault::NoTicket(i), Read, NoSpan);
            check(Fault::FlippedChannel(i), Read, NoTotals);
            // Only the peer binding is exercised. A change before the
            // first included frame leaves no stale samples in this span.
            check(Fault::Gap(i), Read, if i == 0 { Read } else { NoSpan });
            check(
                Fault::Generation(i),
                Read,
                if i == 0 { Read } else { NoTotals },
            );
        }
        let last = FRAMES - 1;
        check(Fault::NoTicket(last), NoSpan, NoSpan);
        check(Fault::Gap(last), NoSpan, NoSpan);
        check(Fault::FlippedChannel(last), NoTotals, NoTotals);
        check(Fault::Generation(last), NoTotals, NoTotals);
    }
}

#[test]
fn a_pending_duplicate_note_cannot_extend_or_double_the_binding() {
    for (fault, readable) in [(Fault::None, true), (Fault::NoTicket(0), false)] {
        let mut lab = setup();
        let (u, totals) = capture_at(&mut lab, 0, W0, fault);
        let totals = totals.unwrap();
        let (first, _) = fetch(&u);
        let (second, _) = fetch(&u);
        lab.hub.note(&u, totals);
        let expires = || {
            lab.hub.sources.lock().unwrap()[ROOM]
                .slots
                .iter()
                .flatten()
                .next()
                .unwrap()
                .expires
        };
        let initial = expires();
        lab.hub.note(&u, totals);
        assert_eq!(occupied(&lab), 1);
        assert_eq!(expires(), initial);
        assert_eq!(lab.window.reply(&first, END).is_some(), readable);
        assert_eq!(occupied(&lab), 0);
        assert!(lab.window.reply(&second, END).is_none());
    }
}

#[test]
fn a_new_internal_note_after_consumption_is_distinct_from_a_second_fetch() {
    // Only the harness reissues note here. The current Hub retains no spent
    // ID after slot.take(). A future stricter policy may decline to rebind.
    for (fault, readable) in [(Fault::None, true), (Fault::NoTicket(2), false)] {
        let mut lab = setup();
        let (u, totals) = capture_at(&mut lab, 1, W0, fault);
        let totals = totals.unwrap();
        lab.hub.note(&u, totals);
        let (first, _) = fetch(&u);
        assert_eq!(lab.window.reply(&first, END).is_some(), readable);
        let (second, _) = fetch(&u);
        assert!(lab.window.reply(&second, END).is_none());
        lab.hub.note(&u, totals);
        let rebound = occupied(&lab);
        assert!(rebound <= 1);
        let delivered = lab.window.reply(&second, END).is_some();
        assert_eq!(delivered, readable && rebound == 1);
        assert_eq!(occupied(&lab), 0);
        assert!(lab.window.reply(&second, END).is_none());
    }
}

#[test]
fn an_unclaimed_missing_peer_takes_a_slot_until_expiry_is_swept() {
    let mut lab = setup();
    let (u, totals) = capture_at(&mut lab, 0, W0, Fault::NoTicket(1));
    let totals = totals.unwrap();
    assert!(totals.ring_mark().is_none());
    lab.hub.note(&u, totals);
    let mut rooms = lab.hub.sources.lock().unwrap();
    let source = rooms.get_mut(ROOM).unwrap();
    let expiry = source.slots.iter().flatten().next().unwrap().expires;
    source.discard_expired(expiry - Duration::from_nanos(1));
    assert_eq!(source.slots.iter().flatten().count(), 1);
    source.discard_expired(expiry);
    assert!(source.slots.iter().all(Option::is_none));
}

#[test]
fn the_last_grant_without_another_refresh_expires_at_the_exact_wall_deadline() {
    for age in [MAX_MS - 1, MAX_MS] {
        let mut lab = setup();
        let (u, totals) = capture_at(&mut lab, 1, W0, Fault::None);
        lab.hub.note(&u, totals.unwrap());
        let (request, _) = fetch(&u);
        let now = lab.window.grant.as_ref().unwrap().issued_at_unix_ms + age;
        assert!(now >= END);
        assert_eq!(lab.window.reply(&request, now).is_some(), age < MAX_MS);
        // A stale grant fails before lookup. It cannot consume a binding.
        assert_eq!(occupied(&lab), usize::from(age == MAX_MS));
    }
}
