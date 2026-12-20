//! HF128-S. One synthetic winner per fresh Lab, one use per binding. These
//! are alternatives for the same samples, never two grants for one command.
//! Compare the encrypted peer too. Valid energy totals alone are insufficient.
use super::*;

const W0: usize = 18;
const FRAMES: usize = W0 + 1 + 25 + 9;
const FIRST: u64 = NOW + 1;
const END: u64 = FIRST + FRAMES as u64 * 80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    NoTicket,
    BodyTicketLost,
    FlippedChannel,
    Generation,
    Gap,
    Boundary,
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
        sample_rate: 16_000,
        captured_at_unix_ms: FIRST + W0 as u64 * 80,
        audio_start_bound_unix_ms: u64::MAX,
        ..Default::default()
    };
    let mut totals = Some(Totals::default());
    for i in 0..FRAMES {
        let at = FIRST + 80 * i as u64;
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
        let mut bound = at;
        if i == 0 && fault == Fault::Boundary {
            // The conservative source bound touches the consent boundary.
            bound = grant().since_unix_ms;
        }
        if i == 1 {
            match fault {
                Fault::Generation => {
                    demand = Some(10);
                    lab.rx.compare_during(demand);
                }
                Fault::Gap => {
                    lab.tx.mark_discontinuity();
                    assert_eq!(lab.rx.discard_if_discontinuous().unwrap(), Some(0));
                }
                _ => (),
            }
        }
        let live = if i == 1 && fault == Fault::FlippedChannel {
            1 - live
        } else {
            live
        };
        let speech = matches!(i, 4..=6 | 19..=43);
        let code = if speech { 256_i16 } else { 32 };
        let mut pair = [code; 2];
        pair[1 - live] = -(i as i16 + 1);
        let mono = [f32::from(code) / 32768.; N];
        let missing =
            (i == 1 && fault == Fault::NoTicket) || (i == W0 + 1 && fault == Fault::BodyTicketLost);
        let margin = (!missing).then_some(0);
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
            totals = totals.and_then(|t| t.append(measured, N));
        }
    }
    assert_eq!(u.pcm_f32le.len(), (FRAMES - offset) * N * 4);
    u.channels = totals.and_then(|t| t.report(u.pcm_f32le.len() / 4));
    (u, totals)
}

fn observe(live: usize, width: usize, fault: Fault) -> ResultKind {
    let mut lab = setup();
    let (u, totals) = capture_at(&mut lab, live, width, fault);
    let Some(totals) = totals else {
        assert!(u.channels.is_none());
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
    let (req, key) = fetch(&u);
    lab.hub.note(&u, totals);
    let occupied = || {
        lab.hub.sources.lock().unwrap()[ROOM]
            .slots
            .iter()
            .flatten()
            .count()
    };
    if u.audio_start_bound_unix_ms <= grant().since_unix_ms {
        assert_eq!(u.audio_start_bound_unix_ms, grant().since_unix_ms);
        assert_eq!(occupied(), 0);
        assert!(lab.window.reply(&req, END).is_none());
        return ResultKind::NoSlot;
    }
    assert_eq!(
        u.captured_at_unix_ms - u.audio_start_bound_unix_ms,
        width as u64 * 80
    );
    assert_eq!(occupied(), 1);
    if totals.ring_mark().is_none() {
        assert!(lab.window.reply(&req, END).is_none());
        assert_eq!(occupied(), 0);
        return ResultKind::NoSpan;
    }
    if fault == Fault::Withdraw {
        let ring = lab.hub.sources.lock().unwrap()[ROOM].ring.clone();
        assert!(ring.still_current(&totals));
        lab.window = Window::new(lab.hub.clone(), 0);
        assert!(!ring.still_current(&totals));
        assert_eq!(occupied(), 0);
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
    assert_eq!(occupied(), 0);
    assert!(lab.window.reply(&req, END).is_none());
    ResultKind::Read
}

#[test]
fn independent_crops_recover_exactly_their_own_peer_or_abstain() {
    use ResultKind::*;
    for live in 0..=1 {
        for (fault, base, wide) in [
            (Fault::None, Read, Read),
            (Fault::NoTicket, Read, NoSpan),
            (Fault::BodyTicketLost, NoSpan, NoSpan),
            (Fault::FlippedChannel, Read, NoTotals),
            (Fault::Gap, Read, NoSpan),
            (Fault::Generation, Read, NoTotals),
            (Fault::Boundary, Read, NoSlot),
            (Fault::Withdraw, Revoked, Revoked),
        ] {
            assert_eq!(observe(live, 15, fault), base, "{live} {fault:?}");
            assert_eq!(observe(live, 18, fault), wide, "{live} {fault:?}");
        }
    }
}
