// AM348. The test-only observer is downstream of the AM341 replay. These
// controls never turn a passive opportunity into a new publication.
use super::*;

#[test]
fn the_fourteenth_frame_is_a_veto_outside_the_thirteen_frame_window() {
    let mut x = pulses(&[5, 8, 5, 13]);
    let before = passive(&x);
    assert_eq!((before.censored, before.ready.len()), (1, 0));
    let confirm = x.len();
    x.push(Q);
    for gate in [Q, Weak, V, X, Off] {
        x[confirm] = gate;
        let a = passive(&x);
        assert_eq!(a.ready.len(), usize::from(matches!(gate, Q | Weak)));
        assert_eq!(a.on_confirmation, usize::from(gate == V));
        assert_eq!(a.interrupted, usize::from(gate == X));
        assert_eq!(a.pairs.len(), usize::from(gate != Off));
    }
    assert_eq!(passive(&pulses(&[5, 8, 5, 12, 5, 14])).on_confirmation, 0);
}

// The first receipt precedes the second by 4 + 73 = 77 frames. Expiry
// can therefore coincide with the second receipt after a modest delay.
fn sparse_pair() -> Vec<Gate> {
    let mut x = pulses(&[1, 12, 1]);
    for _ in 1..9 {
        x.extend([Q; 7]);
        x.push(V);
    }
    x.extend([Q; 8]);
    x
}

#[test]
fn expiry_discards_timing_but_does_not_reassign_am1_pairs() {
    let mut x = sparse_pair();
    let close = x.len();
    x.extend([V; 5]);
    x.extend([Q; 14]);
    let routes = replay(&x, 8).routes;
    let late = observe(&routes, None, Some((close - 1, 481)));
    assert_eq!(late.pairs, [close]);
    assert_eq!((late.expired, late.third, late.ready.len()), (1, 0, 0));
    // B+C alone is viable. Recycling B would change the AM1 denominator.
    let b = 6 + 1 + 12;
    assert_eq!(passive(&x[b - PREFIX..]).ready.len(), 1);
    let mut stop = routes[..close].to_vec();
    stop.push(None);
    let mut inspected = false;
    inspect_resets(&stop, None, Some((close - 1, 481)), |_, r, _| {
        let a = r.anchor.as_ref().unwrap();
        assert!(a.live.is_none());
        assert_eq!((a.votes, a.idle), (1, 4));
        inspected = true;
    });
    assert!(inspected);
}

#[test]
fn coincident_expiry_and_route_veto_have_one_reason_in_both_phases() {
    for extra in [0, WAIT] {
        for stop in [V, X] {
            let mut x = sparse_pair();
            x.extend(std::iter::repeat_n(Q, extra));
            let at = x.len();
            x.push(stop);
            let routes = replay(&x, 8).routes;
            let slack = (WAIT - extra) * MS;
            let on_time = observe(&routes, None, Some((at, slack)));
            assert_eq!(on_time.expired, 0);
            assert_eq!(on_time.third, usize::from(stop == V));
            assert_eq!(on_time.interrupted, usize::from(stop == X));
            let late = observe(&routes, None, Some((at, slack + 1)));
            assert_eq!((late.expired, late.third, late.interrupted), (1, 0, 0));
            assert!(late.ready.is_empty());
        }
    }
}

#[test]
fn withdrawal_checks_each_live_phase_before_purging_and_restarting() {
    let x = pulses(&[5, 12, 5, 14]);
    for (at, opened, anchor, settling, ready) in [
        (8, true, false, false, 0),
        (20, false, true, false, 0),
        (25, true, true, false, 0),
        (37, false, false, true, 0),
        (41, false, false, true, 0),
        (42, false, false, false, 1),
    ] {
        let mut y = x[..at].to_vec();
        y.push(Off);
        y.extend([Q; WARM]);
        y.extend_from_slice(&x);
        let mut resets = 0;
        let result = inspect_resets(&replay(&y, 8).routes, None, None, |i, r, a| {
            resets += 1;
            assert_eq!((i, a.ready.len()), (at, ready));
            assert_eq!(
                (r.opened.is_some(), r.anchor.is_some(), r.settling.is_some()),
                (opened, anchor, settling)
            );
        });
        assert_eq!((resets, result.pairs.len(), result.ready.len()), (1, 1, 1));
        assert_eq!(result.ready[0].start, at + 1 + WARM);
        // The independent publication oracle also checks the whole trace.
        assert_eq!(passive(&y).ready, result.ready);
    }
}

#[test]
fn a_gap_cancels_pending_and_requires_a_witnessed_opening_and_new_prefix() {
    for quiet in [WARM - 1, WARM, WARM + 5, WARM + 6] {
        let mut x = pulses(&[5, 8, 5, 14]);
        let missing = x.len() - 1;
        x.extend(std::iter::repeat_n(Q, quiet));
        x.extend_from_slice(&pulses(&[5, 8, 5, 14])[PREFIX..]);
        let routes = replay(&x, 8).routes;
        let a = observe(&routes, Some(missing), None);
        assert_eq!(a.interrupted, 1);
        assert_eq!(a.pairs.len(), 1 + usize::from(quiet >= WARM));
        assert_eq!(
            a.prefix,
            usize::from((WARM..WARM + PREFIX).contains(&quiet))
        );
        assert_eq!(a.ready.len(), usize::from(quiet == WARM + PREFIX));
    }
}

// Unsent is a terminal publication failure. AM341 assumes successful
// sends, so splice only a terminal and a fresh suffix without cooldown.
#[test]
fn an_unsent_terminal_breaks_pairing_and_cannot_donate_prefix() {
    let mut failed = replay(&pulses(&[5, 8, 10, 8]), 8).routes;
    assert!(matches!(failed.last(), Some(Some(Published))));
    *failed.last_mut().unwrap() = Some(Unsent);
    for n in [0, 5, 6] {
        let mut routes = failed.clone();
        routes.extend(replay(&pulses(&[5, 8, 5, 14])[PREFIX - n..], 8).routes);
        let a = observe(&routes, None, None);
        assert_eq!(am1::observe(&routes).0.unsent, 1);
        assert_eq!(
            (a.pairs.len(), a.prefix, a.ready.len()),
            (1, usize::from(n < 6), usize::from(n == 6))
        );
    }
}

#[test]
fn interruptions_censor_the_inflight_clip_and_reset_the_next_prefix() {
    for stop in [Off, X] {
        let x = scene(&[
            (V, 12),
            (stop, 1),
            (V, 10),
            (Q, 60),
            (V, 5),
            (Q, 8),
            (V, 5),
            (Q, 14),
        ]);
        // The interrupted run already had ten votes but no terminal.
        let a = passive(&x);
        assert_eq!((a.base, a.ready.len()), (1, 1));
        let sent = baseline(&x);
        assert_eq!((sent[0].start, sent[0].first), (19, 19));
    }
}

#[test]
fn confirmation_context_is_not_reserved_as_an_extra_delivery() {
    let x = pulses(&[5, 8, 5, 14, 5, 8, 5, 14]);
    let a = passive(&x);
    let first = &a.ready[0];
    let second = &a.ready[1];
    let next = first.second_close + WAIT + 1;
    // No retained frames overlap. The next prefix DOES reuse the earlier
    // wait and confirmation context, exactly six discarded frames.
    assert_eq!((first.end, second.start, next), (24, 32, 38));

    // Counterfactual cost, simulated only. Place an ordinary silent send
    // exactly at confirmation, leaving the entire subsequent suffix intact.
    // runtime.rs 2034-2038, 3524-3543 and 3651-3662 preserve an eligible
    // prefix during cooldown but do not credit these frames as votes.
    let mut lost = 0;
    let mut changed = 0;
    for votes in 10..=16 {
        let raw = pulses(&[5, 8, 5, 14, votes, 14]);
        let p = passive(&raw);
        assert_eq!((p.base, p.ready.len()), (1, 1));
        let mut occupied = vec![Q; next - 10 - TAIL];
        occupied.extend([V; 10]);
        occupied.extend([Q; TAIL]);
        occupied.extend_from_slice(&raw[next..]);
        let alternative = baseline(&occupied);
        let run = replay(&occupied, 8);
        assert_eq!(run.sent, alternative);
        assert_eq!(alternative[0].decision, next);
        assert_eq!(am1::observe(&run.routes).0.cooldown_voice, 6);
        let original = baseline(&raw);
        if let Some(later) = alternative.get(1) {
            assert_eq!(
                (votes, later.start, later.first, later.votes),
                (16, next, next + 6, 10)
            );
            assert_eq!(later.end, original[0].end);
            assert_ne!(later.start, original[0].start);
            changed += 1;
        } else {
            lost += 1;
        }
        // At 500 ms wall time even the first fresh frame can open.
        // The subsequent prefix must include the final six prior frames.
        for delay in [419, 420] {
            let run = replay_delayed(&occupied, 8, Some((next, delay)));
            if delay == 420 {
                assert_eq!(run.sent[1..], original);
            } else {
                assert_eq!(am1::observe(&run.routes).0.cooldown_voice, 1);
                assert_eq!(run.sent.len(), 1 + usize::from(votes > 10));
            }
        }
    }
    println!("hypothetical_cooldown following=7 lost={lost} changed={changed}");
    assert_eq!((lost, changed), (6, 1));
}

// Sensitivity only. Hold the entire first pair fixed and replace the
// confirming V with Q. The real policy still rejects every original V.
#[test]
fn one_confirming_gate_explains_the_thirteen_only_subset() {
    let mut cases = 0;
    for a in 1..=9 {
        for b in 10 - a..=9 {
            for gap in [8, 10, 12] {
                for c in 1..=9 {
                    let mut x = pulses(&[a, gap, b, 13, c, 14]);
                    let i = x.len() - c - 14;
                    assert_eq!(x[i], V);
                    let vetoed = passive(&x);
                    assert_eq!(
                        (vetoed.base, vetoed.on_confirmation, vetoed.ready.len()),
                        (0, 1, 0)
                    );
                    x[i] = Q;
                    let quiet = passive(&x);
                    assert_eq!(quiet.pairs, vetoed.pairs);
                    assert_eq!(
                        (quiet.base, quiet.ready.len(), quiet.ready[0].end),
                        (0, 1, i - 13)
                    );
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 1215);
}
