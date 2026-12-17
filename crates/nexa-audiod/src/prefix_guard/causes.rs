//! PX1. Chronological VAD observations only. See tests-v2/voice_lab/PREFIX_CAUSES.md.
//! The oracle neither reads the guard's masks nor uses its constants.

use super::PrefixGuard;

fn measured(observations: &[u8]) -> PrefixGuard {
    let mut guard = PrefixGuard::default();
    for frame in observations {
        let (voice, rms) = match frame {
            b'#' => (true, 0.002),
            b'+' => (true, 0.002_f32.next_down()),
            b'.' => (false, 0.),
            b'!' => (false, 0.1),
            _ => panic!("unknown synthetic frame"),
        };
        guard.push(voice, rms);
    }
    guard
}

fn voiced(frame: &u8) -> bool {
    matches!(frame, b'#' | b'+')
}

fn observed(history: &[u8]) -> &[u8] {
    &history[history.len().saturating_sub(60)..]
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Causes {
    connected: bool,
    clause: bool,
}

impl Causes {
    fn veto(&self) -> bool {
        self.connected || self.clause
    }

    fn bin(&self) -> usize {
        usize::from(self.connected) + 2 * usize::from(self.clause)
    }
}

// PX2. The only data allowed into the new field are these static codes.
// The low bits come from PX1's independent chronological oracle.
const CODES: [&str; 8] = [
    "none",
    "connected",
    "clause",
    "connected_clause",
    "disputed",
    "connected_disputed",
    "clause_disputed",
    "connected_clause_disputed",
];

fn assert_initial(guard: PrefixGuard, kept: usize, expected: &Causes, disputed: bool) {
    let ordinary = guard.clipped_speech(kept);
    let actual: &'static str = guard.initial_prefix(kept, ordinary, disputed).code();
    assert_eq!(actual, CODES[expected.bin() + 4 * usize::from(disputed)]);
    assert_eq!(actual != "none", ordinary || disputed);
}

#[test]
fn initial_codes_disclose_only_the_three_marks_including_overlaps() {
    // One retained frame after each ordinary history. Only the second
    // endpoint has a disputed burst following a non-audible frame.
    let mut seen = std::collections::BTreeSet::new();
    for (endpoint, disputed) in [(b"########", false), (b"####.###", true)] {
        for fresh in [b"#".as_slice(), b"####", b"####........#", b"#####"] {
            let mut guard = measured(&[endpoint.as_slice(), fresh].concat());
            let tail = guard.retire_secondary(fresh.len());
            assert_eq!(tail.clipped_tail(1), disputed);
            assert_initial(guard, 1, &reference(fresh, 1, false), disputed);
            let code = guard
                .initial_prefix(1, guard.clipped_speech(1), disputed)
                .code();
            assert!(seen.insert(code));
        }
    }
    assert_eq!(seen, CODES.into_iter().collect());
}

#[test]
fn skipped_or_out_of_bounds_prefix_checks_cannot_create_a_trace_hit() {
    let guard = measured(&[b'#'; 60]);
    assert!(guard.clipped_speech(24));
    // Speaking or an interruption can skip both checks entirely.
    assert_eq!(guard.initial_prefix(24, false, false).code(), "none");
    for kept in [0, 25, usize::MAX] {
        assert_initial(guard, kept, &Causes::default(), false);
    }
}

fn reference(history: &[u8], kept: usize, disputed: bool) -> Causes {
    let history = observed(history);
    if kept > 24 || kept > history.len() || (kept == 0 && !disputed) {
        return Causes::default();
    }
    let (older, prefix) = history.split_at(history.len() - kept);
    let onset = older.len() + prefix.iter().position(voiced).unwrap_or(kept);

    // Only the final run can be connected. A later weak syllable supersedes
    // that run, but cannot erase a separate clause further back.
    let mut connected = false;
    let mut run = 0;
    let mut loud = 0;
    for (i, frame) in older
        .iter()
        .enumerate()
        .skip(older.len().saturating_sub(11))
    {
        if voiced(frame) {
            run += 1;
            loud += usize::from(*frame == b'#');
            connected = run >= 3 && loud >= 2 && onset - (i + 1) < 8;
        } else {
            run = 0;
            loud = 0;
        }
    }
    let clause = older.windows(4).enumerate().any(|(i, window)| {
        if !window.iter().all(voiced) || window.iter().filter(|&&x| x == b'#').count() < 3 {
            return false;
        }
        // At least three are audible, so at most the final one can trail.
        let end = i + window.len() - usize::from(disputed && window[3] == b'+');
        onset - end < 32
    });
    Causes { connected, clause }
}

// Separate the new history from the disputed suffix. Only an observed
// non-audible frame can establish a pause, even next to startup or a reset.
fn retirement(history: &[u8], newer: usize) -> (&[u8], &[u8]) {
    let history = observed(history);
    let (delivered, fresh) = history.split_at(history.len().saturating_sub(newer));
    let start = delivered.len().saturating_sub(8);
    let Some(pause) = delivered[start..].iter().position(|&x| x != b'#') else {
        return (fresh, &[]);
    };
    let after = start + pause + 1;
    if delivered[after..].iter().any(voiced) {
        (fresh, &history[after..])
    } else {
        (fresh, &[])
    }
}

fn ternary(length: u32, mut code: usize) -> Vec<u8> {
    (0..length)
        .map(|_| {
            let decision = b"#+."[code % 3];
            code /= 3;
            decision
        })
        .collect()
}

#[test]
fn an_intact_suffix_can_follow_either_a_clause_or_connected_voice() {
    // The retained decisions are identical. None encode an intended verb.
    let suffix = b"....####";
    for (prior, connected, clause) in [
        ("", false, false),
        ("!!!!", false, false),
        ("#++", false, false),
        ("##+...", true, false),   // 3 + 4 quiet frames
        ("##+....", false, false), // 4 + 4 reaches 640 ms
        ("####", true, true),
        ("####....", false, true),
        ("####...........................", false, true), // 27 + 4
        ("####............................", false, false), // 28 + 4 reaches 2.56 s
    ] {
        let history = [prior.as_bytes(), suffix].concat();
        let expected = Causes { connected, clause };
        assert_eq!(
            reference(&history, suffix.len(), false),
            expected,
            "{prior}"
        );
        assert_eq!(
            measured(&history).clipped_speech(suffix.len()),
            expected.veto(),
            "{prior}"
        );
    }
    let mut guard = measured(b"#####....####");
    let tail = guard.retire_secondary(0);
    assert!(!guard.clipped_speech(0));
    assert!(tail.clipped_tail(0));
    // A fading final VAD counts towards the ordinary clause, not its disputed age.
    let fading = [b"###+".as_slice(), &[b'.'; 31], b"#"].concat();
    assert!(measured(&fading).clipped_speech(1));
    assert!(!measured(&fading).clipped_tail(1));
}

#[test]
fn every_prefix_and_split_of_the_pause_matches_both_age_rules() {
    let mut total = 0;
    let mut counts = [[0; 4]; 36];
    for prior in [
        "#", "##", "###", "##+", "#+#", "####", "##+#", "##++", "++###", "!!#", "###+", "+##++++",
    ] {
        for kept in 0..=24 {
            for (gap, bins) in counts.iter_mut().enumerate() {
                for head in 0..=gap.min(kept) {
                    let mut history = prior.as_bytes().to_vec();
                    history.extend(std::iter::repeat_n(b'.', gap));
                    history.extend(std::iter::repeat_n(b'#', kept - head));
                    let guard = measured(&history);
                    let normal = reference(&history, kept, false);
                    let tail = reference(&history, kept, true);
                    assert_eq!(
                        (guard.clipped_speech(kept), guard.clipped_tail(kept)),
                        (normal.veto(), tail.veto()),
                        "prior={prior} kept={kept} gap={gap} head={head}"
                    );
                    assert_initial(guard, kept, &normal, false);
                    assert_initial(guard, kept, &normal, tail.veto());
                    bins[normal.bin()] += 1;
                    total += 1;
                }
            }
        }
    }
    assert_eq!(total, 109_200);
    for gap in [7, 8, 31, 32] {
        eprintln!(
            "PX1 prefix n={total} gap={gap} [none,connected,clause,both]={:?}",
            counts[gap]
        );
    }
}

#[test]
fn retirement_of_an_observed_endpoint_matches_both_vetoes() {
    let mut bins = [0; 4];
    for code in 0..3_usize.pow(8) {
        let tail = ternary(8, code);
        for newer in [
            0, 1, 2, 7, 8, 9, 15, 24, 25, 30, 31, 32, 33, 52, 53, 59, 60, 72,
        ] {
            let kept = (code + newer) % (1 + newer.min(24));
            let mut history = b"#####".to_vec();
            history.extend_from_slice(&tail);
            history.extend((0..newer).map(|i| match (code + newer) % 3 {
                0 => b'.',
                1 if i < newer - kept => b'.',
                1 => b'#',
                _ => b"..###.++!#"[i % 10],
            }));
            let (fresh, disputed) = retirement(&history, newer);
            let mut guard = measured(&history);
            let retired = guard.retire_secondary(newer);
            let normal = guard.clipped_speech(kept);
            let veto = retired.clipped_tail(kept);
            assert_eq!(
                (normal, veto),
                (
                    reference(fresh, kept, false).veto(),
                    reference(disputed, kept, true).veto()
                ),
                "code={code} newer={newer} kept={kept}"
            );
            assert_initial(guard, kept, &reference(fresh, kept, false), veto);
            bins[usize::from(normal) + 2 * usize::from(veto)] += 1;
        }
    }
    assert_eq!(bins.iter().sum::<usize>(), 118_098);
    eprintln!("PX1 retirement [none,ordinary,disputed,both]={bins:?}");
}

#[test]
fn unobserved_startup_is_indistinguishable_from_an_observed_pause_in_the_api() {
    // Characterize the primitive independently of endpoint admission. Three
    // frames alone do not establish that a secondary could have been delivered.
    let short = b"###";
    let paused = b".....###";
    assert!(!reference(retirement(short, 0).1, 0, true).veto());
    assert!(reference(retirement(paused, 0).1, 0, true).veto());
    assert!(measured(short).retire_secondary(0).clipped_tail(0));
    assert!(measured(paused).retire_secondary(0).clipped_tail(0));
}

#[test]
fn bound_the_effect_of_absent_history_separately() {
    let mut total = 0;
    let mut extra = 0;
    let mut missing = 0;
    for length in 0..8 {
        for code in 0..3_usize.pow(length) {
            let before = ternary(length, code);
            for (newer, kept) in [
                (0, 0),
                (1, 1),
                (7, 0),
                (8, 0),
                (15, 15),
                (24, 0),
                (31, 0),
                (32, 0),
            ] {
                let mut history = before.clone();
                history.extend(std::iter::repeat_n(b'.', newer));
                let mut guard = measured(&history);
                let tail = guard.retire_secondary(newer);
                let (fresh, disputed) = retirement(&history, newer);
                assert_eq!(
                    guard.clipped_speech(kept),
                    reference(fresh, kept, false).veto()
                );
                let expected = reference(disputed, kept, true).veto();
                let actual = tail.clipped_tail(kept);
                // Retain the known PX1 discrepancy below. The trace must
                // represent the assigned bit, even with incomplete history.
                assert_initial(guard, kept, &reference(fresh, kept, false), actual);
                if expected != actual && extra + missing == 0 {
                    eprintln!(
                        "PX1 first gap history={} newer={newer} kept={kept} expected={expected} actual={actual}",
                        String::from_utf8_lossy(&before)
                    );
                }
                extra += usize::from(actual && !expected);
                missing += usize::from(!actual && expected);
                total += 1;
            }
        }
    }
    eprintln!("PX1 insufficient history n={total} extra={extra} missing={missing}");
    assert_eq!(total, 26_240);
    assert_eq!(missing, 0);
    // Characterization ceiling for the primitive, not an acceptable error
    // rate for live requests. A more precise history may lower this count.
    assert!(extra <= 1_043, "new unsupported startup vetoes: {extra}");
}

#[test]
fn receipt_predating_a_reset_cannot_reclassify_fresh_frames_as_disputed() {
    let mut total = 0;
    for length in 0..8 {
        for code in 0..3_usize.pow(length) {
            // Capture loss or taking a primary (even one that later yields)
            // resets the guard. The endpoint's index still predates the reset.
            let fresh = ternary(length, code);
            for elapsed in [0, 1, 14, 60, 72] {
                let mut guard = measured(&fresh);
                let disputed = guard.retire_secondary(elapsed + fresh.len());
                for kept in 0..=fresh.len() {
                    assert_eq!(
                        (guard.clipped_speech(kept), disputed.clipped_tail(kept)),
                        (reference(&fresh, kept, false).veto(), false),
                        "length={length} code={code} elapsed={elapsed} kept={kept}"
                    );
                    assert_initial(guard, kept, &reference(&fresh, kept, false), false);
                    total += 1;
                }
            }
        }
    }
    assert_eq!(total, 123_020);
    eprintln!("PX1 late receipt after reset n={total}");
}

#[test]
fn retiring_only_the_latest_complete_receipt_preserves_both_decisions() {
    let first = b"#####....####";
    let onset = b"....####......#####.####";
    assert_eq!(onset.len(), 24);
    let mut total = 0;
    for code in 0..3_usize.pow(8) {
        let tail = ternary(8, code);
        for newer in [0, 7, 31, 52, 53] {
            let mut history = first.to_vec();
            history.extend_from_slice(onset);
            history.extend_from_slice(b"######"); // trigger and first five frames
            history.extend_from_slice(&tail);
            history.extend(std::iter::repeat_n(b'.', newer));
            let kept = newer.min(24);
            let mut latest = measured(&history);
            let mut both = latest;
            both.retire_secondary(history.len() - first.len());
            let disputed = latest.retire_secondary(newer);
            let after_both = both.retire_secondary(newer);
            assert_eq!(
                (latest.clipped_speech(kept), disputed.clipped_tail(kept)),
                (both.clipped_speech(kept), after_both.clipped_tail(kept)),
                "code={code} newer={newer}"
            );
            let (fresh, suffix) = retirement(&history, newer);
            let ordinary = reference(fresh, kept, false);
            let tail_veto = reference(suffix, kept, true).veto();
            assert_eq!(disputed.clipped_tail(kept), tail_veto);
            assert_initial(latest, kept, &ordinary, tail_veto);
            assert_initial(both, kept, &ordinary, tail_veto);
            total += 1;
        }
    }
    assert_eq!(total, 32_805);
    eprintln!("PX1 coalesced receipts n={total}");
}
