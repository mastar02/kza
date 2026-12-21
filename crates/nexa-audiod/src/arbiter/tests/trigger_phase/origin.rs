//! AR163-M. Two overlapping primary captures, no inference about the
//! contents of speech outside the retained samples. Characterize selection
//! and delivery only. A clear acoustic lead does not clear a prefix veto.

use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Stimulus {
    pub(super) clause: [bool; 2],
    spike: bool,
    third: bool,
}

impl Stimulus {
    pub(super) fn level(self, role: usize, i: usize, trigger: usize) -> i16 {
        // Four frames at 10..14 can contain context (e.g. a negation)
        // missing from the other microphone. Neither clip contains them.
        if self.clause[role] && (10..14).contains(&i) {
            return 512;
        }
        if !(38..=50).contains(&i) {
            return 0;
        }
        if role == 0 {
            return 2048;
        }
        // Room 1 has a higher peak but lower sustained voice and a brief
        // dropout. Both endpoints have the same final voice and quiet tail.
        if self.spike && i == trigger {
            4096
        } else if i <= trigger + 1 + usize::from(self.third) || i == 50 {
            512
        } else {
            0
        }
    }
}

const PAIR: Stimulus = Stimulus {
    clause: [false; 2],
    spike: true,
    third: false,
};

const MARKED: Stimulus = Stimulus {
    clause: [false, true],
    ..PAIR
};

fn scene(wakes: [usize; 2], stimulus: Stimulus) -> Scene {
    Scene {
        wakes,
        prefix: Prefix::Origin(stimulus),
        ..CONTROL
    }
}

// Both W0s start a new two-frame batch, as does the common endpoint
// (#58). The next frame fences processing before switching microphones.
// play checks exact PCM, leading_speech_cut, per-room selection/yield,
// one published Command, no drop, recovery or second delivery.
async fn contrast(stimulus: Stimulus, expected: (usize, bool)) {
    let mut n = 0;
    for wakes in [[45, 43], [45, 45], [43, 45]] {
        let baseline = scene(
            wakes,
            Stimulus {
                clause: [false; 2],
                ..stimulus
            },
        );
        let candidate = scene(wakes, stimulus);
        for (role, &clause) in stimulus.clause.iter().enumerate() {
            assert!((14..38).contains(&candidate.first(role)));
            for i in 0..TOTAL {
                assert_eq!(
                    baseline.frame(role, i) != candidate.frame(role, i),
                    clause && (10..14).contains(&i),
                );
            }
        }
        for names in [[ROOMS[0], ROOMS[1]], [ROOMS[1], ROOMS[0]]] {
            for reverse in [false, true] {
                for close_reverse in [false, true] {
                    let observed = play(candidate, &names, reverse, close_reverse).await;
                    assert_eq!(
                        observed, expected,
                        "{wakes:?} {stimulus:?} {reverse} {close_reverse}"
                    );
                    n += 1;
                }
            }
        }
    }
    let (winner, ambiguous) = expected;
    eprintln!(
        "AR163-M {stimulus:?} n={n} winner={winner} ambiguous={ambiguous} cut={}",
        stimulus.clause.contains(&true)
    );
    assert_eq!(n, 24);
}

#[tokio::test(start_paused = true)]
async fn an_omitted_clause_cannot_promote_a_transient_over_measured_voice() {
    contrast(PAIR, (0, false)).await;
    // The cut removes the two open frames in room 1. A single peak
    // must not invert the result or discard the evidence of missing words.
    contrast(MARKED, (0, true)).await;
}

#[tokio::test(start_paused = true)]
async fn a_third_voice_frame_or_no_spike_preserves_the_other_recording() {
    // No peak: the intact recording still wins, but evidence for the
    // second microphone is incomplete and cannot confer a room.
    contrast(
        Stimulus {
            spike: false,
            ..MARKED
        },
        (0, true),
    )
    .await;
    // Three post-boundary votes restore sustained ranking. The winner
    // cannot recover any words omitted before its own recording.
    contrast(
        Stimulus {
            third: true,
            ..MARKED
        },
        (0, true),
    )
    .await;
}

#[tokio::test(start_paused = true)]
async fn the_clearer_microphones_own_clause_always_retains_its_mark() {
    // Losing both open leads cannot restore peak priority.
    contrast(
        Stimulus {
            clause: [true; 2],
            ..PAIR
        },
        (0, true),
    )
    .await;
    contrast(
        Stimulus {
            clause: [true, false],
            ..PAIR
        },
        (0, true),
    )
    .await;
    contrast(
        Stimulus {
            clause: [true; 2],
            third: true,
            ..PAIR
        },
        (0, true),
    )
    .await;
}

mod veto;

#[tokio::test(start_paused = true)]
async fn one_marked_room_remains_uncontested_but_can_never_clear_its_cut() {
    let single = scene(
        [45, 43],
        Stimulus {
            clause: [true, false],
            ..PAIR
        },
    );
    assert_eq!(play(single, &ROOMS[..1], false, false).await, (0, false));
}
