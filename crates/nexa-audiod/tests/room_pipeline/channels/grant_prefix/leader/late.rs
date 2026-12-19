//! HF29. The detector fires after speech is over. Only the late prefix
//! distinguishes the two rooms. Neither has a voiced trigger or follow-on.
use super::*;

const LATE: Pattern = Pattern {
    level: |peak, i| match i {
        7..=19 => 256,
        20 | 21 => peak,
        _ => 32,
    },
    first: [3; 2], // Four quiet frames before the connected onset at 7.
    winner: 0,
    end: W0 + 1 + 15, // Settle on pre-roll alone after 1.2 s of silence.
    // A pair can rank the recording but cannot grant a room-local action.
    ambiguous: true,
};

#[tokio::test]
async fn a_late_wake_keeps_the_stronger_recording_between_frames() {
    for at in [W0 - 4, W0] {
        check(&LATE, at, &[Change::Stable, Change::Between]).await;
    }
}

#[tokio::test]
async fn a_quiet_trigger_alone_cannot_rank_speech_from_an_ordinary_prefix() {
    // Mute only frames 7 and 8 in escritorio. Its loud pair is unchanged,
    // but the onset now fits the ordinary 15-frame window. Only living has
    // a proved late hit. Its pair beats the other recording's overall RMS.
    let ordinary = Pattern {
        level: |peak, i| {
            if peak == ROOMS[0].1 && matches!(i, 7 | 8) {
                32
            } else {
                (LATE.level)(peak, i)
            }
        },
        first: [W0 - 15, 3],
        winner: 1,
        ..LATE
    };
    check(
        &ordinary,
        W0,
        &[Change::Stable, Change::Between, Change::Inside],
    )
    .await;
}

#[tokio::test]
async fn a_partial_read_in_the_late_prefix_preserves_the_stronger_recording() {
    check(&LATE, W0 - 4, &[Change::Inside]).await;
}

#[tokio::test]
async fn a_partial_read_at_the_quiet_trigger_preserves_the_stronger_recording() {
    check(&LATE, W0, &[Change::Inside]).await;
}
