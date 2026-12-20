//! LP150. While the secondary is only counting down it owns no recording.
//! A primary crossing must still use the original quiet lead and score.
use super::*;

#[tokio::test]
async fn primary_keeps_its_full_start_if_it_preempts_a_secondary_timer() {
    for active in [0, 1] {
        for early in [1, 2, 3] {
            tokio::time::timeout(Duration::from_secs(5), async {
                for (case, first, body) in [
                    (Case::Adjacent, BASE, 23),
                    (Case::Quiet, BASE + 3, 16),
                    (Case::Rise, BASE, 27),
                ] {
                    for score in [0.55_f32.next_down(), 0.55, 0.99] {
                        let observed =
                            with_preview(active, case, first, body, Some((early, score))).await;
                        assert_eq!(observed, (18, false), "{active} {early} {score} {case:?}");
                    }
                }
            })
            .await
            .unwrap();
        }
    }
}

#[tokio::test]
async fn the_secondary_timer_never_relaxes_review_or_clip_boundaries() {
    for active in [0, 1] {
        tokio::time::timeout(Duration::from_secs(5), async {
            for (case, first, body, kept, cut) in [
                (Case::Original, BASE, 23, 15, false),
                (Case::PriorClause, BASE, 23, 15, true),
                (Case::Detached, BASE, 23, 15, false),
                (Case::Isolated, BASE, 23, 15, false),
                (Case::Rise, BASE, 24, 15, false),
                (Case::Quiet, BASE - 1, 25, 15, true),
                (Case::RiseRenew, BASE, 27, 18, false),
            ] {
                let reference = outcome(active, case, first, body).await;
                assert_eq!(reference, (kept, cut), "reference {case:?}");
                let actual = with_preview(active, case, first, body, Some((2, 0.88))).await;
                assert_eq!(reference, actual, "{case:?}");
            }
        })
        .await
        .unwrap();
    }
}
