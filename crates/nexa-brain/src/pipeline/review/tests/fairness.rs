//! Both independent queues can receive the same direct synthetic request.
use super::*;

const NOW: u64 = 12_000;

fn consume(review: &Review, after: Instant) -> Option<SttMode> {
    let (generation, Work { id, purpose, input }) = review.schedule(NOW, "es", false, after).1?;
    match purpose {
        Purpose::Padding { profile, .. } => {
            review.score(&generation, id, profile, profile == 0, NOW);
        }
        Purpose::Transcript | Purpose::Comparison => {
            let mut state = review.lock();
            let a = state.window.as_mut().unwrap().archive.as_mut().unwrap();
            if matches!(purpose, Purpose::Transcript) {
                a.finish(id, Err(archive::Failure::Quality));
            } else {
                a.finish_comparison(id, Err(archive::Failure::Operation));
            }
        }
        Purpose::Signal(_) => panic!("no paired channels"),
    }
    Some(input.mode())
}

#[tokio::test]
async fn padding_pairs_and_private_reads_both_progress_only_in_idle_slots() {
    let dir = tempfile::tempdir().unwrap();
    let review = Review::open(dir.path().join("policy"), vec!["living".into()], 10_000).await;
    let initial = review.status(10_000).await;
    review
        .configure(all_present(&initial.revision), Arc::new(TestClock))
        .await
        .unwrap();
    let after = Instant::now() - IDLE;
    let mut slots = Vec::new();
    for n in 0..48 {
        let u = AudioUtterance {
            utterance_id: format!("paired-queues-{n}"),
            ..command()
        };
        review.attempt(&u, NOW);
        review.retain(&u, "frase de prueba", NOW);
        // Model a quiet interval after every command. Neither a recent
        // command nor an occupied worker may be overridden by a due slot.
        assert!(review.schedule(NOW, "es", false, after).1.is_none());
        review.lock().last_live = after;
        assert!(review.schedule(NOW, "es", true, after).1.is_none());
        slots.push(consume(&review, after).unwrap());
    }
    // Drain all 48 x (two padding + one short + one long), once each.
    for _ in slots.len()..48 * 4 {
        assert!(consume(&review, after).is_some());
    }
    assert!(consume(&review, after).is_none());
    let status = review.status(NOW).await;
    assert_eq!(
        (status.compared, status.matches_160, status.matches_320),
        (48, 48, 0)
    );
    assert_eq!(status.preferred_padding_ms, 160);
    assert_eq!((status.recheck_failed, status.comparison_failed), (48, 48));

    assert_eq!(slots[..2], [SttMode::Command; 2]);
    for window in slots.as_chunks::<24>().0 {
        let counts = [SttMode::Command, SttMode::Ambient, SttMode::Review]
            .map(|mode| window.iter().filter(|&&actual| actual == mode).count());
        eprintln!("24 idle slots [padding, transcript, comparison]: {counts:?}");
        assert!(counts.iter().all(|&count| count > 0));
    }
}
