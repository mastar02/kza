//! A status or page reader reaches the same expiry just before the
//! consumer. Compare the real order of polling, including an unmodified
//! full reservation held by four already scored padding clips.
use super::*;

#[derive(Debug, PartialEq, Clone, Copy)]
enum Reader {
    None,
    Snapshot,
    Page,
    PauseThenSnapshot,
    PageThenErase,
}

#[derive(Debug, PartialEq)]
struct Cpu {
    attempts: Vec<(u128, &'static str)>,
    failed: u32,
}

async fn race(reader: Reader, padding: bool) -> Result<Cpu, BrainError> {
    race_with(reader, padding, History::Clean).await
}

async fn race_with(reader: Reader, padding: bool, history: History) -> Result<Cpu, BrainError> {
    let lane = lane(rw19::CPU_MS);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), Arc::new(Measured(lane.clone(), history))).await?;
    let review = &brain.review;
    let mut session = review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let gap = Duration::from_secs(4);
    let due =
        start + Duration::from_millis(u64::from(vault::MAX_HOURS) * 3_600_000 - 60_000 - OLD.ms);
    let arrival = due - Duration::from_secs(10);
    let feed = async {
        for i in 0..4 {
            sleep_until(start + gap * i).await;
            admit(
                &brain,
                &mut session,
                &ReviewGrant::default(),
                i as usize,
                OLD,
            );
            if padding {
                let mut state = review.lock();
                let w = state.window.as_mut().unwrap();
                w.save(
                    &utterance_id(20 + i as usize),
                    &[0; 4],
                    "ensayo",
                    brain.now() - OLD.ms,
                )
                .unwrap();
                for _ in 0..2 {
                    let trial = w.next("es").unwrap();
                    w.score(trial.id, trial.profile, true);
                }
            }
        }
        sleep_until(start + Duration::from_secs(80)).await;
        let old = counters(review);
        assert_eq!(old.compared, if padding { 4 } else { 0 });
        let prior = old.archive_work.unwrap().retained.unwrap();
        assert_eq!(prior.rows, 4);
        history.check(&prior, 4, 0);
        let bytes = || {
            review
                .lock()
                .window
                .as_ref()
                .unwrap()
                .archive
                .as_ref()
                .unwrap()
                .synthetic_usage()
        };
        let old_bytes = bytes();
        assert!(old_bytes.is_multiple_of(4));
        advance(arrival - Instant::now()).await;
        attempt(&brain, &mut session, HISTORY);
        for i in 0..4 {
            sleep_until(due + gap * i).await;
            // This branch is polled first, before the ready expiry timer.
            let before = counters(review).archive_work.unwrap().expired.unwrap();
            assert_eq!(before.rows, i);
            let used = bytes();
            match reader {
                Reader::None => {}
                Reader::Snapshot | Reader::PauseThenSnapshot => {
                    if reader == Reader::PauseThenSnapshot {
                        // Return to stable before reading. The waiter must
                        // remember the pending transition under the lock.
                        drop(review.register_change().unwrap());
                    }
                    review.snapshot(brain.now());
                }
                Reader::Page | Reader::PageThenErase => {
                    assert_eq!(page(&brain, REQUEST.room).as_array().unwrap().len(), 1);
                    if reader == Reader::PageThenErase {
                        review.forget(&utterance_id(100 + i as usize));
                    }
                }
            }
            if reader != Reader::None {
                let expired = counters(review).archive_work.unwrap().expired.unwrap();
                assert_eq!(expired.rows, i + 1);
                history.check(&expired, i + 1, 0);
                assert_eq!(used - bytes(), old_bytes / 4);
            }
        }
        sleep_until(arrival + Duration::from_secs(45)).await;
        let status = counters(review);
        let work = status.archive_work.unwrap();
        assert_eq!(work.expired.unwrap(), prior);
        assert_eq!(work.evicted.unwrap().rows, 0);
        let remaining = work.retained.unwrap();
        assert_eq!((remaining.rows, remaining.any_pending), (1, 0));
        assert_eq!(
            remaining.completed_with_trials + remaining.comparison_failed,
            1
        );
        let attempts = lane
            .calls
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.stage == CPU && c.row == 1)
            .map(|c| ((c.start - arrival).as_millis(), c.result))
            .collect();
        let cpu = Cpu {
            attempts,
            failed: remaining.comparison_failed,
        };
        eprintln!("RW80 reader={reader:?} padding={padding} {cpu:?}");
        brain.shutdown();
        cpu
    };
    let (cpu, ()) = tokio::join!(biased; feed, brain.run_command_review());
    Ok(cpu)
}

#[tokio::test(start_paused = true)]
async fn rw80_readers_at_four_exact_boundaries_cannot_spend_comparison_retries()
-> Result<(), BrainError> {
    let guarded = race(Reader::Snapshot, true).await?;
    assert_eq!(
        guarded,
        Cpu {
            attempts: vec![(22_000, "done")],
            failed: 0
        }
    );
    let control = race(Reader::None, false).await?;
    let snapshot = race(Reader::Snapshot, false).await?;
    let page = race(Reader::Page, false).await?;
    assert_eq!(control.failed, 0);
    assert_eq!(control.attempts.len(), 1);
    assert_eq!(control.attempts[0].1, "done");
    assert_eq!(snapshot, control);
    assert_eq!(page, control);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw103_terminal_text_cannot_spend_another_rows_retries_or_hide_a_pause()
-> Result<(), BrainError> {
    for history in [History::EmptySecond, History::NoSpeechThird] {
        for reader in [
            Reader::None,
            Reader::Snapshot,
            Reader::Page,
            Reader::PauseThenSnapshot,
            Reader::PageThenErase,
        ] {
            let clean = race(reader, false).await?;
            let observed = race_with(reader, false, history).await?;
            assert_eq!(observed, clean, "{history:?} {reader:?}");
        }
        assert_eq!(
            race_with(Reader::Snapshot, true, history).await?,
            race(Reader::Snapshot, true).await?
        );
    }
    // Invalid replies and mismatched model IDs still reserve the entire
    // interval, even if every visible row is already terminal.
    for history in [History::MalformedThird, History::WrongModel] {
        for reader in [Reader::None, Reader::Snapshot, Reader::Page] {
            assert_eq!(
                race_with(reader, false, history).await?,
                Cpu {
                    attempts: vec![(22_000, "done")],
                    failed: 0
                },
                "{history:?} {reader:?}"
            );
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw80_observers_preserve_privacy_notices_and_the_interruption_limit()
-> Result<(), BrainError> {
    // The owner survives. Only the original waiter can see the pause
    // (notify_waiters) or unrelated erasure (notify_one) on this poll.
    for reader in [Reader::PauseThenSnapshot, Reader::PageThenErase] {
        assert_eq!(
            race(reader, false).await?,
            Cpu {
                attempts: [6000, 10_000, 14_000, 18_000]
                    .map(|ms| (ms, "dropped"))
                    .into(),
                failed: 1,
            },
            "{reader:?}"
        );
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw188_trial_rejection_keeps_observer_and_privacy_interrupts_distinct()
-> Result<(), BrainError> {
    let history = History::Trial(rw188::Fault::Empty);
    for reader in [
        Reader::Snapshot,
        Reader::Page,
        Reader::PauseThenSnapshot,
        Reader::PageThenErase,
    ] {
        assert_eq!(
            race_with(reader, false, history).await?,
            race(reader, false).await?,
            "{reader:?}"
        );
    }
    Ok(())
}
