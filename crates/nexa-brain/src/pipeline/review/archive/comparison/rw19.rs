//! RW19. Test the short-queue exception independently of the worker's
//! timer. Establish all counters via dispatch, completion or cancellation.
use super::*;
use crate::pipeline::review::archive::Speech;
use nexa_proto::v1::{AudioUtterance, UtteranceKind as Kind};

const NOW: u64 = 14_000;
type Result<T = ()> = std::result::Result<T, &'static str>;

fn queue(a: &mut Archive, kind: Kind) -> u64 {
    let clip = AudioUtterance {
        utterance_id: format!("rw19-{}", a.count),
        kind: kind.into(),
        captured_at_unix_ms: NOW - 1_000,
        audio_start_bound_unix_ms: NOW - 2_000,
        sample_rate: 16_000,
        pcm_f32le: vec![0; 32_000 * 4],
        speech_ratio: 0.85,
        ..Default::default()
    };
    let speech = (kind == Kind::Ambient).then_some(Speech {
        text: "ensayo",
        model: "fixture",
        vector: &[],
        reliable: true,
        interrupted: false,
        control: 3,
    });
    assert!(a.insert(0, 1_000, &clip, NOW, speech));
    a.count
}

fn ready(a: &mut Archive, kind: Kind) -> Result<u64> {
    let id = queue(a, kind);
    assert_eq!(a.next("es").ok_or("transcript")?.0, id);
    a.finish(id, Err(Failure::Quality));
    Ok(id)
}

fn dispatch(a: &mut Archive, id: u64) -> Result {
    let finish = NOW + COMPARISON_RPC.as_millis() as u64;
    assert_eq!(a.comparison(finish).ok_or("comparison")?.0, id);
    Ok(())
}

fn check_pick(a: &mut Archive, candidate: u64, waiting: u64, prefer: bool) -> Result {
    let finish = NOW + COMPARISON_RPC.as_millis() as u64;
    let deadline = Instant::now() + COMPARISON_RPC;
    let i = a
        .comparison_candidate(finish, deadline)
        .ok_or("candidate")?;
    assert_eq!(a.rows[i].index, candidate);
    assert_eq!(a.prefer_comparison(finish, deadline), prefer);
    let expiry = a.next_deadline(NOW, Instant::now()).ok_or("expiry")?;
    let work = a.next_work("es", NOW, expiry).ok_or("dispatch")?;
    let expected = if prefer {
        (candidate, SttMode::Review)
    } else {
        (waiting, SttMode::Ambient)
    };
    assert_eq!((work.id, work.input.mode()), expected);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw19_one_ambient_read_yields_only_to_the_first_nonbusy_retry() -> Result {
    for (interruptions, busy, prefer) in [
        (0, false, false),
        (1, false, true),
        (1, true, false),
        (2, false, false),
    ] {
        let mut a = Archive::new().ok_or("archive")?;
        let first = ready(&mut a, Kind::Command)?;
        let candidate = if interruptions == 0 {
            // Dispatch another comparison to reset the short-read count
            // without interrupting the candidate under test.
            let fresh = ready(&mut a, Kind::Command)?;
            dispatch(&mut a, first)?;
            a.finish_comparison(first, Err(Failure::Quality));
            fresh
        } else {
            for _ in 0..interruptions {
                dispatch(&mut a, first)?;
                a.defer_comparison(first, busy);
            }
            first
        };
        let waiting = queue(&mut a, Kind::Ambient);
        let row = a
            .rows
            .iter()
            .find(|r| r.index == candidate)
            .ok_or("candidate")?;
        assert_eq!(
            (row.comparison.interruptions, row.comparison.busy),
            (interruptions, u8::from(busy))
        );
        assert_eq!(a.order.transcripts_since_comparison, 0);
        if prefer {
            // Both clocks must leave room for the entire comparison.
            assert!(!a.prefer_comparison(row.until, Instant::now() + COMPARISON_RPC));
            assert!(!a.prefer_comparison(NOW + COMPARISON_RPC.as_millis() as u64, row.deadline));
        }
        check_pick(&mut a, candidate, waiting, prefer)?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw19_backlog_request_and_dispatched_reads_keep_the_short_slot() -> Result {
    enum Case {
        Two,
        Request,
        Finished,
        Interrupted,
    }
    use Case::*;
    for case in [Two, Request, Finished, Interrupted] {
        let mut a = Archive::new().ok_or("archive")?;
        let candidate = ready(&mut a, Kind::Command)?;
        dispatch(&mut a, candidate)?;
        a.defer_comparison(candidate, false);
        let waiting = match case {
            Two => {
                let id = queue(&mut a, Kind::Ambient);
                queue(&mut a, Kind::Ambient);
                id
            }
            Request => queue(&mut a, Kind::Command),
            Finished => {
                ready(&mut a, Kind::Ambient)?;
                queue(&mut a, Kind::Ambient)
            }
            Interrupted => {
                let id = queue(&mut a, Kind::Ambient);
                assert_eq!(a.next("es").ok_or("interrupted transcript")?.0, id);
                a.interrupted(id);
                id
            }
        };
        assert_eq!(
            a.order.transcripts_since_comparison,
            u8::from(matches!(case, Finished | Interrupted))
        );
        check_pick(&mut a, candidate, waiting, false)?;
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw19_only_the_rotation_winner_can_use_the_retry_slot() -> Result {
    for rotate in [false, true] {
        let mut a = Archive::new().ok_or("archive")?;
        if rotate {
            let prior = ready(&mut a, Kind::Command)?;
            dispatch(&mut a, prior)?;
            a.finish_comparison(prior, Err(Failure::Quality));
        }
        let ambient = ready(&mut a, Kind::Ambient)?;
        let request = ready(&mut a, Kind::Command)?;
        dispatch(&mut a, request)?;
        a.defer_comparison(request, false);
        let waiting = queue(&mut a, Kind::Ambient);
        assert_eq!(a.order.foreground_comparisons, 1 + u8::from(rotate));
        let candidate = if rotate { ambient } else { request };
        check_pick(&mut a, candidate, waiting, !rotate)?;
    }
    Ok(())
}
