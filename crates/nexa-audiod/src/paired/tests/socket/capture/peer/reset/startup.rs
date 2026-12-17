//! HF21. Keep real 80 ms pacing for the measured two seconds only. Exercise
//! the sealed ring and worker across renewals, using synthetic VAD answers.
use super::*;

async fn soft_quiet(peer: bool, active: Option<bool>, expected: [u64; 4]) {
    let mut input = source();
    let hub = input.source.hub.clone();
    let listener = hub.add(PID).unwrap();
    let (_state, status) = watch::channel(CaptureControlStatus {
        phase: CapturePhase::Running.into(),
        ..Default::default()
    });
    let (_tx, rx) = mpsc::channel(1);
    let (mut sink, _output) = incomplete::outgoing(rx, || true);
    sink.scope = Some(incomplete::Scope::new(listener.instance.clone(), status));
    let mut lane = Window::new(hub, 0);
    lane.incomplete = Some(sink);
    let opened = prior(128);
    let mut renew = |at: AmbientStamp| {
        let mut permit = ReviewGrant {
            issued_at_unix_ms: at.unix_ms,
            since_unix_ms: opened.unix_ms - 1,
            ..grant()
        };
        let _keys = pair::incomplete::issue(&mut permit).unwrap();
        lane.refresh_at(permit, at.unix_ms, at).unwrap();
    };
    renew(opened);
    input.frames(32, false, prior(0));
    let mut history = ResetFixture::default();
    let first = AmbientStamp::now();
    for (i, samples) in signal(SOFT).into_iter().enumerate() {
        let ms = i as u64 * 80;
        let bound = AmbientStamp {
            at: first.at + Duration::from_millis(ms),
            unix_ms: first.unix_ms + ms,
            source_bound_ms: first.unix_ms + ms - 36,
        };
        tokio::time::sleep_until((bound.at + Duration::from_millis(80)).into()).await;
        // By the last frame the initial permit has expired. A continuous
        // renewal must keep the same opening and the same pre-roll.
        if i == 11 || i == 23 {
            renew(AmbientStamp::now());
        }
        observe(
            &mut input,
            &mut history,
            &[samples],
            0,
            bound,
            History::Complete,
        );
        if i < 24 {
            input.no_entry();
        }
    }
    assert!(input.gate().await.step(Some(peer)).await);
    assert!(
        input
            .gate_for(SOFT)
            .await
            .check(Check::Finish(active))
            .await
    );
    input.joined().await;
    input.frames(725, false, prior(0));

    let p = u64::from(peer);
    let floor = input.report(750, NONE, NONE, [1, 1, p]);
    assert_eq!(
        floor.voice_pairs.unwrap().soft.unwrap(),
        PrivateVoiceMatch {
            known: 1,
            quiet: 1,
            peer_known: p,
            peer_quiet: p,
            ..Default::default()
        }
    );
    let row = floor.reset_pairs.unwrap().soft.unwrap();
    let cell = row.quiet.unwrap();
    assert_eq!(
        [cell.known, cell.peer_known, cell.active, cell.both],
        expected
    );
    assert_eq!(row.brief, Some(PrivateResetCell::default()));
    assert_eq!(row.sustained, Some(PrivateResetCell::default()));
}

#[tokio::test]
async fn renewed_soft_windows_count_silence_and_unilateral_votes_separately_from_missing() {
    // Independent grants and workers. The continuous VAD is quiet in all
    // cases. A valid negative counts even when both reset readers agree.
    tokio::join!(
        soft_quiet(false, Some(false), [1, 0, 0, 0]),
        soft_quiet(false, Some(true), [1, 0, 1, 0]),
        soft_quiet(true, Some(false), [1, 1, 0, 0]),
        soft_quiet(false, None, [0; 4]),
    );
}
