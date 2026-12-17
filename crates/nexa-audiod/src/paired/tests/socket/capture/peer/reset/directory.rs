//! A simultaneous note, fetch or reader on another microphone must not
//! prevent an eligible, already authorized measurement on this source.
use super::*;

#[tokio::test]
async fn room_directory_contention_does_not_discard_a_local_observation() {
    for reset in [false, true] {
        let mut input = source();
        let _permit = input.open(7);
        input.frames(32, false, prior(0));
        let hub = input.source.hub.clone();
        {
            let _directory = hub.sources.lock().unwrap();
            if reset {
                window(&mut input, &mut ResetFixture::default(), LOW, 0);
            } else {
                input.frames(25, true, prior(0));
            }
            assert!(
                input.source.peer_job.lock().unwrap().is_some(),
                "no dispatch, reset={reset}"
            );
        }
        assert!(input.gate().await.step(Some(true)).await);
        if reset {
            assert!(input.gate_for(LOW).await.step(Some(true)).await);
        }
        input.joined().await;
        input.frames(725, false, prior(0));
        rows(
            input.report(750, [1, 1, 1], NONE, NONE),
            [
                if reset { ([1, 1], [1, 1, 1, 1]) } else { EMPTY },
                EMPTY,
                EMPTY,
            ],
        );
    }
}
