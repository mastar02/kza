//! AM330-T. Follow the first closed mono block with a known ambient partition.
//! Only the existing subscription receives PCM. AM1 observes counts, one frame late.

use super::*;
use futures_util::FutureExt;

type Service = AudioService<Ma1260, Simulation>;

pub(super) async fn second_block(
    service: &Service,
    witness: &UnixStream,
    feed: &mpsc::Sender<f32>,
    output: &mut <Service as AudioRpc>::SubscribeUtterancesStream,
    renew: impl Future,
) {
    let owner = || Some(witness.connect_info());
    let first = coverage::view(service, owner(), &["am1"]).await.unwrap();
    assert_eq!(first.measured_frames, 750);

    // Leave both block edges far from speech. The preceding wake has ended.
    // Detector votes on every nonzero sample. One LSB is below even the
    // minimum room threshold. None of these levels reaches the primary.
    coverage::silence(service, feed, 96).await;
    for (frames, level) in [(1, 1. / 32768.), (9, 0.03125), (6, 0.0625), (11, 0.125)] {
        for _ in 0..frames {
            feed.send(level).await.unwrap();
        }
        for _ in 0..8 {
            feed.send(0.).await.unwrap();
        }
    }
    // The only publication proves the last eight-frame closure has run.
    // Require its exact prefix and body, with neither rejected burst attached.
    let clip = output.next().await.unwrap().unwrap();
    assert_eq!(clip.kind(), UtteranceKind::Ambient);
    assert_eq!(clip.room_id, ROOM);
    assert_eq!(clip.speech_ratio, 11. / 19.);
    assert!(clip.follow_up_of.is_empty() && !clip.continues_segment);
    let mut expected_pcm = vec![0_u8; 6 * N * 4];
    expected_pcm.extend(0.125_f32.to_le_bytes().repeat(11 * N));
    assert!(clip.pcm_f32le == expected_pcm);

    // The closing frame reached the subscription after private observation.
    // No input remains in flight. Renew only here to avoid racing a try_lock,
    // preserving the pending terminal across a continuous grant.
    let _fourth = renew.await;
    // Complete the delayed receipt, but not the second block. Partial totals
    // stay invisible even after the publication is already observable.
    coverage::silence(service, feed, 32).await;
    assert_eq!(
        coverage::view(service, owner(), &["am1"]).await,
        Some(first)
    );
    coverage::silence(service, feed, 620).await;
    let mut second = coverage::view(service, owner(), &["am1"]).await.unwrap();
    assert_eq!(second.measured_frames, 1500);
    let actual = second.ambient.take().unwrap();
    assert_eq!(
        Some(second),
        coverage::view(service, owner(), &["pc1"]).await
    );
    assert_eq!(second.primary_frames, first.primary_frames);

    // Each burst costs one opening, n-1 ongoing votes and eight ongoing
    // quiet frames. The one-LSB frame never opens. Only idle silence can
    // fall into cooldown, which may end by wall clock or on frame seven.
    let mut expected = first.ambient.unwrap();
    let cooldown = actual.cooldown.checked_sub(expected.cooldown).unwrap();
    assert!(cooldown <= 6);
    expected.cooldown += cooldown;
    expected.level_rejected += 1;
    expected.opened += 3;
    let ongoing = (9 - 1 + 8) + (6 - 1 + 8) + (11 - 1 + 8);
    expected.ongoing += ongoing;
    expected.vad_rejected += 750 - 1 - 3 - ongoing - cooldown;
    expected.too_short += 2;
    expected.near_minimum += 1;
    // Nine votes then six with exactly eight negatives in between.
    expected.bridgeable_pairs += 1;
    expected.published += 1;
    assert_eq!(actual, expected);

    assert!(output.next().now_or_never().is_none());
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(
        health
            .detail
            .contains("utterances_published=1; utterances_dropped=0; utterances_lagged=0;")
    );
    let public = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let mic = &public.microphones[0];
    assert!(mic.private_coverage.is_none());
    let w = mic.wake.as_ref().unwrap();
    assert_eq!(
        (
            w.detected,
            w.incomplete,
            w.no_speech,
            w.selected,
            w.published
        ),
        (2, 1, 1, 0, 0)
    );
}
