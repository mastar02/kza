//! HF76-D. Characterize LP3 at publication. A FollowUp here means that
//! audiod linked the next segment, independently of any Brain decision.

use super::*;
use UtteranceKind::{Ambient, Command, FollowUp};
use futures_util::FutureExt;
use nexa_audiod::arbiter::WakeArbiter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Peer {
    Absent,
    Weak,
    NearTie,
}

fn check_pcm(bytes: &[u8], levels: &[f32]) {
    assert_eq!(bytes.len(), levels.len() * FRAME_SAMPLES * 4);
    assert!(
        bytes.iter().copied().eq(levels
            .iter()
            .flat_map(|level| { level.to_le_bytes().repeat(FRAME_SAMPLES) }))
    );
}

async fn compare(missing: usize, peer: Peer, peer_first: bool) {
    let (input, start, end) = signal(&[OLD; 2][..missing], &[FRESH; 4], OWN);
    assert_eq!((start, end - start), (53, 19));
    let (_, service) = services();
    let mut stream = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await
        .unwrap()
        .into_inner();
    let arbiter = WakeArbiter::default();
    let (stop, shutdown) = watch::channel(false);
    let mut workers = Vec::new();
    // Finish neither endpoint until both triggers and all voiced frames
    // have been processed. The second microphone hears only the new wake.
    let barrier = end - 7;
    for id in ["living", "hall"] {
        if id == "hall" && peer == Peer::Absent {
            break;
        }
        let (tx, rx) = mpsc::channel(8);
        let task = tokio::spawn(
            RoomPipeline::new(&room(id), FrameSource(rx), Scores, Scores, 0.40)
                .with_arbiter(arbiter.clone())
                .run(
                    service.clone(),
                    Arc::new(SharedShadow::new(SilentShadowStub)),
                    shutdown.clone(),
                ),
        );
        for (index, &level) in input[..barrier].iter().enumerate() {
            // Keep the wake pulse and background fixed. Vary only the
            // sustained evidence in the other room, never the winner's PCM.
            let sample = match id {
                "hall" if index < start => QUIET,
                "hall" if level == FRESH || level == BODY => {
                    level * if peer == Peer::Weak { 0.25 } else { 0.875 }
                }
                _ => level,
            };
            frames(&tx, 1, sample).await;
        }
        wait_for_input(&service, Some(id), barrier as u64).await;
        workers.push((id, tx, task));
    }
    if peer_first {
        workers.reverse();
    }
    for (id, tx, _) in &workers {
        frames(tx, end + 1 - barrier, QUIET).await;
        wait_for_input(&service, Some(id), (end + 1) as u64).await;
    }
    let command = stream.next().await.unwrap().unwrap();
    assert_eq!(command.kind(), Command);
    assert_eq!(command.room_id, "living");
    assert!(!command.utterance_id.is_empty() && command.follow_up_of.is_empty());
    assert_eq!(command.wake_score, 0.90);
    check_pcm(&command.pcm_f32le, &input[start..end]);
    let solo = peer == Peer::Absent;
    let ambiguous = peer == Peer::NearTie;
    // LP3 intentionally requires an uncontested winner. A yielded peer
    // removes that condition even when it cannot make the source ambiguous.
    // A competing microphone changes attribution, never which prefix
    // was discarded on the channel that actually won the election.
    let cut = missing != 0;
    assert_eq!(command.uncontested_wake, solo);
    assert_eq!(command.ambiguous_source, ambiguous);
    assert_eq!(command.leading_speech_cut, cut);

    // Poll even the losing reserve after the election. Then send exactly
    // one unaddressed segment, long enough for either kind of publication.
    for (id, tx, _) in &workers {
        frames(tx, 7, QUIET).await;
        frames(tx, 10, if *id == "living" { FRESH } else { QUIET }).await;
        frames(tx, 10, QUIET).await;
        wait_for_input(&service, Some(id), (end + 28) as u64).await;
    }
    let next = stream.next().await.unwrap().unwrap();
    let linked = !cut && !ambiguous;
    assert_eq!(next.room_id, "living");
    assert!(!next.utterance_id.is_empty() && next.utterance_id != command.utterance_id);
    assert_eq!(next.kind(), if linked { FollowUp } else { Ambient });
    assert!(next.follow_up_of == if linked { &command.utterance_id } else { "" });
    assert_eq!(next.wake_score, 0.);
    assert!(!next.leading_speech_cut && !next.uncontested_wake && !next.ambiguous_source);
    let mut probe = vec![QUIET; if linked { 4 } else { 6 }];
    probe.extend([FRESH; 10]);
    check_pcm(&next.pcm_f32le, &probe);

    stop.send_replace(true);
    for (_, _tx, task) in workers {
        task.await.unwrap().unwrap();
    }
    assert!(stream.next().now_or_never().is_none());
    let mics = service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(mics.microphones.len(), if solo { 1 } else { 2 });
    for mic in mics.microphones {
        let w = mic.wake.unwrap();
        let counts = (w.detected, w.no_speech, w.selected, w.published, w.yielded);
        match mic.room_id.as_str() {
            "living" => assert_eq!(counts, (2, 1, 1, 1, 0)),
            "hall" => assert_eq!(counts, (1, 0, 0, 0, 1)),
            _ => panic!("unexpected microphone"),
        }
        assert_eq!(w.incomplete + w.dropped + w.recovered, 0);
    }
    eprintln!(
        "HF76-D missing={missing} peer={peer:?} peer_first={peer_first} solo={solo} ambiguous={ambiguous} cut={cut} next={:?}",
        next.kind()
    );
}

#[tokio::test]
async fn same_pcm_and_missing_prefix_across_room_elections() {
    tokio::time::timeout(Duration::from_secs(15), async {
        for missing in 0..=2 {
            compare(missing, Peer::Absent, false).await;
            for peer in [Peer::Weak, Peer::NearTie] {
                for peer_first in [false, true] {
                    compare(missing, peer, peer_first).await;
                }
            }
        }
    })
    .await
    .unwrap();
}
