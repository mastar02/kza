//! Move one 40 ms speaker packet across the second 80 ms VAD call.
//! The same mic, output and successful interruption precede either echo.
//! Barriers order events. Timeouts only guard against hangs.

use super::*;
use tokio::sync::oneshot;
use tokio_stream::wrappers::ReceiverStream;

struct Fence(oneshot::Sender<()>, oneshot::Receiver<()>);

fn fence() -> (Fence, oneshot::Receiver<()>, oneshot::Sender<()>) {
    let (enter, entered) = oneshot::channel();
    let (release, leave) = oneshot::channel();
    (Fence(enter, leave), entered, release)
}

struct GatedVad {
    first: Option<Fence>,
    interrupt: Option<Fence>,
    trigger: Option<Fence>,
}

impl VadEngine for GatedVad {
    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        // Real inference runs on a blocking worker, after the echo check.
        let wait = match samples[0] {
            0.021 => self.first.take(),
            0.022 => self.interrupt.take(),
            0.75 => self.trigger.take(),
            _ => None,
        };
        if let Some(Fence(enter, leave)) = wait {
            enter.send(()).unwrap();
            leave.blocking_recv().unwrap();
        }
        TaggedVad.speech_probability(samples)
    }
}

fn chunk(indices: std::ops::Range<usize>, is_final: bool) -> PlayAudioChunk {
    PlayAudioChunk {
        playback_id: "play-living".into(),
        zone_id: "zone_living".into(),
        barge_in_token: "token-living".into(),
        sample_rate: 24_000,
        pcm_f32le: indices
            .flat_map(|i| output(89, i).to_le_bytes().repeat(6))
            .collect(),
        priority: 1,
        is_final,
    }
}

async fn speaking(lab: &Lab) -> bool {
    lab.service
        .get_zones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner()
        .zones
        .iter()
        .any(|zone| zone.room_id == "living" && zone.speaking)
}

async fn counts(lab: &Lab) -> (u64, u64) {
    let status = lab
        .service
        .get_microphones(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    let wake = status.microphones[0].wake.unwrap();
    (wake.detected, wake.published)
}

fn pcm_bytes(samples: Vec<f32>) -> Vec<u8> {
    samples.into_iter().flat_map(f32::to_le_bytes).collect()
}

async fn late_packet(during_vad: bool) {
    let mut lab = Lab::new().await;
    let (first, started, release_first) = fence();
    let (stop, stopping, release_stop) = fence();
    let (wake, waking, release_wake) = fence();
    let (mic, rx) = mpsc::channel(4);
    let worker = RoomPipeline::new(
        &room("living"),
        Source(rx),
        GatedVad {
            first: Some(first),
            interrupt: Some(stop),
            trigger: Some(wake),
        },
        Detector,
        0.4,
    )
    .with_arbiter(lab.arbiter.clone());
    lab.workers.push(tokio::spawn(worker.run(
        lab.service.clone(),
        Arc::new(SharedShadow::new(Shadow)),
        lab.stop.subscribe(),
    )));

    let (speaker, rx) = mpsc::channel(2);
    let mut client = lab.client.clone();
    let receipt = tokio::spawn(async move {
        client
            .play_audio_stream(ReceiverStream::new(rx))
            .await
            .unwrap()
            .into_inner()
    });
    speaker.send(chunk(0..2400, false)).await.unwrap();
    while !speaking(&lab).await {
        tokio::task::yield_now().await;
    }
    mic.send(Some(blocks(&[0.021]))).await.unwrap();
    started.await.unwrap();
    if !during_vad {
        speaker.send(chunk(2400..2560, true)).await.unwrap();
        lab.ready.notified().await;
    }
    release_first.send(()).unwrap();
    mic.send(Some(blocks(&[0.022]))).await.unwrap();
    stopping.await.unwrap();
    assert!(speaking(&lab).await);
    if during_vad {
        speaker.send(chunk(2400..2560, true)).await.unwrap();
        lab.ready.notified().await;
    }
    release_stop.send(()).unwrap();
    interrupted(receipt).await;
    assert!(!speaking(&lab).await);

    // First post-stop frame is only the reflected final 80 ms of this
    // stream. The next frame is the first independent acoustic trigger.
    let mut rest = echo(89, 0, -0.7);
    rest.extend(blocks(&[0.75, 0.025, 0.025, 0.025, 0.025, 0.025]));
    rest.extend(blocks(&[0.; 11]));
    mic.send(Some(rest)).await.unwrap();
    waking.await.unwrap();
    let before = counts(&lab).await;
    release_wake.send(()).unwrap();
    let command = lab.commands.next().await.unwrap().unwrap();
    let after = counts(&lab).await;
    lab.close().await;

    assert_eq!(command.kind(), UtteranceKind::Command);
    assert_eq!(command.room_id, "living");
    assert_eq!(after, (1, 1));
    assert!(
        command
            .pcm_f32le
            .starts_with(&pcm_bytes(blocks(&[0.021, 0.022])))
    );
    let echo_in_clip =
        command.pcm_f32le[2 * FRAME_SAMPLES * 4..].starts_with(&pcm_bytes(echo(89, 0, -0.7)));
    let masked = command
        .pcm_f32le
        .starts_with(&pcm_bytes(blocks(&[0.021, 0.022, 0., 0.75])));
    assert_eq!(
        (before, echo_in_clip, masked),
        ((0, 0), false, true),
        "wake counts before genuine trigger, raw echo retained, expected onset"
    );
}

#[tokio::test]
async fn packet_written_before_interrupting_frame_is_masked() {
    tokio::time::timeout(Duration::from_secs(5), late_packet(false))
        .await
        .unwrap();
}

#[tokio::test]
async fn packet_written_during_interrupting_frame_is_masked() {
    tokio::time::timeout(Duration::from_secs(5), late_packet(true))
        .await
        .unwrap();
}

#[tokio::test]
async fn reusing_the_public_id_before_consuming_the_old_receipt_starts_a_fresh_onset() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut lab = Lab::new().await;
        let mic = lab.mic("living");
        let old = lab.play("living", 83).await;
        mic.send(Some(blocks(&[0.023, 0.024]))).await.unwrap();
        // The RPC has retired its slot. Delay consumption of the receipt
        // by the caller until the second playback is already speaking.
        while !old.is_finished() {
            tokio::task::yield_now().await;
        }
        let current = lab.play("living", 89).await;
        interrupted(old).await;
        assert!(speaking(&lab).await);
        mic.send(Some(blocks(&[0.021, 0.022]))).await.unwrap();
        interrupted(current).await;
        assert_eq!(counts(&lab).await, (0, 0));
        let mut command = blocks(&[0.75, 0.025, 0.025, 0.025, 0.025, 0.025]);
        command.extend(blocks(&[0.; 11]));
        mic.send(Some(command)).await.unwrap();
        let clip = lab.commands.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Command);
        assert!(
            clip.pcm_f32le
                .starts_with(&pcm_bytes(blocks(&[0.021, 0.022, 0.75])))
        );
        assert_eq!(counts(&lab).await, (1, 1));
        lab.close().await;
    })
    .await
    .unwrap();
}
