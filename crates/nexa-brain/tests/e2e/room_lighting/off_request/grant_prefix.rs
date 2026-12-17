//! HF27. Conditional Brain replay of the two shortened primary outputs of
//! nexa-audiod/tests/room_pipeline/channels/grant_prefix.rs at 0b9a6203.
//! That fixture checks the exact mono samples and observes a real Quiet.
//! Here the mock STT gets zeroes of the same length and scripted responses.
//! This measures admission given a transcript, never recognition of a syllable.
use super::*;
use nexa_household::Clock;
use v1::CommandTailState as Tail;

const ID: &str = "grant-prefix";
const SAMPLES: usize = 29 * 1280; // 15 previous + W0 + 3 voiced + 10 quiet

async fn replay(
    cut: bool,
    bound: bool,
    text: &str,
    tail: Option<Tail>,
    veto: Option<&str>,
) -> Result {
    let (mut h, ha, mut events) = lit_desk().await?;
    // Simulated pacing, one 80 ms frame at a time. The native test runs
    // accelerated, so reproduce presence of time evidence, not wall dates.
    h.clock.advance(5);
    let now = u64::try_from(h.clock.now())?;
    let clip = v1::AudioUtterance {
        utterance_id: ID.into(),
        room_id: "escritorio".into(),
        kind: Kind::Command.into(),
        wake_score: 0.9,
        uncontested_wake: true,
        leading_speech_cut: cut,
        rms: nexa_audiod::dsp::frame_rms(
            &[
                &[0.125; 15][..],
                &[0.75],
                &[0.125; 3],
                &[32.0 / 32768.0; 10],
            ]
            .concat(),
        ),
        captured_at_unix_ms: now - 13 * 80,
        audio_start_bound_unix_ms: if bound { now - 29 * 80 } else { 0 },
        ..Default::default()
    };
    let response = v1::TranscribeResponse {
        text: text.into(),
        model_id: "whisper-v3-turbo".into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    // Arm even the cases that must stop before asking. The harness's
    // default response must never satisfy a request for this utterance.
    let answer = h.tail.hold(ID).await;
    h.capture_scripted_at(clip, SAMPLES, vec![response; 2])
        .await?;
    if let Some(state) = tail {
        tokio::time::timeout(Duration::from_secs(3), async {
            while h.tail.requests.lock().await.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await?;
        assert_eq!(sent(&ha).await, ["light/turn_on"]);
        assert!(matches!(h.spoken.try_recv(), Err(Empty)));
        h.clock.advance_ms(24 * 80);
        answer
            .send(Ok(v1::CommandTailResult {
                state: state.into(),
            }))
            .map_err(|_| "tail request abandoned")?;
    } else {
        drop(answer);
    }
    let row = turn(&mut events, ID).await?;
    assert_eq!(row["kind"], Kind::Command.as_str_name());
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    let request = v1::WaitForCommandTailRequest {
        utterance_id: ID.into(),
        room_id: "escritorio".into(),
        capture_epoch: 0,
    };
    assert_eq!(
        *h.tail.requests.lock().await,
        vec![request; usize::from(tail.is_some())]
    );
    let Some(reason) = veto else {
        return confirmed_off(h, ha, events, row).await;
    };
    assert_eq!(row["admitted"], false);
    assert_eq!(row["reason"], reason);
    if reason == "unverified_wake" {
        assert_eq!(row["wake_gate"], "missing_initial_name");
    }
    assert!(matches!(h.spoken.try_recv(), Err(Empty)));
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await, ["light/turn_on"]);
    Ok(())
}

#[tokio::test]
async fn shortened_primary_with_literal_read_still_needs_tail_and_no_cut() -> Result {
    // Renewal inside frame 7. VAD from 9 vs 4 yields the same retained
    // samples 9..38 but only the latter has a preceding-speech veto.
    replay(false, true, VOSEO, Some(Tail::Quiet), None).await?;
    replay(true, true, VOSEO, None, Some("preceding_speech_cut")).await?;
    replay(
        false,
        true,
        VOSEO,
        Some(Tail::Unspecified),
        Some("speech_tail_unavailable"),
    )
    .await?;
    replay(false, true, "Apagá la luz", None, Some("unverified_wake")).await
}

#[tokio::test]
async fn renewal_in_the_retained_suffix_removes_review_timing_not_the_command() -> Result {
    // Renewal inside frame 17. The review-only bound is missing, which
    // neither grants a switch nor replaces the literal read or Quiet.
    replay(false, false, VOSEO, Some(Tail::Quiet), None).await
}
