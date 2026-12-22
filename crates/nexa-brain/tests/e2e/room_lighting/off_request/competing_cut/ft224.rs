//! FT224-S. The election precedes recognition. Only the winning waveform
//! reaches Brain. A missing name below the acoustic exception does not prove
//! what a recognizer would have heard on the discarded channel.
use super::*;
use nexa_audiod::arbiter::ArbitrationOutcome;
use std::time::Instant;

const UNNAMED: &str = "Apagá la luz";

#[tokio::test]
async fn hall_claims_first_but_only_a_clear_local_winner_can_switch() -> Result {
    for (hall_gain, winner, ambiguous, text) in [
        (0.25, "escritorio", false, VOSEO),
        // Adjacent levels around 1/sqrt(2) with the same measured floor.
        (90. / 128., "escritorio", false, VOSEO),
        (91. / 128., "escritorio", true, VOSEO),
        (1., "hall", true, VOSEO),
        (2., "hall", false, UNNAMED),
    ] {
        let (mut h, ha, mut events) = lit_desk().await?;
        // Same floor and trigger. Both claims are active before either
        // endpoint closes. Only the sustained speech level differs.
        let level = |room: &str, i| {
            let gain = if room == "hall" { hall_gain } else { 1. };
            match i {
                53..57 => VOICE * gain,
                57 => TRIGGER,
                58..64 => BODY * gain,
                _ => Q,
            }
        };
        let pair = elect(&h, &["hall", "escritorio"], level);
        let (clip, tail) = tokio::time::timeout(Duration::from_secs(5), pair).await??;
        assert_eq!(clip.room_id, winner);
        let suffix: Vec<_> = (53..72)
            .flat_map(|i| level(winner, i).to_le_bytes().repeat(FRAME_SAMPLES))
            .collect();
        assert!(clip.pcm_f32le.ends_with(&suffix));
        assert_eq!(clip.ambiguous_source, ambiguous, "hall gain {hall_gain}");
        assert!(!clip.uncontested_wake && !clip.leading_speech_cut);
        assert_eq!(clip.wake_score, 0.90);
        assert!(clip.parakeet_shadow_text.is_empty() && clip.follow_up_of.is_empty());
        let id = clip.utterance_id.clone();
        let request = wait(&clip);
        submit(&h, clip, tail, text).await?;
        let row = turn(&mut events, &id).await?;
        let tails = h.tail.requests.lock().await.clone();
        assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
        if winner == "escritorio" && !ambiguous {
            assert_eq!(tails, [request]);
            confirmed_off(h, ha, events, row).await?;
            continue;
        }
        assert_eq!(row["admitted"], ambiguous);
        if ambiguous {
            assert_eq!(row["reason"], "ask_explicit_room");
            assert_eq!(tails, [request]);
            assert_eq!(
                receive(&mut h.spoken).await?,
                "Repetí mi nombre y el pedido con la habitación."
            );
            h.playback().await?;
        } else {
            assert_eq!(row["reason"], "unverified_wake");
            assert!(tails.is_empty());
        }
        assert!(h.spoken.try_recv().is_err());
        drop(events);
        h.stop().await?;
        assert_eq!(sent(&ha).await, ["light/turn_on"]);
    }
    Ok(())
}

#[test]
fn a_previous_winner_blocks_a_clearer_room_through_the_trigger_boundary() {
    // The public API accepts synthetic decision instants. This isolates
    // the trigger and endpoint checks without a measured voiced prefix.
    use ArbitrationOutcome::{Won, Yielded};
    let at = |ms| Duration::from_millis(ms);
    let start = Instant::now();
    for (end, next, independent) in [
        (1120, 1500, false),
        (1120, 1501, true),
        (1520, 1520, false),
        (1520, 1521, true),
    ] {
        let arbiter = WakeArbiter::default();
        let hall = arbiter.begin("hall", start, 0.90, VOICE);
        assert_eq!(hall.finish(VOICE, start + at(end)), Won);
        let desk = arbiter.begin("escritorio", start + at(next), 0.99, BODY);
        let result = desk.finish(BODY, start + at(next + 1120));
        let expected = if independent {
            Won
        } else {
            Yielded {
                winner_room: "hall".into(),
            }
        };
        assert_eq!(result, expected, "end={end}, next={next}");
    }
}

#[tokio::test]
async fn denied_capture_consumes_its_id_but_not_the_next_rooms_request() -> Result {
    // Isolate Brain after publication. Neither a second room nor a
    // stronger score makes replaying the same opaque ID a new command.
    let (mut h, ha, mut events) = lit_desk().await?;
    h.capture_from("hall", "first", UNNAMED, Kind::Command, 0.90, "")
        .await?;
    let first = turn(&mut events, "first").await?;
    assert_eq!(first["admitted"], false);
    assert_eq!(first["reason"], "unverified_wake");
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert!(h.tail.requests.lock().await.is_empty());
    assert!(h.spoken.try_recv().is_err());

    h.clock.advance_ms(1501);
    let mut next = primary(&h, "first", VOSEO);
    next.sample_rate = 16_000;
    next.rms = BODY;
    next.pcm_f32le = BODY.to_le_bytes().repeat(11 * FRAME_SAMPLES);
    next.pcm_f32le.resize(19 * FRAME_SAMPLES * 4, 0);
    next.captured_at_unix_ms = u64::try_from(h.clock.now())?;
    next.audio_start_bound_unix_ms = next.captured_at_unix_ms - 4 * 80;
    h.clock.advance_ms(14 * 80);
    h.capture_synthetic_wire(next.clone(), vec![read(VOSEO)])
        .await?;
    next.utterance_id = "fresh".into();
    h.capture.send(Ok(next.clone())).await?;
    let row = turn(&mut events, "fresh").await?;
    let health = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        health
            .detail
            .split("; ")
            .any(|s| s == "duplicate_captures=1")
    );
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    assert_eq!(*h.tail.requests.lock().await, [wait(&next)]);
    confirmed_off(h, ha, events, row).await
}
