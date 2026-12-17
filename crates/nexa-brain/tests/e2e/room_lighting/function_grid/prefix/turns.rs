//! Exercise the same-room boundary on both sides of completed playback.
use super::*;

const PRIME: &str = "ai9-prime";

#[tokio::test]
async fn a_cut_room_command_cannot_steal_an_active_reply_even_with_agreement() -> Result {
    for cut in [false, true] {
        let (mut h, ha, state) =
            house::setup_with(RoomOn, |cfg| configure(cfg, RoomOn, true)).await?;
        let mut events = room_events(&mut h).await?;
        h.clock.advance(10);
        // The audio double delivers the frame, then consults next_stop
        // before acknowledging playback. Hold that boundary without sleeps.
        let audio = h.next_stop.clone();
        let held = audio.lock().await;
        let question = "Nexa, ¿qué hora es?";
        let mut first = command(PRIME, 0.80);
        first.parakeet_shadow_text = question.into();
        first.parakeet_latency_ms = 80;
        h.capture_clip(question, first).await?;
        let clock = decision(&mut events, PRIME, Kind::Command).await?;
        assert_eq!(clock["admitted"], true);
        assert_eq!(clock["path"], Time.path());
        assert_eq!(receive(&mut h.spoken).await?, Time.reply());
        let active = receive(&mut h.played).await?;
        assert!(!active.pcm_f32le.is_empty());
        assert_eq!(active.zone_id, "zone_escritorio");
        tts(&mut events, PRIME, "started").await?;

        h.clock.advance(3);
        let clip = v1::AudioUtterance {
            leading_speech_cut: cut,
            parakeet_shadow_text: DESK_ON.text.into(),
            parakeet_latency_ms: 80,
            follow_up_of: PRIME.into(),
            ..command(TEST, DESK_ON.wake)
        };
        let turn = inject(&h, &mut events, clip, DESK_ON.text).await?;
        drop(held);
        assert_eq!(turn["path"], RoomOn.path());
        rejected(&turn, if cut { CUT } else { "busy_recovery" });
        if !active.is_final {
            let end = h.playback().await?;
            assert!(
                end.iter()
                    .all(|c| c.playback_id == active.playback_id && c.zone_id == active.zone_id)
            );
        }
        tts(&mut events, PRIME, "completed").await?;
        no_child(&mut h, TEST).await?;
        house::check(&catalog(&mut h).await?, &state, RoomOn, false)?;
        drop(events);
        finish(h, ha, &[], &[], 2).await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_named_followup_with_a_cut_spends_the_window_without_a_second_effect() -> Result {
    for cut in [false, true] {
        let (mut h, ha, state) =
            house::setup_with(LightOn, |cfg| configure(cfg, LightOn, true)).await?;
        let mut events = room_events(&mut h).await?;
        h.clock.advance(10);
        let start = "Nexa, prendé la luz";
        h.tail.answer(PRIME, Tail::Quiet).await;
        h.capture_clip(
            start,
            v1::AudioUtterance {
                parakeet_shadow_text: start.into(),
                parakeet_latency_ms: 80,
                ..command(PRIME, 0.80)
            },
        )
        .await?;
        let on = decision(&mut events, PRIME, Kind::Command).await?;
        assert_eq!(on["admitted"], true);
        assert_eq!(on["path"], LightOn.path());
        playback(&mut h, &mut events, PRIME, LightOn.reply()).await?;
        house::check(&catalog(&mut h).await?, &state, LightOn, true)?;

        // The full two-second clip starts after playback. The acoustic
        // parent and the two names do not supply an independent wake.
        h.clock.advance(3);
        let text = "Nexa, apagá la luz del escritorio";
        let clip = v1::AudioUtterance {
            kind: Kind::FollowUp.into(),
            uncontested_wake: false,
            leading_speech_cut: cut,
            follow_up_of: PRIME.into(),
            parakeet_shadow_text: text.into(),
            parakeet_latency_ms: 80,
            ..command(TEST, 0.0)
        };
        let turn = inject(&h, &mut events, clip, text).await?;
        assert_eq!(turn["path"], LightOff.path());
        let mut actions = vec![LightOn];
        if cut {
            rejected(&turn, CUT);
        } else {
            assert_eq!(turn["admitted"], true);
            assert_eq!(turn["reason"], "confirmed_light_followup");
            playback(&mut h, &mut events, TEST, LightOff.reply()).await?;
            actions.push(LightOff);
        }
        // Even when the second turn was vetoed, the first grant is gone
        // at +6 s, inside the normal 8 s lifetime.
        no_child(&mut h, PRIME).await?;
        house::check(&catalog(&mut h).await?, &state, LightOn, cut)?;
        drop(events);
        finish(
            h,
            ha,
            &actions,
            if cut { &[PRIME] } else { &[PRIME, TEST] },
            2,
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn a_competing_source_requires_a_room_but_a_cut_cannot_even_prompt() -> Result {
    for cut in [false, true] {
        let (mut h, ha, state) = house::setup_with(Dim, |cfg| configure(cfg, Dim, true)).await?;
        let mut events = room_events(&mut h).await?;
        h.clock.advance(10);
        let clip = v1::AudioUtterance {
            uncontested_wake: false,
            ambiguous_source: true,
            leading_speech_cut: cut,
            parakeet_shadow_text: LEVEL.text.into(),
            parakeet_latency_ms: 80,
            ..command(TEST, LEVEL.wake)
        };
        let turn = inject(&h, &mut events, clip, LEVEL.text).await?;
        if cut {
            rejected(&turn, CUT);
        } else {
            assert_eq!(turn["admitted"], true);
            assert_eq!(turn["reason"], "ask_explicit_room");
            playback(
                &mut h,
                &mut events,
                TEST,
                "Repetí mi nombre y el pedido con la habitación.",
            )
            .await?;
        }
        no_child(&mut h, TEST).await?;
        house::check_with(&catalog(&mut h).await?, &state, Dim, false, false)?;
        drop(events);
        finish(h, ha, &[], if cut { &[] } else { &[TEST] }, 1).await?;
    }
    Ok(())
}
