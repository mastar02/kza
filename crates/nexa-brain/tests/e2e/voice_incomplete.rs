//! End-to-end private ingress with a live Brain (rehearsal off). The only
//! audio is seven synthetic seconds of S16. No connection to a real home.
use super::*;

#[tokio::test]
async fn a_hard_endpoint_can_only_create_a_private_row_even_when_live_voice_is_enabled() -> Result {
    let (mut h, ha, llm, events) = setup_review(false, false).await?;
    assert!(!h.config.core.audio.voice_evaluation_only);
    denied(&h, BOOT).await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    let (mut link, first) = Link::open(&h).await?;
    assert!(pair::incomplete::enabled(&first));

    // Follow the normal one-second cadence of the actual control socket.
    // Retain the exact interval bounds and only the last renewal's key.
    let mut grant = first;
    for _ in 0..8 {
        h.clock.advance(1);
        let Some(Directive::Grant(next)) = link.next().await? else {
            return Err("missing renewal".into());
        };
        assert!(pair::incomplete::enabled(&next));
        assert!(next.session == grant.session);
        assert!(next.incomplete_keys != grant.incomplete_keys);
        assert_eq!(next.issued_at_unix_ms, grant.issued_at_unix_ms + 1000);
        grant = next;
    }
    let meta = v1::ReviewIncomplete {
        room_id: "living".into(),
        utterance_id: "25b8cf75-1c6c-4876-8ee1-0119949eeddd".into(),
        audio_start_bound_unix_ms: grant.issued_at_unix_ms - 7010,
        captured_at_unix_ms: grant.issued_at_unix_ms - 5010,
        vad_voice_ms: 5000,
        ..Default::default()
    };
    let msg =
        pair::incomplete::seal(&grant, meta, &vec![0.125; 112_000]).ok_or("cannot seal fixture")?;
    for _ in 0..2 {
        link.outgoing
            .send(ReviewFrame {
                body: Some(Frame::Incomplete(msg.clone())),
            })
            .await?;
    }

    let pending = timeout(WAIT, async {
        loop {
            let p = rows(&mut h, &revision).await?;
            if p.as_array().is_some_and(|v| !v.is_empty()) {
                break Result::<Value>::Ok(p);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    assert_eq!(pending.as_array().map(Vec::len), Some(1));
    assert_eq!(pending[0]["kind"], "incomplete");
    assert!(pending[0]["evaluation"].get("primary_status").is_none());
    assert!(pending[0].get("channels").is_none());
    assert!(pending[0]["text"].is_null());
    assert_eq!(pending[0]["admitted"], false);
    assert_eq!(pending[0]["duration_ms"], 7000);
    assert_eq!(pending[0]["evaluation"]["vad_voice_ms"], 5000);
    drop(link);
    for mode in [
        SttMode::Ambient,
        SttMode::Review,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
    ] {
        assert_eq!(
            timeout(Duration::from_secs(9), h.modes.recv()).await?,
            Some(mode)
        );
        h.clock.advance(1);
    }
    let done = timeout(WAIT, async {
        loop {
            let page = rows(&mut h, &revision).await?;
            if page[0]["signal_trials"]
                .as_object()
                .is_some_and(|v| v.len() == 3 && v.values().all(|card| card["status"] == "done"))
            {
                break Result::<Value>::Ok(page);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    assert_eq!(done.as_array().map(Vec::len), Some(1));
    let row = &done[0];
    assert_eq!(row["admitted"], false);
    assert!(row["voice"].is_null() && row["session"].is_null());
    assert_eq!(row["evaluation"]["origin"], "incomplete");
    assert!(row["evaluation"]["first"].is_null());
    assert_eq!(row["evaluation"]["third"]["intent"], "light_off");
    assert!(row["evaluation"]["third"]["target"].is_null());
    assert_eq!(row["evaluation"]["possible_miss"], false);
    assert_eq!(
        row["signal_trials"]["neutral"]["guess"]["intent"],
        "light_on"
    );
    assert_eq!(row["signal_trials"]["peak"]["guess"]["intent"], "light_off");
    assert!(row["signal_trials"]["neutral"]["guess"]["target"].is_null());
    for name in ["neutral", "peak", "hp100"] {
        let levels = &row["signal_trials"][name]["levels"];
        assert_eq!(levels["samples"], 7 * 16_000);
        assert_eq!(levels["rails"], 0);
        assert_eq!(
            levels["repeat_frames"],
            if name == "hp100" { 0 } else { 86 }
        );
    }
    assert!(!done.to_string().contains(&msg.utterance_id));
    assert!(h.tail.requests.lock().await.is_empty());
    let status_before = status(&mut h).await?;
    assert_eq!(
        (
            status_before.saved_requests,
            status_before.saved_segments,
            status_before.retained
        ),
        (1, 0, 0)
    );
    private_review::private_mode(&mut h, false).await?;
    private_review::assert_closed(&mut h, &revision).await;
    assert_eq!(status(&mut h).await?.saved_requests, 0);
    quiet(h, ha, llm, events).await
}
