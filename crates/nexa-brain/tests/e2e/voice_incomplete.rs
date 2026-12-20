//! End-to-end private ingress with a live Brain (rehearsal off). The only
//! audio is seven synthetic seconds of S16. No connection to a real home.
use super::*;

#[tokio::test]
async fn a_hard_endpoint_can_only_create_a_private_row_even_when_live_voice_is_enabled() -> Result {
    hard_endpoint(false).await
}

#[tokio::test]
async fn negotiated_cap_levels_include_the_last_half_frame_without_admitting_speech() -> Result {
    hard_endpoint(true).await
}

async fn hard_endpoint(cap_levels: bool) -> Result {
    let (mut h, ha, llm, events) = setup_review(false, false).await?;
    assert!(!h.config.core.audio.voice_evaluation_only);
    denied_with_levels(&h, BOOT, cap_levels).await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    let (mut link, first) = Link::open_with_levels(&h, cap_levels).await?;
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
        assert_eq!(next.cap_levels, cap_levels);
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
    let pcm = vec![0.125; 112_000];
    let msg = if cap_levels {
        // Only the active mono signal crosses the socket. Channel 0 is zero
        // for 87 frames and full scale in the remaining 40 ms of the clip.
        let mut other = vec![0_i16; pcm.len()];
        other[87 * 1280..].fill(i16::MIN);
        let sum = other
            .iter()
            .map(|s| u64::from(s.unsigned_abs()).pow(2))
            .sum::<u64>();
        assert_eq!(sum, 640 << 30);
        let live = u64::try_from(pcm.len())? * 4096_u64.pow(2);
        pair::incomplete::seal_with_levels(&grant, meta, &pcm, Some((1, [sum, live])))
    } else {
        pair::incomplete::seal(&grant, meta, &pcm)
    }
    .ok_or("cannot seal fixture")?;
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
    assert!(pending[0]["evaluation"].get("cap_levels").is_none());
    assert!(pending[0]["evaluation"].get("primary_status").is_none());
    assert!(pending[0].get("channels").is_none());
    assert!(pending[0]["text"].is_null());
    assert_eq!(pending[0]["admitted"], false);
    assert_eq!(pending[0]["duration_ms"], 7000);
    assert_eq!(pending[0]["evaluation"]["vad_voice_ms"], 5000);
    if cap_levels {
        // Drain the stream in order. Dropping the whole client after the first
        // row could cancel the queued duplicate before it reaches ingress.
        drop(link.outgoing);
        timeout(WAIT, async {
            while let Some(message) = link.incoming.message().await? {
                let Some(Directive::Grant(next)) = message.body else {
                    return Err("unexpected paired request for a discarded clip".into());
                };
                assert!(next.cap_levels);
            }
            Result::Ok(())
        })
        .await??;
    } else {
        drop(link);
    }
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
    assert!(row["evaluation"].get("cap_levels").is_none());
    if cap_levels {
        check_levels(&mut h, &revision, &msg.utterance_id, row).await?;
    }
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

async fn check_levels(h: &mut Harness, revision: &str, id: &str, row: &Value) -> Result {
    let mut query = json!({
        "view":"private_review", "revision":revision, "room_id":"living", "before":0,
        "quality_reasons":true, "channel_timing":true, "trial_voice":true,
        "turn_signals":true, "voice_bounds":true, "signal_bands":true, "literal_probe":true
    });
    let mut request = v1::VoiceCaptureQueryRequest {
        actor: Some(reviewer()),
        query_json: query.to_string(),
    };
    let previous = private_review::fetch(h, request.clone()).await?;
    for field in ["cap_levels", "ch0_dbfs", "ch1_dbfs"] {
        assert!(!previous.payload_json.contains(field));
    }
    let mut previous: Value = serde_json::from_str(&previous.payload_json)?;
    assert!(row["index"].as_u64().is_some_and(|n| n > 0));
    for key in ["index", "at_ms", "kind", "duration_ms", "admitted"] {
        assert_eq!(previous["rows"][0][key], row[key]);
    }

    query["cap_levels"] = json!(true);
    request.query_json = query.to_string();
    for permission in [
        P::AdminManage,
        P::ConversationsRead,
        P::VoicesRead,
        P::VoicesReview,
    ] {
        let mut limited = request.clone();
        limited
            .actor
            .as_mut()
            .ok_or("missing fixture actor")?
            .permissions
            .retain(|p| *p != permission as i32);
        assert_eq!(
            private_review::fetch(h, limited)
                .await
                .err()
                .map(|e| e.code()),
            Some(Code::PermissionDenied)
        );
    }
    let reply = private_review::fetch(h, request).await?;
    assert!(!reply.payload_json.contains(id));
    let page: Value = serde_json::from_str(&reply.payload_json)?;
    assert_eq!(reply.payload_json, page.to_string());
    assert_eq!(page["rows"].as_array().map(Vec::len), Some(1));
    let measured = &page["rows"][0];
    assert!(measured.get("channels").is_none());
    assert!(measured["signal_trials"].get("other_neutral").is_none());
    // Only the monotonic part of the expiry can advance between these reads.
    let prior = &mut previous["rows"][0];
    let before = prior["expires_at"]
        .as_u64()
        .ok_or("missing previous expiry")?;
    let after = measured["expires_at"]
        .as_u64()
        .ok_or("missing current expiry")?;
    assert!(after > u64::try_from(h.clock.now())? / 1000 && after <= before);
    prior["expires_at"] = json!(after);
    prior["evaluation"]["cap_levels"] = json!({"live":1, "ch0_dbfs":-22, "ch1_dbfs":-18});
    assert_eq!(page, previous);
    Ok(())
}
