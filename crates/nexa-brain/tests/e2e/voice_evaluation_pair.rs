//! Real Brain control, audio and ML sockets. No HomeDependencies, no hardware.
//! The mock audio listener and this simulated peer share a UID and PID.
use super::*;
use nexa_brain::clients::channel;
use nexa_household::Clock;
use nexa_proto::{
    pair,
    v1::{
        ReviewDirective, ReviewFetch, ReviewFrame, ReviewGrant, ReviewHello, ReviewSealed,
        review_directive::Body as Directive, review_frame::Body as Frame,
        review_ingress_client::ReviewIngressClient,
    },
};
use ring::digest::{SHA256, digest};
use tokio::{sync::mpsc, time::timeout};
use tokio_stream::wrappers::ReceiverStream;
use zeroize::Zeroizing;

const BOOT: Option<u64> = Some(0);
const WAIT: Duration = Duration::from_secs(2);

#[path = "voice_incomplete.rs"]
mod incomplete;

struct Link {
    outgoing: mpsc::Sender<ReviewFrame>,
    incoming: tonic::Streaming<ReviewDirective>,
}

async fn exchange(h: &Harness, epoch: Option<u64>, cap_levels: bool) -> Result<Link> {
    let socket = h.config.core.paths.runtime_dir.join("brain.sock");
    let mut client = ReviewIngressClient::new(channel(&socket));
    let (outgoing, frames) = mpsc::channel(2);
    // The server requires the greeting *before* it sends the response headers.
    outgoing
        .try_send(ReviewFrame {
            body: Some(Frame::Hello(ReviewHello {
                capture_epoch: epoch,
                cap_levels,
            })),
        })
        .map_err(|_| tonic::Status::internal("fixture greeting"))?;
    let incoming = client
        .exchange(ReceiverStream::new(frames))
        .await?
        .into_inner();
    Ok(Link { outgoing, incoming })
}

async fn denied(h: &Harness, epoch: Option<u64>) -> Result {
    denied_with_levels(h, epoch, false).await
}

async fn denied_with_levels(h: &Harness, epoch: Option<u64>, cap_levels: bool) -> Result {
    let response = timeout(WAIT, exchange(h, epoch, cap_levels)).await?;
    let error = response.err().ok_or("unexpected paired stream")?;
    assert_eq!(
        error
            .downcast_ref::<tonic::Status>()
            .map(tonic::Status::code),
        Some(Code::Unavailable)
    );
    Ok(())
}

impl Link {
    async fn open(h: &Harness) -> Result<(Self, ReviewGrant)> {
        Self::open_with_levels(h, false).await
    }

    async fn open_with_levels(h: &Harness, cap_levels: bool) -> Result<(Self, ReviewGrant)> {
        let mut link = timeout(WAIT, exchange(h, BOOT, cap_levels)).await??;
        let Some(Directive::Grant(grant)) = link.next().await? else {
            return Err("grant required before fetch".into());
        };
        assert_eq!(grant.capture_epoch, BOOT);
        assert_eq!(grant.cap_levels, cap_levels);
        assert_eq!(grant.issued_at_unix_ms, u64::try_from(h.clock.now())?);
        assert_eq!(grant.since_unix_ms, grant.issued_at_unix_ms);
        assert_eq!(grant.room_ids, ["cocina", "escritorio", "hall", "living"]);
        assert_eq!(grant.session.len(), 16);
        assert!(grant.session.iter().any(|&b| b != 0));
        Ok((link, grant))
    }

    async fn next(&mut self) -> Result<Option<Directive>> {
        timeout(WAIT, self.incoming.message())
            .await??
            .map(|msg| msg.body.ok_or_else(|| "missing directive body".into()))
            .transpose()
    }

    async fn fetch(
        &mut self,
        grant: &ReviewGrant,
        clip: &v1::AudioUtterance,
    ) -> Result<ReviewFetch> {
        let request = loop {
            match self.next().await? {
                Some(Directive::Fetch(fetch)) => break fetch,
                Some(Directive::Grant(renewal)) => {
                    assert!(renewal.session == grant.session);
                    assert_eq!(renewal.since_unix_ms, grant.since_unix_ms);
                }
                None => return Err("missing paired fetch".into()),
            }
        };
        assert!(request.session == grant.session);
        assert_eq!(request.utterance_id, clip.utterance_id);
        assert_eq!(request.room_id, clip.room_id);
        assert_eq!(request.capture_epoch, BOOT);
        assert_eq!(request.captured_at_unix_ms, clip.captured_at_unix_ms);
        assert_eq!(
            request.audio_start_bound_unix_ms,
            clip.audio_start_bound_unix_ms
        );
        assert_eq!(
            Some(request.live_channel),
            clip.channels.as_ref().and_then(|c| c.live_channel)
        );
        assert_eq!(request.samples as usize * 4, clip.pcm_f32le.len());
        assert!(request.active_sha256 == digest(&SHA256, &clip.pcm_f32le).as_ref());
        assert!(request.ticket > 0);
        assert_eq!(request.exchange_key.len(), 32);
        Ok(request)
    }

    async fn send(&self, reply: ReviewSealed) -> Result {
        self.outgoing
            .send(ReviewFrame {
                body: Some(Frame::Sealed(reply)),
            })
            .await?;
        Ok(())
    }

    // Keep the sender alive and require EOF without another frame,
    // a new command or a manual client disconnect.
    async fn closed(&mut self) -> Result {
        assert!(self.next().await?.is_none());
        Ok(())
    }
}

fn clip(h: &Harness, id: u8, frames: u32, live: usize) -> Result<v1::AudioUtterance> {
    let now = u64::try_from(h.clock.now())?;
    let n = u64::from(frames) * 1280;
    let negative = if frames == 1 { 8192_u64 } else { 12288 };
    let mut energy = vec![4096_u64.pow(2) * n; 2];
    energy[1 - live] = (negative.pow(2) + 2048_u64.pow(2)) * n / 2;
    Ok(v1::AudioUtterance {
        utterance_id: format!("a383aed0-890f-42c5-ad87-b70109a47c{id:02x}"),
        room_id: "living".into(),
        capture_epoch: 0,
        // Bound the wake at the end of up to 2 seconds of pre-roll.
        captured_at_unix_ms: now - (n / 16).saturating_sub(2_000),
        audio_start_bound_unix_ms: now - n / 16,
        kind: Kind::Command.into(),
        sample_rate: 16_000,
        pcm_f32le: 0.125_f32.to_le_bytes().repeat(n as usize),
        wake_score: 0.98,
        rms: 0.125,
        channels: Some(v1::ChannelComparison {
            live_channel: Some(live as u32),
            voice_frames: frames,
            background_frames: 0,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
        }),
        ..Default::default()
    })
}

async fn submit(h: &mut Harness, events: &mut Events, clip: &v1::AudioUtterance) -> Result {
    h.capture.send(Ok(clip.clone())).await?;
    rejected(events, &clip.utterance_id).await?;
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    Ok(())
}

fn reply(request: &ReviewFetch) -> Result<ReviewSealed> {
    let first = if request.samples == 1280 {
        -8192_i16
    } else {
        -12288
    };
    let pair = [first.to_le_bytes(), 2048_i16.to_le_bytes()].concat();
    let pcm = Zeroizing::new(pair.repeat(request.samples as usize / 2));
    pair::seal(request, pcm).ok_or_else(|| "synthetic sealing failed".into())
}

fn assert_pair_counts(trials: &Value, frames: u32) {
    // Both fixture channels are strong throughout. Each 80 ms frame
    // contributes four 20 ms blocks, minus one at the shifted boundary.
    let steady = |blocks: u32| {
        json!({
            "blocks": blocks, "both_quiet": 0,
            "live_quiet_other_strong": 0, "other_quiet_live_strong": 0,
            "live_gap": 0, "other_gap": 0
        })
    };
    let expected = json!({"aligned": steady(4 * frames), "shifted": steady(4 * frames - 1)});
    for name in ["neutral", "other_neutral", "peak", "hp100"] {
        let view = &trials[name];
        let pair = name == "other_neutral" && frames > 1;
        // The one-frame fixture is ineligible for levels and comparison.
        let fields = if frames == 1 {
            3
        } else {
            5 + usize::from(pair)
        };
        assert_eq!(view.as_object().map(|v| v.len()), Some(fields));
        assert_eq!(view.get("paired_windows"), pair.then_some(&expected));
    }
}

async fn paired_neutrals(frames: u32, live: usize, ambiguous: bool) -> Result {
    let (mut h, ha, llm, mut events) = setup_with_home(false).await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    let (mut link, grant) = Link::open(&h).await?;
    h.clock.advance(8);
    let mut u = clip(&h, 1, frames, live)?;
    u.ambiguous_source = ambiguous;
    submit(&mut h, &mut events, &u).await?;
    let request = timeout(WAIT, link.fetch(&grant, &u)).await??;
    let sealed = reply(&request)?;
    link.send(sealed.clone()).await?;
    // A replay must close the stream. Any duplicate fetch would appear before EOF.
    link.send(sealed).await?;
    link.closed().await?;
    drop(link);

    for mode in [
        SttMode::Ambient,
        SttMode::Review,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
        SttMode::SignalTrial,
    ] {
        let seen = timeout(Duration::from_secs(9), h.modes.recv()).await?;
        assert_eq!(seen, Some(mode));
        h.clock.advance(1);
    }
    let page = timeout(WAIT, async {
        loop {
            let page = rows(&mut h, &revision).await?;
            if page[0]["signal_trials"].as_object().is_some_and(|views| {
                views.len() == 4 && views.values().all(|v| v["status"] == "done")
            }) {
                break Result::<Value>::Ok(page);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    assert_eq!(page.as_array().map(Vec::len), Some(1));
    let row = &page[0];
    assert_eq!(row["admitted"], false);
    assert_eq!(
        row["evaluation"]["origin"],
        if ambiguous { "ambiguous" } else { "direct" }
    );
    assert_eq!(row["channels"]["live_channel"], live);
    assert_eq!(row["channels"]["frames"], frames);
    assert_eq!(row["text"], "Una frase sin nombre");
    let trials = &row["signal_trials"];
    let evaluation = &row["evaluation"];
    assert!(row.get("rate_replay").is_none());
    assert!(
        trials
            .as_object()
            .is_some_and(|views| { views.values().all(|v| v.get("rate_replay").is_none()) })
    );
    if frames > 1 {
        assert_eq!(
            evaluation["rate_replay"],
            json!({"peak_11":0.625, "peak_12":0.75, "frame_11":11, "frame_12":12})
        );
        assert_eq!(evaluation["replay"]["primary_ms"], 160);
        assert_eq!(evaluation["replay"]["probe_ms"], 240);
    } else {
        assert!(evaluation.get("rate_replay").is_none());
    }
    assert_eq!(trials["neutral"]["text"], "Nexa, prendé la luz");
    assert_eq!(trials["neutral"]["guess"]["intent"], "light_on");
    if ambiguous {
        assert!(trials["neutral"]["guess"]["target"].is_null());
    }
    assert_eq!(trials["other_neutral"]["text"], "Nexa, apagá el escritorio");
    assert_eq!(trials["other_neutral"]["guess"]["intent"], "room_off");
    assert_pair_counts(trials, frames);
    if frames == 1 {
        assert!(trials.as_object().is_some_and(|t| {
            t.values()
                .all(|v| v.get("levels").is_none() && v.get("replay").is_none())
        }));
    } else {
        for (name, peak) in [
            ("neutral", 4096),
            ("other_neutral", 12288),
            ("peak", 16384),
            ("hp100", 16068),
        ] {
            let view = &trials[name];
            let stats = &view["levels"];
            assert_eq!(stats["samples"], frames * 1280);
            assert_eq!(stats["peak_abs"], peak);
            assert_eq!(stats["rails"], 0);
            assert_eq!(
                stats["repeat_frames"],
                if name == "hp100" { 0 } else { frames - 1 }
            );
        }
        assert_eq!(trials["other_neutral"]["levels"]["x4_limit"], frames * 640);
        assert_eq!(trials["neutral"]["levels"]["x4_limit"], 0);
        assert_eq!(trials["peak"]["levels"]["x2_limit"], frames * 1280);
    }
    // A reviewer lacking conversation access must not get the fourth text.
    let denied = h
        .client
        .query_voice_captures(v1::VoiceCaptureQueryRequest {
            actor: Some(actor(
                Role::Operator,
                &[P::AdminManage, P::VoicesRead, P::VoicesReview],
            )),
            query_json: json!({
                "view":"private_review", "revision":revision, "room_id":"living", "before":0
            })
            .to_string(),
        })
        .await;
    assert_eq!(denied.err().map(|s| s.code()), Some(Code::PermissionDenied));
    assert!(h.tail.requests.lock().await.is_empty());
    private_review::private_mode(&mut h, false).await?;
    private_review::assert_closed(&mut h, &revision).await;
    assert_eq!(status(&mut h).await?.saved_requests, 0);
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn paired_single_frame_zero_epoch_is_private_once_only() -> Result {
    paired_neutrals(1, 0, false).await
}

#[tokio::test]
async fn paired_maximum_crop_reverse_direction_is_private_once_only() -> Result {
    paired_neutrals(87, 1, false).await
}

#[tokio::test]
async fn paired_uncertain_location_does_not_guess_a_destination_or_admit_the_request() -> Result {
    paired_neutrals(33, 0, true).await
}

#[tokio::test]
async fn paired_grants_require_consent_presence_and_only_offer_complete_winning_crops() -> Result {
    let (mut h, ha, llm, mut events) = setup_with_home(false).await?;
    denied(&h, BOOT).await?;
    let expected_revision = status(&mut h).await?.revision;
    let legacy = h
        .client
        .set_command_review(v1::SetCommandReviewRequest {
            actor: Some(reviewer()),
            enabled: Some(true),
            consent_confirmed: true,
            conversation_consent_confirmed: false,
            expected_revision,
        })
        .await?
        .into_inner();
    assert!(legacy.enabled && !legacy.private_mode);
    denied(&h, BOOT).await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    denied(&h, None).await?;
    h.ambient_ready.store(false, Ordering::SeqCst);
    denied(&h, BOOT).await?;
    h.ambient_ready.store(true, Ordering::SeqCst);
    h.clock.advance(1);
    let (mut link, grant) = Link::open(&h).await?;
    denied(&h, BOOT).await?;

    for i in 0..7 {
        h.clock.advance(1);
        let mut u = clip(&h, i, 1, 0)?;
        match i {
            0 => u.leading_speech_cut = true,
            1 => {
                u.ambiguous_source = true;
                u.leading_speech_cut = true;
            }
            2 => u.kind = Kind::MultiRateWake.into(),
            3 => u.follow_up_of = "prior".into(),
            4 => u.capture_epoch = 1,
            5 => u.continues_segment = true,
            // Inside the private window but not fully after this grant.
            _ => u.audio_start_bound_unix_ms = grant.since_unix_ms,
        }
        submit(&mut h, &mut events, &u).await?;
    }
    // A valid direct command is a FIFO barrier. A timeout alone could hide a
    // broken connection, or a previous offer could be attributed to this clip.
    h.clock.advance(1);
    let valid = clip(&h, 7, 1, 0)?;
    submit(&mut h, &mut events, &valid).await?;
    let request = timeout(WAIT, link.fetch(&grant, &valid)).await??;
    // Authentically sealed but inconsistent with the opposite channel totals.
    let bad = pair::seal(&request, Zeroizing::new(vec![0; 2560])).ok_or("sealing failed")?;
    link.send(bad).await?;
    link.closed().await?;
    let page = rows(&mut h, &revision).await?;
    let all = page.as_array().ok_or("missing private rows")?;
    assert_eq!(all.len(), 8);
    assert!(
        all.iter()
            .all(|r| r["signal_trials"].get("other_neutral").is_none())
    );
    assert!(h.tail.requests.lock().await.is_empty());
    private_review::private_mode(&mut h, false).await?;
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn paired_two_offers_in_one_room_complete_in_reverse_without_becoming_commands() -> Result {
    let (mut h, ha, llm, mut events) = setup_with_home(false).await?;
    private_review::private_mode(&mut h, true).await?;
    let revision = status(&mut h).await?.revision;
    let (mut link, grant) = Link::open(&h).await?;
    h.clock.advance(4);
    let a = clip(&h, 1, 33, 0)?;
    submit(&mut h, &mut events, &a).await?;
    let first = timeout(WAIT, link.fetch(&grant, &a)).await??;
    h.clock.advance(1);
    let b = clip(&h, 2, 1, 0)?;
    submit(&mut h, &mut events, &b).await?;
    let second = timeout(WAIT, link.fetch(&grant, &b)).await??;
    assert_ne!(first.ticket, second.ticket);
    link.send(reply(&second)?).await?;
    link.send(reply(&first)?).await?;
    timeout(WAIT, async {
        loop {
            let page = rows(&mut h, &revision).await?;
            let list = page.as_array().ok_or("missing private rows")?;
            if list.len() == 2
                && list.iter().all(|r| {
                    r["admitted"] == false
                        && r["signal_trials"]["other_neutral"]["status"] == "pending"
                })
            {
                break Result::<()>::Ok(());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await??;
    private_review::private_mode(&mut h, false).await?;
    link.closed().await?;
    quiet(h, ha, llm, events).await
}

#[tokio::test]
async fn paired_visitors_close_an_idle_stream_and_pending_bytes_never_cross_windows() -> Result {
    let (mut h, ha, llm, mut events) = setup_with_home(false).await?;
    private_review::private_mode(&mut h, true).await?;
    let before = status(&mut h).await?.revision;
    let (mut old, old_grant) = Link::open(&h).await?;
    h.clock.advance(1);
    let u = clip(&h, 1, 1, 0)?;
    submit(&mut h, &mut events, &u).await?;
    let fetch = timeout(WAIT, old.fetch(&old_grant, &u)).await??;
    let previous = reply(&fetch)?;

    private_review::private_mode(&mut h, false).await?;
    // No outgoing message, clock change or further RPC to prompt revocation.
    old.closed().await?;
    denied(&h, BOOT).await?;
    private_review::assert_closed(&mut h, &before).await;
    assert_eq!(status(&mut h).await?.saved_requests, 0);

    h.clock.advance(1);
    private_review::private_mode(&mut h, true).await?;
    let after = status(&mut h).await?.revision;
    assert_ne!(before, after);
    let (mut new, grant) = Link::open(&h).await?;
    assert!(grant.session != old_grant.session);
    assert!(grant.since_unix_ms > old_grant.since_unix_ms);
    assert_eq!(rows(&mut h, &after).await?, json!([]));
    h.clock.advance(1);
    let fresh = clip(&h, 2, 1, 0)?;
    submit(&mut h, &mut events, &fresh).await?;
    let pending = timeout(WAIT, new.fetch(&grant, &fresh)).await??;
    // Identical ticket, room, epoch, content and sample count. The new
    // connection has a different key and an independently bound fetch.
    assert_eq!(pending.ticket, previous.ticket);
    assert!(pending.exchange_key != fetch.exchange_key);
    new.send(previous).await?;
    new.closed().await?;
    let page = rows(&mut h, &after).await?;
    assert_eq!(page.as_array().map(Vec::len), Some(1));
    assert!(page[0]["signal_trials"].get("other_neutral").is_none());
    private_review::assert_closed(&mut h, &before).await;
    assert!(h.tail.requests.lock().await.is_empty());
    private_review::private_mode(&mut h, false).await?;
    quiet(h, ha, llm, events).await
}
