//! A live verdict or a concrete admission skip is required for each delivery.

use super::*;

pub(super) struct Observer {
    events: tonic::Streaming<v1::LiveRuntimeEvent>,
    pub(super) skips: Skips,
}

fn commands(h: &mut Harness) -> usize {
    let mut n = 0;
    while let Ok(mode) = h.modes.try_recv() {
        n += usize::from(mode == SttMode::Command);
    }
    n
}

impl Observer {
    pub(super) async fn new(h: &mut Harness) -> Result<Self> {
        let events = h
            .client
            .subscribe_live_events(v1::SubscribeLiveEventsRequest {
                actor: Some(operator()),
            })
            .await?
            .into_inner();
        let skips = Skips::read(h).await?;
        if skips != Skips::default() {
            return Err("nonempty admission history".into());
        }
        Ok(Self { events, skips })
    }

    async fn signal(&mut self, id: &str) -> Result<(Event, Value)> {
        loop {
            let item = self.events.message().await?.ok_or("session stream ended")?;
            let kind = item.kind();
            if !matches!(kind, Event::Turn | Event::Tts) {
                continue;
            }
            let data: Value = serde_json::from_str(&item.payload_json)?;
            // This late invalidation is not a second admission decision.
            if kind == Event::Turn && data["status"] == "action_recorded" {
                continue;
            }
            if item.conversation_id != id {
                return Err("out-of-order session signal".into());
            }
            return Ok((kind, data));
        }
    }

    async fn verdict(
        &mut self,
        h: &mut Harness,
        id: &str,
    ) -> Result<(Value, Option<&'static str>)> {
        loop {
            if let Ok(event) = timeout(Duration::from_millis(10), self.signal(id)).await {
                let (Event::Turn, data) = event? else {
                    return Err("session playback before verdict".into());
                };
                if !data["admitted"].is_boolean() && data["status"] != "failed" {
                    return Err("unknown session verdict".into());
                }
                return Ok((data, None));
            }
            let next = Skips::read(h).await?;
            if let Some(reason) = next.change(&self.skips)? {
                self.skips = next;
                return Ok((Value::Null, Some(reason)));
            }
        }
    }

    async fn playback(&mut self, id: &str, admitted: bool, skip: bool) -> Result<(String, usize)> {
        let mut count = 0;
        let grace = if admitted {
            5000
        } else if skip {
            5
        } else {
            250
        };
        let mut wait = Duration::from_millis(grace);
        while let Ok(event) = timeout(wait, self.signal(id)).await {
            let (Event::Tts, data) = event? else {
                return Err("multiple TURN verdicts for one delivery".into());
            };
            count += 1;
            let status = data["status"].as_str().ok_or("missing playback status")?;
            if status != "started" {
                return Ok((status.into(), count));
            }
            wait = Duration::from_secs(5);
        }
        let status = if admitted || count > 0 {
            "timeout"
        } else {
            "silent"
        };
        Ok((status.into(), count))
    }

    pub(super) async fn deliver(
        &mut self,
        h: &mut Harness,
        row: &Clip,
        packet: &v1::AudioUtterance,
        now: u64,
        dispatches: &Dispatches,
    ) -> Result<Value> {
        let id = &packet.utterance_id;
        let r = &row.reads[0];
        let read = v1::TranscribeResponse {
            text: r.text.clone(),
            avg_logprob: r.avg_logprob,
            compression_ratio: r.compression_ratio,
            no_speech_prob: r.no_speech_prob,
            ..Default::default()
        };
        let inflight = dispatches.enter();
        let start = Instant::now();
        h.session_send(packet.clone(), now, read, row.command_tail.into())
            .await?;
        let (turn, skip) = self.verdict(h, id).await?;
        let decision_ms = start.elapsed().as_millis();
        drop(inflight);
        let admitted = turn["admitted"] == true;
        let (playback, tts) = self.playback(id, admitted, skip.is_some()).await?;
        let mut speech = vec![];
        while let Ok(part) = h.spoken.try_recv() {
            speech.push(part);
        }
        let mut frames = 0;
        while h.played.try_recv().is_ok() {
            frames += 1;
        }
        let mut cancels = 0;
        while h.cancelled.try_recv().is_ok() {
            cancels += 1;
        }
        let requested = commands(h);
        let requests = std::mem::take(&mut *h.tail.requests.lock().await);
        if requests
            .iter()
            .any(|r| r.room_id != ROOM || &r.utterance_id != id || r.capture_epoch != 1)
        {
            return Err("misattributed tail query".into());
        }
        Ok(json!({
            "id":row.id,"clip":row.clip,"admitted":admitted,"reason":turn["reason"],
            "path":turn["path"],"multi_rate_gate":turn["multi_rate_gate"],"failure":turn["code"],
            "command_tail":row.command_tail,"tail_checked":!requests.is_empty(),
            "reads_used":requested.min(1),"reads_requested":requested,"missing_read":requested > 1,
            "playback":playback,"reply":speech.join(" "),"decision_ms":decision_ms,
            "observation_ms":start.elapsed().as_millis(),
            "session":{
                "utterance_id":id,"start_ms":packet.audio_start_bound_unix_ms,
                "wake_ms":packet.captured_at_unix_ms,"now_ms":now,"skip":skip,
                "turn":!turn.is_null(),"tts_events":tts,"speech_parts":speech.len(),
                "playback_frames":frames,"cancel_calls":cancels,"tail_queries":requests.len(),
            },
        }))
    }

    pub(super) async fn finish(&mut self, h: &mut Harness) -> Result {
        if timeout(Duration::from_millis(10), self.signal(""))
            .await
            .is_ok()
            || Skips::read(h).await? != self.skips
            || commands(h) != 0
            || !h.tail.requests.lock().await.is_empty()
            || !h.spoken.is_empty()
            || !h.played.is_empty()
            || !h.cancelled.is_empty()
        {
            return Err("unattributed session activity".into());
        }
        Ok(())
    }
}
