use super::*;

mod archive_work;

#[derive(Clone, Copy)]
pub(super) enum Action {
    Zones,
    ZoneVolume,
    Conversations,
    HaEntities,
    HaActions,
    Llm,
    Cooldown,
    Gpus,
    Services,
    Daemons,
    ReloadMlSlot,
    Restart,
    Cloud,
    CloudWithdraw,
    CommandReview,
    SetCommandReview,
}

pub(super) async fn execute(
    op: Action,
    state: &AppState,
    fields: &Fields,
    lease: &Lease,
) -> Result<Response> {
    use Action::*;
    let brain = &state.clients.brain;
    let audio = &state.clients.audio;
    let id = fields.id();
    let actor = || Some(lease.actor());
    let status = StatusCode::OK;
    let value = match op {
        Zones => json!(
            audio
                .get_zones(Empty {})
                .await?
                .zones
                .into_iter()
                .map(zone)
                .collect::<Vec<_>>()
        ),
        ZoneVolume => {
            exact_fields(&fields.body, &["volume_pct"])?;
            let pct = unsigned(&fields.body, "volume_pct")?;
            if pct > 100 {
                return Err(INVALID);
            }
            let updated = audio
                .set_zone_volume(SetZoneVolumeRequest {
                    zone_id: memory_id(id)?.into(),
                    volume_pct: pct as u32,
                    actor: actor(),
                })
                .await?;
            zone(updated)
        }
        Conversations => {
            let connection =
                state
                    .live
                    .authorize(&fields.headers, lease, ws::Channel::Conversations)?;
            if fields
                .query
                .keys()
                .any(|key| !matches!(key.as_str(), "limit" | "zone"))
            {
                return Err(ApiError(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "conversation_filter_unavailable",
                ));
            }
            let mut rows = projection(
                brain
                    .list_conversations(ListConversationsRequest {
                        limit: fields.limit(100, 200)?,
                        room_id: fields.query("zone").into(),
                        actor: actor(),
                    })
                    .await?
                    .payload_json,
            )?;
            normalize_conversations(&mut rows);
            state
                .live
                .projection(connection, ws::Channel::Conversations, rows)?
        }
        HaEntities => {
            let output = brain
                .get_home_catalog(GetHomeCatalogRequest { actor: actor() })
                .await?;
            let domain = fields.query("domain");
            let entities: Vec<_> = if output.stale {
                vec![]
            } else {
                output
                    .entities
                    .into_iter()
                    .filter(|row| domain.is_empty() || row.domain == domain)
                    .map(entity)
                    .collect()
            };
            json!(entities)
        }
        HaActions => json!(
            brain
                .list_ha_actions(ListHaActionsRequest {
                    limit: fields.limit(50, 200)?,
                    actor: actor()
                })
                .await?
                .receipts
                .into_iter()
                .map(home_receipt)
                .collect::<Vec<_>>()
        ),
        Llm => json!(
            brain
                .get_llm_endpoints(lease.actor())
                .await?
                .endpoints
                .into_iter()
                .map(llm_endpoint)
                .collect::<Vec<_>>()
        ),
        Cooldown => {
            brain
                .clear_llm_cooldown(ClearLlmCooldownRequest {
                    endpoint_id: id.into(),
                    actor: actor(),
                })
                .await?;
            json!({"ok":true,"endpoint_id":id})
        }
        Gpus => json!(state.system.gpus().await),
        Services => json!(state.system.services().await),
        Daemons => {
            let (audio_res, brain_res, memory_res, ml_res) = tokio::join!(
                audio.get_health(Empty {}),
                brain.get_health(Empty {}),
                state.clients.memory.get_health(lease.actor()),
                state.clients.ml.get_health(Empty {}),
            );
            let daemons = json!({
                "audio": daemon_health("nexa-audiod", audio_res),
                "brain": daemon_health("nexa-brain", brain_res),
                "memory": daemon_health("nexa-memoryd", memory_res),
                "ml": ml_daemon_health(ml_res),
            });
            json!({ "daemons": daemons })
        }
        ReloadMlSlot => {
            let slot_id = memory_id(id)?;
            let resp = state
                .clients
                .ml
                .reload_model(ReloadModelRequest {
                    slot_id: slot_id.into(),
                    actor: actor(),
                })
                .await?;
            json!({
                "ok": true,
                "slot_id": slot_id,
                "state": health_state_name(resp.state),
                "detail": resp.detail,
            })
        }
        Restart => {
            if !crate::sys::restartable(id) {
                return Err(MonitorError::Denied.into());
            }
            state.system.restart(id).await?;
            json!({"ok":true,"service":id,"command_completed":true})
        }
        CommandReview => review(
            brain
                .get_command_review(ActorRequest { actor: actor() })
                .await?,
        ),
        SetCommandReview => {
            let enabled = boolean(&fields.body, "enabled")?;
            let conversation_consent_confirmed =
                fields.body.get("conversation_consent_confirmed").is_some();
            let (expected_revision, consent_confirmed) = if enabled {
                if conversation_consent_confirmed {
                    lease.require(&[
                        AdminManage,
                        ConversationsRead,
                        VoicesRead,
                        VoicesReview,
                        AmbientControl,
                    ])?;
                    if !boolean(&fields.body, "conversation_consent_confirmed")? {
                        return Err(INVALID);
                    }
                    exact_fields(
                        &fields.body,
                        &[
                            "enabled",
                            "expected_revision",
                            "consent_confirmed",
                            "conversation_consent_confirmed",
                        ],
                    )?;
                } else {
                    exact_fields(
                        &fields.body,
                        &["enabled", "expected_revision", "consent_confirmed"],
                    )?;
                }
                let revision = string(&fields.body, "expected_revision")?;
                if revision.is_empty()
                    || revision.len() > 64
                    || !boolean(&fields.body, "consent_confirmed")?
                {
                    return Err(INVALID);
                }
                (revision.to_owned(), true)
            } else {
                exact_fields(&fields.body, &["enabled"])?;
                (String::new(), false)
            };
            review(
                brain
                    .set_command_review(SetCommandReviewRequest {
                        actor: actor(),
                        enabled: Some(enabled),
                        expected_revision,
                        consent_confirmed,
                        conversation_consent_confirmed,
                    })
                    .await?,
            )
        }
        Cloud => cloud(brain.get_cloud_consent(lease.actor()).await?, false),
        CloudWithdraw => cloud(
            brain
                .withdraw_cloud_consent(WithdrawCloudConsentRequest { actor: actor() })
                .await?,
            true,
        ),
    };
    Ok((status, Json(value)).into_response())
}

// Keep 64-bit energy sums inside KZA. Compare the same two frame classes
// on each channel, without inferring which channel transcribes better.
fn channel_totals(t: &ChannelTotals) -> Option<Value> {
    if t.segments == 0
        || t.segments > t.frames
        || t.voice_frames.checked_add(t.background_frames)? > t.frames
        || [
            t.voice_energy.len(),
            t.background_energy.len(),
            t.clipped_samples.len(),
            t.zero_frames.len(),
        ] != [2; 4]
        || t.zero_frames.iter().any(|&zeros| zeros > t.frames)
    {
        return None;
    }
    let ratio = |index: usize| {
        let (voice, background) = (t.voice_energy[index], t.background_energy[index]);
        if voice == 0 || background == 0 || t.voice_frames == 0 || t.background_frames == 0 {
            return None;
        }
        let voice_power = voice as f64 / f64::from(t.voice_frames);
        let background_power = background as f64 / f64::from(t.background_frames);
        Some(10.0 * (voice_power / background_power).log10())
    };
    Some(json!({
        "segments":t.segments, "frames":t.frames, "voice_frames":t.voice_frames,
        "background_frames":t.background_frames, "power_ratio_db":[ratio(0), ratio(1)],
        "clipped_samples":t.clipped_samples, "zero_frames":t.zero_frames
    }))
}

fn review(v: CommandReviewStatus) -> Value {
    let mut result = json!({
        "enabled":v.enabled,"revision":v.revision,"retained":v.retained,"capacity":v.capacity,
        "max_hours":v.max_hours,"compared":v.compared,"matches_160":v.matches_160,
        "matches_320":v.matches_320,"errors":v.errors,"preferred_padding_ms":v.preferred_padding_ms,
        "rooms":v.rooms,"persistence_failed":v.persistence_failed,
        "skipped_unverified":v.skipped_unverified,"skipped_boundary":v.skipped_boundary
    });
    if let Some(only) = v.voice_evaluation_only {
        result["voice_evaluation_only"] = only.into();
    }
    if !v.private_mode {
        return result;
    }
    let private = json!({
        "private_mode":v.private_mode,"saved_requests":v.saved_requests,"saved_segments":v.saved_segments,
        "rechecked":v.rechecked,"archive_skipped":v.archive_skipped,"archive_evicted":v.archive_evicted,
        "recheck_failed":v.recheck_failed,"archive_seconds":v.archive_seconds,"archive_limit_mib":v.archive_limit_mib,
        "voice_uncertain":v.voice_uncertain,"archive_sessions":v.archive_sessions,"recheck_changed":v.recheck_changed,
        "archive_unverified":v.archive_unverified,"archive_boundary":v.archive_boundary,"archive_unreadable":v.archive_unreadable
    });
    if let (Some(target), Value::Object(extra)) = (result.as_object_mut(), private) {
        target.extend(extra);
    }
    // A diagnostic inconsistency must not mask the confirmed pause/erase state.
    if v.comparison_changed <= v.comparison_completed {
        result["comparison_completed"] = v.comparison_completed.into();
        result["comparison_failed"] = v.comparison_failed.into();
        result["comparison_changed"] = v.comparison_changed.into();
        result["possible_wake_misses"] = v.possible_wake_misses.into();
    } else {
        tracing::warn!("Omitting inconsistent private review comparison counters");
    }
    if v.enabled
        && !v.persistence_failed
        && let Some(totals) = v.channel_totals.as_ref().and_then(channel_totals)
    {
        result["channel_totals"] = totals;
    }
    if let Some(work) = archive_work::summary(&v) {
        result["archive_work"] = work;
    } else if v.enabled && !v.persistence_failed && v.archive_work.is_some() {
        result["archive_work_unavailable"] = true.into();
    }
    result
}

#[test]
fn paired_channel_power_is_normalized_and_unavailable_without_both_classes() {
    let mut totals = ChannelTotals {
        segments: 1,
        frames: 3,
        voice_frames: 2,
        background_frames: 1,
        voice_energy: vec![1 << 60, 2],
        background_energy: vec![1 << 59, 10],
        clipped_samples: vec![0, 0],
        zero_frames: vec![0, 0],
    };
    let ratios =
        |t: &ChannelTotals| channel_totals(t).unwrap_or_default()["power_ratio_db"].clone();
    assert_eq!(ratios(&totals), json!([0.0, -10.0]));
    totals.voice_energy[1] = 0;
    assert_eq!(ratios(&totals), json!([0.0, null]));
    totals.background_energy[0] = 0;
    assert_eq!(ratios(&totals), json!([null, null]));
    totals.voice_energy = vec![1, 2];
    totals.background_energy = vec![1, 2];
    totals.background_frames = 0;
    assert_eq!(ratios(&totals), json!([null, null]));
    totals.voice_frames = 0;
    totals.background_frames = 1;
    assert_eq!(ratios(&totals), json!([null, null]));
}

#[test]
fn evaluation_mode_is_independent_of_review_and_absent_on_older_brains() {
    assert!(
        review(CommandReviewStatus::default())
            .get("voice_evaluation_only")
            .is_none()
    );
    for private_mode in [false, true] {
        for enabled in [false, true] {
            for blocked in [false, true] {
                let status = review(CommandReviewStatus {
                    voice_evaluation_only: Some(blocked),
                    private_mode,
                    enabled,
                    ..Default::default()
                });
                assert_eq!(status["voice_evaluation_only"], blocked);
            }
        }
    }
}

#[test]
fn missing_invalid_and_paused_measurements_leave_status_available_without_channels() {
    let totals = ChannelTotals {
        segments: 1,
        frames: 8,
        voice_frames: 3,
        background_frames: 4,
        voice_energy: vec![10, 10],
        background_energy: vec![2, 2],
        clipped_samples: vec![0, 0],
        zero_frames: vec![0, 0],
    };
    let status = CommandReviewStatus {
        enabled: true,
        private_mode: true,
        channel_totals: Some(totals.clone()),
        ..Default::default()
    };
    let omitted = |v| review(v).get("channel_totals").is_none();
    assert!(!omitted(status.clone()));
    for state in [
        CommandReviewStatus {
            enabled: false,
            ..status.clone()
        },
        CommandReviewStatus {
            persistence_failed: true,
            ..status.clone()
        },
        CommandReviewStatus {
            private_mode: false,
            ..status.clone()
        },
        CommandReviewStatus {
            channel_totals: None,
            ..status.clone()
        },
    ] {
        assert!(omitted(state));
    }
    for bad in [
        ChannelTotals {
            segments: 0,
            ..totals.clone()
        },
        ChannelTotals {
            frames: 6,
            ..totals.clone()
        },
        ChannelTotals {
            voice_frames: u32::MAX,
            ..totals.clone()
        },
        ChannelTotals {
            voice_energy: vec![1],
            ..totals.clone()
        },
        ChannelTotals {
            background_energy: vec![],
            ..totals.clone()
        },
        ChannelTotals {
            zero_frames: vec![9, 0],
            ..totals.clone()
        },
        ChannelTotals {
            zero_frames: vec![0, 0, 0],
            ..totals.clone()
        },
        ChannelTotals {
            clipped_samples: vec![0],
            ..totals
        },
    ] {
        assert!(omitted(CommandReviewStatus {
            channel_totals: Some(bad),
            ..status.clone()
        }));
    }
}

#[test]
fn comparison_counts_are_private_aggregate_only() {
    let mut state = CommandReviewStatus {
        enabled: true,
        comparison_completed: 7,
        comparison_changed: 4,
        comparison_failed: 1,
        saved_segments: 9,
        possible_wake_misses: 2,
        ..Default::default()
    };
    let public = review(state.clone());
    state.private_mode = true;
    let private = review(state.clone());
    for (key, expected) in [
        ("comparison_completed", 7),
        ("comparison_changed", 4),
        ("comparison_failed", 1),
        ("possible_wake_misses", 2),
    ] {
        assert!(public.get(key).is_none());
        assert_eq!(private[key], expected);
    }
    for key in ["evaluation", "rows", "text", "voice", "room_id"] {
        assert!(private.get(key).is_none());
    }
    state.comparison_changed = 8;
    let incomplete = review(state);
    assert_eq!(incomplete["enabled"], true);
    assert!(incomplete.get("comparison_completed").is_none());
    assert!(incomplete.get("comparison_changed").is_none());
}

fn normalize_conversations(doc: &mut Value) {
    let Some(items) = doc.as_array_mut() else {
        return;
    };
    for item in items {
        let Some(row) = item.as_object_mut() else {
            continue;
        };
        if !row.contains_key("id")
            && let Some(id) = row.get("conversation_id").cloned()
        {
            row.insert("id".into(), id);
        }
        if !row.contains_key("ts") {
            let ts = row
                .get("observed_at_unix_ms")
                .and_then(Value::as_i64)
                .and_then(chrono::DateTime::from_timestamp_millis)
                .map(|dt| dt.format("%H:%M:%S UTC").to_string())
                .unwrap_or_default();
            row.insert("ts".into(), json!(ts));
        }
        if !row.contains_key("zone") {
            let zone = row
                .get("room_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            row.insert("zone".into(), json!(zone));
        }
        let routing = row.get("routing").and_then(Value::as_object).cloned();
        if !row.contains_key("user") {
            let user = routing
                .as_ref()
                .and_then(|r| {
                    r.get("speaker_id")
                        .or_else(|| r.get("user_id"))
                        .or_else(|| r.get("user"))
                        .and_then(Value::as_str)
                })
                .unwrap_or_default()
                .to_owned();
            row.insert("user".into(), json!(user));
        }
        if !row.contains_key("stt") {
            let stt = routing
                .as_ref()
                .and_then(|r| {
                    r.get("transcript")
                        .or_else(|| r.get("stt"))
                        .or_else(|| r.get("raw_text"))
                        .and_then(Value::as_str)
                })
                .unwrap_or_default()
                .to_owned();
            row.insert("stt".into(), json!(stt));
        }
        if !row.contains_key("tts") {
            let tts = routing
                .as_ref()
                .and_then(|r| {
                    r.get("spoken_reply")
                        .or_else(|| r.get("tts"))
                        .or_else(|| r.get("reply"))
                        .and_then(Value::as_str)
                })
                .unwrap_or_default()
                .to_owned();
            row.insert("tts".into(), json!(tts));
        }
    }
}
