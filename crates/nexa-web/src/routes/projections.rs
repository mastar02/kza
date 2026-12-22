use super::*;
use chrono::{DateTime, Utc};
use subtle::ConstantTimeEq;
fn timestamp(value: u64) -> Option<DateTime<Utc>> {
    if value == 0 {
        return None;
    }
    DateTime::from_timestamp_millis(value.try_into().ok()?)
}

fn datetime(value: u64) -> Option<String> {
    timestamp(value).map(|time| time.to_rfc3339())
}

fn seconds(value: u64) -> Option<f64> {
    (value != 0).then(|| value as f64 / 1000.0)
}

fn nonempty(value: String) -> Option<String> {
    (!value.is_empty()).then_some(value)
}

pub(super) fn entity(row: HomeEntity) -> Value {
    let mut limits = serde_json::Map::new();
    match row.domain.as_str() {
        "light" => {
            limits.insert("brightness_min".into(), json!(0));
            limits.insert("brightness_max".into(), json!(100));
            if let (Some(min), Some(max)) = (row.color_temp_min, row.color_temp_max) {
                limits.insert("color_temp_min".into(), json!(min));
                limits.insert("color_temp_max".into(), json!(max));
            }
        }
        "climate" => {
            if let Some(min) = row.temperature_min {
                limits.insert("temperature_min".into(), json!(min));
            }
            if let Some(max) = row.temperature_max {
                limits.insert("temperature_max".into(), json!(max));
            }
            if let Some(step) = row.temperature_step {
                limits.insert("temperature_step".into(), json!(step));
            }
            if !row.hvac_modes.is_empty() {
                limits.insert("hvac_modes".into(), json!(row.hvac_modes));
            }
        }
        "cover" => {
            limits.insert("position_min".into(), json!(0));
            limits.insert("position_max".into(), json!(100));
        }
        _ => {}
    }
    json!({
        "entity_id": row.entity_id,
        "domain": row.domain,
        "name": row.friendly_name,
        "voice_example": row.voice_example,
        "state": row.state,
        "brightness_pct": row.brightness_pct,
        "room_id": nonempty(row.room_id),
        "area_id": null,
        "capabilities": row.capabilities,
        "control_limits": Value::Object(limits),
        "state_changed_at": null,
        "observed_at": datetime(row.observed_at_unix_ms),
        "available": row.available,
        "temperature": row.temperature,
        "color_temp_kelvin": row.color_temp_kelvin,
        "position": row.position,
        "current_temperature": row.current_temperature,
        "current_humidity": row.current_humidity,
        "hvac_action": nonempty(row.hvac_action),
    })
}

pub(super) fn home_catalog(data: HomeCatalogSnapshot) -> Result<Value> {
    let observed_at = datetime(data.observed_at_unix_ms);
    if !data.stale && observed_at.is_none() {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "home_catalog_unavailable",
        ));
    }
    let observed_s = seconds(data.observed_at_unix_ms);
    let ttl = data.valid_for_ms.unwrap_or(30_000).min(30_000) as f64 / 1000.0;
    let observation = if data.stale {
        json!({"state": "stale", "observed_at": observed_s, "expires_at": observed_s})
    } else {
        json!({"state": "fresh", "observed_at": observed_s, "expires_at": observed_s.map(|s| s + ttl)})
    };
    let rooms: Vec<_> = data
        .rooms
        .into_iter()
        .map(|room| {
            json!({
                "room_id": room.room_id,
                "name": room.name,
                "entity_ids": room.entity_ids,
                "current_temperature": room.current_temperature,
                "current_humidity": room.current_humidity,
                "default_light": nonempty(room.default_light),
                "default_climate": nonempty(room.default_climate)
            })
        })
        .collect();
    let entities: Vec<_> = data.entities.into_iter().map(entity).collect();
    let unassigned: Vec<_> = entities
        .iter()
        .filter(|row| row["room_id"].is_null())
        .collect();
    Ok(json!({
        "observed_at": observed_at,
        "stale": data.stale,
        "rooms": rooms,
        "entities": entities,
        "unassigned_entities": unassigned,
        "reason": nonempty(data.sync_issue),
        "snapshot_age_ms": data.snapshot_age_ms,
        "consecutive_failures": data.consecutive_failures,
        "source": "real",
        "observation": observation,
        "registry_observation": null,
        "selection_observation": null,
    }))
}

pub(super) fn home_receipt(row: HomeActionReceipt) -> Value {
    let status = match row.status.as_str() {
        "accepted" => "accepted",
        "confirmed" => "confirmed",
        "in_progress" => "in_progress",
        "partial" => "partial",
        "rejected" | "not_sent" | "failed" => "failed",
        _ => "uncertain",
    };
    let effects:Vec<_> = row.effects.into_iter().map(|effect| json!({
        "entity_id": effect.entity_id, "operation": effect.operation, "status": effect.status,
        "reason": nonempty(effect.detail)
    })).collect();
    json!({"request_id":row.request_id,"entity_id":row.entity_id,"status":status,
        "reason":nonempty(row.detail),"effects":effects,
        "operation": row.operation, "completed_at": datetime(row.completed_at_unix_ms),
        "dispatch": match row.status.as_str() {
            "accepted" | "confirmed" => "accepted", "rejected" => "rejected",
            "not_sent" => "not_sent", "partial" => "partial", _ => "unknown"
        },
        "effect": if status == "confirmed" { "observed" } else { "unknown" },
        "observation_scope": (status == "confirmed").then_some("ha_state")})
}

fn wake_counters(w: WakeCounters) -> Value {
    json!({
        "detected":w.detected, "no_speech":w.no_speech, "incomplete":w.incomplete,
        "yielded":w.yielded, "selected":w.selected, "recovered":w.recovered,
        "published":w.published, "dropped":w.dropped,
        "guard_blocked_frames":w.guard_blocked_frames,
        "playback_blocked_frames":w.playback_blocked_frames,
        "guard_normal_frames":w.guard_normal_frames,
        "guard_strict_frames":w.guard_strict_frames,
        "guard_cooldown_frames":w.guard_cooldown_frames,
        "guard_strict_blocked_frames":w.guard_strict_blocked_frames,
        "guard_cooldown_blocked_frames":w.guard_cooldown_blocked_frames,
        "guard_strict_blocked_voice_frames":w.guard_strict_blocked_voice_frames,
        "guard_cooldown_blocked_voice_frames":w.guard_cooldown_blocked_voice_frames,
        "guard_normal_voice_frames":w.guard_normal_voice_frames,
        "guard_strict_voice_frames":w.guard_strict_voice_frames,
        "guard_cooldown_voice_frames":w.guard_cooldown_voice_frames,
    })
}

pub(super) fn microphone(row: MicrophoneRoomStatus) -> Value {
    let state = match MicCaptureState::try_from(row.state).ok() {
        Some(MicCaptureState::Receiving) if row.stale => Some(MicCaptureState::Waiting),
        state => state,
    };
    let capture = match state {
        Some(MicCaptureState::Waiting) => "waiting",
        Some(MicCaptureState::Receiving) => "receiving",
        Some(MicCaptureState::Recovering) => "recovering",
        Some(MicCaptureState::Muted) => "muted",
        Some(MicCaptureState::Offline) => "offline",
        _ => "unknown",
    };
    let connection = match state {
        Some(MicCaptureState::Receiving | MicCaptureState::Muted) => "connected",
        Some(MicCaptureState::Waiting | MicCaptureState::Recovering) => "reconnecting",
        Some(MicCaptureState::Offline) => "disconnected",
        _ => "unknown",
    };
    let port = nonempty(row.usb_port);
    let binding = match (&port, state) {
        (Some(_), Some(MicCaptureState::Receiving | MicCaptureState::Muted)) => "bound",
        (Some(_), _) => "configured",
        (None, _) => "unconfigured",
    };
    let peak = row
        .wake_peak
        .filter(|p| {
            state == Some(MicCaptureState::Receiving)
                && !row.stale
                && p.age_ms < 15_000
                && (0.0..=1.0).contains(&p.score)
                && p.threshold > 0.0
                && p.threshold <= 1.0
        })
        .map(|p| json!({"score":p.score,"threshold":p.threshold,"age_ms":p.age_ms}));
    json!({"mic_id":row.room_id,"room_id":row.room_id,"room_name":row.room_name,"configured_usb_port":port,
        "usb_port":port,"serial":null,"product":null,"alsa_card":null,"portaudio_index":null,
        "identity_observed_at":null,"connection":connection,"binding":binding,
        "capture":{"state":capture,"stale":row.stale,"frame_age_ms":row.frame_age_ms,
            "last_rms":row.last_rms,"frames_captured":row.frames_captured,
            "recoveries":row.recoveries,"last_frame_at":seconds(row.last_frame_unix_ms)},
        "playback":{"state":if row.playback_degraded {"degraded"} else if row.last_playback_success_unix_ms > 0 {"ok"} else {"unknown"},
            "failures":row.playback_failures,"open_retries":row.playback_open_retries,
            "last_failure_at":seconds(row.last_playback_failure_unix_ms),
            "last_success_at":seconds(row.last_playback_success_unix_ms)},
        "voice":{"state":"unknown","peak":peak,"wake":row.wake.map(wake_counters)},
        "direction":{"state":"unknown"},"physical_validation":{"state":"pending"}})
}

pub(super) fn microphones(data: MicrophonesSnapshot) -> Result<Value> {
    let observed_at = seconds(data.observed_at_unix_ms);
    if observed_at.is_none() && data.microphones.is_empty() {
        return Err(ApiError(
            StatusCode::SERVICE_UNAVAILABLE,
            "microphone_snapshot_unavailable",
        ));
    }
    Ok(
        json!({"observed_at":observed_at,"stale":data.stale,"microphones":data.microphones.into_iter().map(microphone).collect::<Vec<_>>(),
        "command_subscribers":data.command_subscribers,
        "unconfigured_rooms":[],"schema_version":1,"stale_after_s":seconds(data.stale_after_ms)}),
    )
}

pub(super) fn routine(row: RoutineRecord) -> Result<Value> {
    let mut spec = projection(row.spec_json)?;
    let fields = spec.as_object_mut().ok_or(BAD_UPSTREAM)?;
    fields.extend([
        ("id".into(), json!(&row.routine_id)),
        ("routine_id".into(), json!(row.routine_id)),
        ("name".into(), json!(row.name)),
        ("enabled".into(), json!(row.enabled)),
        ("revision".into(), json!(row.revision)),
        ("updated_at".into(), json!(datetime(row.updated_at_unix_ms))),
    ]);
    if row.updated_at_unix_ms != 0 {
        fields.insert("updated_at_unix_ms".into(), json!(row.updated_at_unix_ms));
    }
    if !row.schedule_json.is_empty() {
        fields.insert("schedule".into(), projection(row.schedule_json)?);
    }
    Ok(spec)
}

pub(super) fn task_scope(scope: Option<&str>, lease: &Lease) -> Result<Option<bool>> {
    match scope {
        None => Ok(None),
        Some("shared") => Ok(Some(false)),
        Some("personal") => {
            lease.require(&[Permission::TasksPersonal])?;
            Ok(Some(true))
        }
        _ => Err(INVALID),
    }
}

pub(super) fn scope_matches(owner: &str, caller: &str, scope: Option<bool>) -> bool {
    if owner.is_empty() {
        scope != Some(true)
    } else {
        owner == caller && scope != Some(false)
    }
}

pub(super) fn list_record(row: HouseholdListRecord) -> Value {
    let personal = !row.owner_user_id.is_empty();
    let owner = if personal { "user" } else { "shared" };
    json!({"id":row.list_id,"name":row.name,"owner_type":owner,"owner_id":nonempty(row.owner_user_id)})
}

pub(super) fn list_items(row: &HouseholdListRecord) -> Result<Value> {
    let doc = projection(row.items_json.clone())?;
    let items = doc.as_array().ok_or(BAD_UPSTREAM)?;
    let items = items
        .iter()
        .map(|item| {
            let id = item.get("id").and_then(Value::as_str).ok_or(BAD_UPSTREAM)?;
            let text = item
                .get("text")
                .and_then(Value::as_str)
                .ok_or(BAD_UPSTREAM)?;
            let completed = item
                .get("completed")
                .and_then(Value::as_bool)
                .ok_or(BAD_UPSTREAM)?;
            Ok(json!({"id":id,"text":text,"completed":completed}))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(json!(items))
}

pub(super) fn reminder(row: ReminderRecord) -> Result<Value> {
    let fields = if row.payload_json.is_empty() {
        json!({})
    } else {
        projection(row.payload_json)?
    };
    let action = fields["ha_actions"].as_array().map(|actions| actions.iter().map(|action| {
        json!({"domain":action["domain"],"service":action["service"],"entity_id":action["entity_id"],"room":action["room"]})
    }).collect::<Vec<_>>());
    Ok(
        json!({"id":row.reminder_id,"text":row.title,"trigger_at":seconds(row.due_at_unix_ms),
        "recurrence":fields["recurrence"],"state":row.status,"scope":if row.owner_user_id.is_empty() { "shared" } else { "private" },
        "ha_actions":action,"delivery_room":fields.get("delivery_room").unwrap_or(&fields["room_id"]),
        "revision":row.revision}),
    )
}

pub(super) fn committed() -> Value {
    json!({"status":"completed","handled":true,"persistence":"committed",
        "dispatch":"not_required","effect":"observed","observation_scope":"software_state","replication":"not_required"})
}

pub(super) fn voice_switch(row: VoiceGlobalSwitchStatus) -> Value {
    json!({"configured":true,"enabled":row.enabled,"effective":row.enabled,
        "updated_at":seconds(row.updated_at_unix_ms),"revision":row.revision})
}

pub(super) fn voice_profile(row: VoiceProfile, person: bool) -> Value {
    let mut profile = json!({"id":row.profile_id,"name":row.profile_id,"revision":row.profile_revision,"sample_count":row.sample_count,
        "attribution_suspended":row.attribution_suspended});
    if person {
        profile["person_link"] =
            json!({"user_id":nonempty(row.linked_person_id),"revision":row.link_revision});
    }
    profile
}

pub(super) fn capture(row: CaptureControlStatus) -> Value {
    let phase = match CapturePhase::try_from(row.phase) {
        Ok(CapturePhase::Running) => "running",
        Ok(CapturePhase::Muting) => "muting",
        Ok(CapturePhase::Muted) => "muted",
        Ok(CapturePhase::Resuming) => "resuming",
        _ => "unknown",
    };
    json!({"phase":phase,"revision":row.revision,"persisted_muted":row.persisted_muted,"target_muted":row.persisted_muted,
        "ingress_sealed":row.ingress_sealed,"supported":row.supported,"pending_operations":row.pending_operations,
        "pending_browser_recorders":0,"pending_native_clients":0,
        "live_capture_owners":row.live_capture_owners,"carried_capture_owners":row.carried_capture_owners,
        "total_mute_confirmed":nexa_proto::is_total_mute_confirmed(&row)})
}

pub(super) fn ambient(row: AmbientControlStatus) -> Value {
    let phase = if row.paused { "paused" } else { "running" };
    json!({"phase":phase,"paused":row.paused,"admission_paused":row.paused,"persisted_paused":row.paused,
        "pending_operations":0,"revision":row.revision,"updated_at":seconds(row.updated_at_unix_ms)})
}

pub(super) fn require_evaluator(lease: &Lease) -> Result<()> {
    if lease.actor().role != Role::Evaluator as i32 {
        return Err(ApiError(
            StatusCode::FORBIDDEN,
            "evaluation_scope_unavailable",
        ));
    }
    Ok(())
}

pub(super) fn verified_sample(
    mut doc: Value,
    id: &str,
    mode: &str,
    granted: &[String],
) -> Result<Value> {
    let object = doc.as_object_mut().ok_or(BAD_UPSTREAM)?;
    let digests = object
        .remove("source_digests")
        .ok_or(AuthError::EvaluationUnavailable)?;
    let relevant = digests.as_array().is_some_and(|values| {
        !values.is_empty()
            && values.iter().all(|raw| {
                raw.as_str().is_some_and(|seen| {
                    granted
                        .iter()
                        .any(|digest| bool::from(digest.as_bytes().ct_eq(seen.as_bytes())))
                })
            })
    });
    if !relevant
        || object.get("fingerprint_id").and_then(Value::as_str) != Some(id)
        || object.get("modality").and_then(Value::as_str) != Some(mode)
    {
        return Err(AuthError::EvaluationUnavailable.into());
    }
    object
        .remove("rows")
        .filter(Value::is_array)
        .ok_or(BAD_UPSTREAM)
}

pub(super) fn zone(row: ZoneState) -> Value {
    let channel = row
        .ma1260_zone
        .checked_sub(1)
        .and_then(|n| u8::try_from(n).ok())
        .filter(|n| *n < 26)
        .map_or_else(
            || row.ma1260_zone.to_string(),
            |n| char::from(b'A' + n).to_string(),
        );
    let audio = if row.muted {
        "muted"
    } else if row.speaking {
        "speaking"
    } else {
        "idle"
    };
    json!({"id":row.zone_id,"name":row.room_id,"icon":"◰","user":null,"lastUtterance":null,
        "audioState":audio,"volume":row.volume_pct,"ma1260_zone":channel,"spotify":{"playing":null}})
}

pub(super) fn llm_endpoint(row: LlmEndpointStatus) -> Value {
    let state = if row.in_cooldown { "cooldown" } else { "ready" };
    json!({"id":row.endpoint_id,"name":row.endpoint_id,"model":row.endpoint_id,"kind":row.kind,
        "state":state,"priority":row.priority,"in_cooldown":row.in_cooldown,
        "cooldown_until":seconds(row.cooldown_until_unix_ms),"consecutive_errors":row.consecutive_errors})
}

pub(super) fn alert(row: AlertRecord) -> Value {
    json!({"id":row.alert_id,"ts":timestamp(row.created_at_unix_ms).map(|time| time.format("%H:%M:%S").to_string()),
        "at":datetime(row.created_at_unix_ms),"priority":row.severity,"type":row.kind,"zone":"—",
        "title":row.message,"body":"","acked":row.acknowledged,"revision":row.revision})
}

pub(super) fn alert_zones(row: AlertZonesConfig) -> Value {
    json!({"available":true,"writable":true,"configured_zones":null,"zones":row.zone_ids,
        "using_default":null,"revision":row.revision,"mute_reason":null})
}

pub(super) fn cloud(row: CloudConsentStatus, withdrawal: bool) -> Value {
    if withdrawal {
        json!({"gate_closed":!row.consent_granted,"marker":null,"pending_write":null,
            "failure":null,"message":null,"withdrawn_latched":row.withdrawn_latched})
    } else {
        json!({"gate_withdrawn":row.withdrawn_latched,"gate_source":null,"boot_decision_basis":null,
            "marker":null,"pending_write":null,"pending_write_cause":null,"registration_failure":null,"last_settled":null,
            "consent_granted":row.consent_granted,"updated_at":seconds(row.updated_at_unix_ms)})
    }
}

pub(super) fn health_state_name(state: i32) -> &'static str {
    match HealthState::try_from(state) {
        Ok(HealthState::Ok) => "ok",
        Ok(HealthState::Degraded) => "degraded",
        Ok(HealthState::Unavailable) => "unavailable",
        _ => "unknown",
    }
}

pub(super) fn daemon_health(
    fallback_service: &'static str,
    res: std::result::Result<HealthResponse, tonic::Status>,
) -> Value {
    match res {
        Ok(resp) => json!({
            "service": if resp.service.is_empty() { fallback_service } else { &resp.service },
            "available": true,
            "state": health_state_name(resp.state),
            "version": resp.version,
            "uptime_ms": resp.uptime_ms,
            "detail": nonempty(resp.detail),
        }),
        Err(err) => json!({
            "service": fallback_service,
            "available": false,
            "state": "unavailable",
            "version": null,
            "uptime_ms": 0,
            "detail": format!("{:?}", err.code()),
        }),
    }
}

pub(super) fn ml_daemon_health(res: std::result::Result<MlHealthResponse, tonic::Status>) -> Value {
    match res {
        Ok(resp) => {
            let mut value = daemon_health("nexa-ml", Ok(resp.base.unwrap_or_default()));
            let slots: Vec<_> = resp
                .models
                .into_iter()
                .map(|slot| {
                    json!({
                        "slot_id": slot.slot_id,
                        "model_name": slot.model_name,
                        "device": slot.device,
                        "state": health_state_name(slot.state),
                        "vram_mib": slot.vram_mib,
                        "consecutive_failures": slot.consecutive_failures,
                    })
                })
                .collect();
            if let Some(obj) = value.as_object_mut() {
                obj.insert("slots".into(), json!(slots));
            }
            value
        }
        Err(err) => daemon_health("nexa-ml", Err(err)),
    }
}

#[cfg(test)]
mod reliability_tests {
    use super::*;

    #[test]
    fn stale_catalog_without_any_success_still_explains_denied_access() -> Result<()> {
        let value = home_catalog(HomeCatalogSnapshot {
            stale: true,
            sync_issue: "forbidden".into(),
            consecutive_failures: 3,
            ..Default::default()
        })?;
        assert_eq!(value["reason"], "forbidden");
        assert_eq!(value["consecutive_failures"], 3);
        assert_eq!(value["observation"]["state"], "stale");
        assert!(value["observed_at"].is_null());
        assert!(value["observation"]["expires_at"].is_null());
        let fresh = home_catalog(HomeCatalogSnapshot {
            observed_at_unix_ms: 1_800_000_000_000,
            valid_for_ms: Some(1000),
            ..Default::default()
        })?;
        assert_eq!(fresh["observation"]["expires_at"], 1_800_000_001.0);
        Ok(())
    }

    #[test]
    fn internal_signal_faults_do_not_change_public_microphone_projections() {
        let row = MicrophoneRoomStatus {
            state: MicCaptureState::Receiving as i32,
            frames_captured: 420,
            ..Default::default()
        };
        let observed = MicrophoneRoomStatus {
            signal_faults: Some(nexa_proto::v1::SignalFaultFrames {
                clipping: 137,
                frozen: 81,
                near_zero: 19,
            }),
            ..row.clone()
        };
        assert_eq!(microphone(observed), microphone(row));
    }

    #[test]
    fn recent_peak_only_projects_valid_fresh_capture_diagnostics() {
        let peak = nexa_proto::v1::WakePeak {
            score: 0.25,
            threshold: 0.5,
            age_ms: 14_999,
        };
        let row = MicrophoneRoomStatus {
            state: MicCaptureState::Receiving as i32,
            wake_peak: Some(peak),
            ..Default::default()
        };
        assert_eq!(
            microphone(row.clone())["voice"]["peak"],
            json!({"score":0.25, "threshold":0.5, "age_ms":14_999})
        );
        for state in [
            MicCaptureState::Muted,
            MicCaptureState::Offline,
            MicCaptureState::Waiting,
            MicCaptureState::Recovering,
        ] {
            let other = MicrophoneRoomStatus {
                state: state as i32,
                ..row.clone()
            };
            assert!(microphone(other)["voice"]["peak"].is_null());
        }
        let old = MicrophoneRoomStatus {
            stale: true,
            ..row.clone()
        };
        assert!(microphone(old)["voice"]["peak"].is_null());
        for value in [
            None,
            Some(nexa_proto::v1::WakePeak {
                score: f32::NAN,
                ..peak
            }),
            Some(nexa_proto::v1::WakePeak {
                threshold: 0.0,
                ..peak
            }),
            Some(nexa_proto::v1::WakePeak { score: 1.5, ..peak }),
            Some(nexa_proto::v1::WakePeak {
                age_ms: 15_000,
                ..peak
            }),
        ] {
            let invalid = MicrophoneRoomStatus {
                wake_peak: value,
                ..row.clone()
            };
            assert!(microphone(invalid)["voice"]["peak"].is_null());
        }
    }

    #[test]
    fn private_wake_totals_never_reach_the_web_projection() -> Result<()> {
        use nexa_proto::v1::{
            PrivateAmbientCoverage, PrivateChannelFloor, PrivatePeerVoice, PrivateWakeCoverage,
            PrivateWakeStarts,
        };

        let public = |microphone| {
            microphones(MicrophonesSnapshot {
                microphones: vec![microphone],
                ..Default::default()
            })
        };
        let mut row = MicrophoneRoomStatus {
            room_id: "living".into(),
            state: MicCaptureState::Receiving as i32,
            frame_age_ms: Some(15),
            wake: Some(WakeCounters::default()),
            ..Default::default()
        };
        let ordinary = public(row.clone())?;
        let mic = &ordinary["microphones"][0];
        for key in [
            "private_coverage",
            "ambient",
            "cooldown_voice",
            "vad_rejected",
            "level_rejected",
            "near_minimum",
            "bridgeable_pairs",
            "starts",
            "channel_floor",
            "peer_voice",
            "early_voice",
            "soft",
            "soft_frames",
            "soft_peer_raised",
            "soft_peer_strong",
            "opportunities",
            "assessed",
            "speech_like",
        ] {
            assert!(mic.get(key).is_none());
            assert!(mic["voice"].get(key).is_none());
            assert!(mic["voice"]["wake"].get(key).is_none());
        }
        let pc1 = PrivateWakeCoverage {
            measured_frames: 750,
            primary_frames: 121,
            probe_frames: 211,
            both_frames: 11,
            primary_alone: 4,
            probe_alone: 7,
            together: 2,
            censored_primary: 3,
            censored_probe: 1,
            censored_both: 4,
            ..Default::default()
        };
        let am1 = PrivateWakeCoverage {
            ambient: Some(PrivateAmbientCoverage {
                unknown: 2,
                excluded: 450,
                cooldown: 50,
                cooldown_voice: 10,
                vad_rejected: 90,
                level_rejected: 80,
                opened: 5,
                ongoing: 73,
                too_short: 1,
                near_minimum: 1,
                published: 1,
                unsent: 1,
                interrupted: 1,
                censored: 1,
                bridgeable_pairs: 0,
            }),
            ..pc1
        };
        let pc2 = PrivateWakeCoverage {
            starts: Some(PrivateWakeStarts {
                observed: 15,
                quiet_observed: 2,
                quiet_no_speech: 1,
                no_speech: 7,
                ..Default::default()
            }),
            ..pc1
        };
        let floor = PrivateChannelFloor {
            paired_frames: 730,
            low_frames: 230,
            sustained: 82,
            peer_quiet: 33,
            peer_raised: 25,
            peer_strong: 19,
            peer_voice: None,
            early_voice: None,
            soft: None,
            soft_voice: None,
            raw_pairs: None,
            mixed_voice: None,
            voice_pairs: None,
            reset_pairs: None,
            runs: 2,
        };
        let hf4 = PrivateWakeCoverage {
            channel_floor: Some(floor),
            ..pc1
        };
        let hf5 = PrivateWakeCoverage {
            channel_floor: Some(PrivateChannelFloor {
                peer_voice: Some(PrivatePeerVoice {
                    opportunities: 5,
                    assessed: 4,
                    speech_like: 3,
                }),
                ..floor
            }),
            ..pc1
        };
        let hf6 = PrivateWakeCoverage {
            channel_floor: Some(PrivateChannelFloor {
                early_voice: Some(PrivatePeerVoice {
                    opportunities: 4,
                    assessed: 3,
                    speech_like: 1,
                }),
                peer_voice: hf5.channel_floor.and_then(|row| row.peer_voice),
                ..floor
            }),
            ..pc1
        };
        let hf9 = PrivateWakeCoverage {
            channel_floor: hf6.channel_floor.map(|counts| PrivateChannelFloor {
                soft: Some(nexa_proto::v1::PrivateSoftPairs {
                    frames: 210,
                    peer_raised: 150,
                    peer_strong: 94,
                }),
                ..counts
            }),
            ..pc1
        };
        assert!(hf9.channel_floor.is_some());
        let hf10 = PrivateWakeCoverage {
            channel_floor: hf9.channel_floor.map(|counts| PrivateChannelFloor {
                soft_voice: Some(PrivatePeerVoice {
                    opportunities: 8,
                    assessed: 7,
                    speech_like: 6,
                }),
                ..counts
            }),
            ..pc1
        };
        let hf12 = PrivateWakeCoverage {
            channel_floor: hf10.channel_floor.map(|counts| PrivateChannelFloor {
                raw_pairs: Some(nexa_proto::v1::PrivateRawPairs {
                    live_zero: 155,
                    live_unit: 75,
                    peer_unit: 12,
                    both_floor: 5,
                    peer_varying: 1405,
                    during_floor_varying: 333,
                    during_zero_varying: 150,
                    ..Default::default()
                }),
                ..counts
            }),
            ..pc1
        };
        let hf16 = PrivateWakeCoverage {
            channel_floor: hf12.channel_floor.map(|counts| PrivateChannelFloor {
                mixed_voice: Some(PrivatePeerVoice {
                    opportunities: 1,
                    assessed: 1,
                    speech_like: 1,
                }),
                ..counts
            }),
            ..pc1
        };
        let hf18 = PrivateWakeCoverage {
            channel_floor: hf16.channel_floor.map(|counts| PrivateChannelFloor {
                voice_pairs: Some(nexa_proto::v1::PrivateVoicePairs {
                    mixed: Some(nexa_proto::v1::PrivateVoiceMatch {
                        known: 1,
                        quiet: 1,
                        peer_known: 1,
                        peer_quiet: 1,
                        ..Default::default()
                    }),
                    early: Some(Default::default()),
                    sustained: Some(Default::default()),
                    soft: Some(Default::default()),
                }),
                ..counts
            }),
            ..pc1
        };
        let hf20 = PrivateWakeCoverage {
            channel_floor: hf18.channel_floor.map(|counts| PrivateChannelFloor {
                reset_pairs: Some(nexa_proto::v1::PrivateResetPairs {
                    early: Some(nexa_proto::v1::PrivateResetMatch {
                        quiet: Some(nexa_proto::v1::PrivateResetCell {
                            known: 1,
                            peer_known: 1,
                            active: 1,
                            both: 1,
                        }),
                        brief: Some(Default::default()),
                        sustained: Some(Default::default()),
                    }),
                    sustained: Some(Default::default()),
                    soft: Some(Default::default()),
                }),
                ..counts
            }),
            ..pc1
        };
        // Even an upstream response with all extensions must stay private.
        let with_starts = |counts: PrivateWakeCoverage| PrivateWakeCoverage {
            starts: pc2.starts,
            ..counts
        };
        for counts in [
            pc1,
            pc2,
            am1,
            hf4,
            hf5,
            hf6,
            hf9,
            hf10,
            hf12,
            hf16,
            hf18,
            hf20,
            with_starts(hf4),
            with_starts(hf5),
            with_starts(hf6),
            with_starts(hf9),
            with_starts(hf10),
            with_starts(hf12),
            with_starts(hf16),
            with_starts(hf18),
            with_starts(hf20),
            PrivateWakeCoverage {
                ambient: am1.ambient,
                ..with_starts(hf20)
            },
        ] {
            row.private_coverage = Some(counts);
            assert_eq!(public(row.clone())?, ordinary);
        }
        Ok(())
    }

    #[test]
    fn microphone_freshness_and_output_health_are_independent() -> Result<()> {
        let data = microphones(MicrophonesSnapshot {
            observed_at_unix_ms: 1_800_000_000_000,
            stale: true,
            stale_after_ms: 2000,
            command_subscribers: Some(0),
            microphones: vec![
                MicrophoneRoomStatus {
                    state: MicCaptureState::Receiving as i32,
                    frame_age_ms: Some(39),
                    playback_degraded: true,
                    playback_failures: 2,
                    playback_open_retries: 1,
                    wake: Some(WakeCounters {
                        detected: 7,
                        selected: 1,
                        recovered: 1,
                        guard_blocked_frames: 17,
                        playback_blocked_frames: 4,
                        guard_normal_frames: 111,
                        guard_strict_frames: 52,
                        guard_cooldown_frames: 39,
                        guard_strict_blocked_frames: 11,
                        guard_cooldown_blocked_frames: 6,
                        guard_strict_blocked_voice_frames: 7,
                        guard_cooldown_blocked_voice_frames: 2,
                        guard_normal_voice_frames: 33,
                        guard_strict_voice_frames: 19,
                        guard_cooldown_voice_frames: 14,
                        published: 1,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                MicrophoneRoomStatus {
                    stale: true,
                    state: MicCaptureState::Receiving as i32,
                    frame_age_ms: Some(90000),
                    last_playback_success_unix_ms: 1_800_000_000_000,
                    ..Default::default()
                },
            ],
        })?;
        let first = &data["microphones"][0];
        assert_eq!(first["capture"]["state"], "receiving");
        assert_eq!(first["capture"]["frame_age_ms"], 39);
        assert_eq!(data["command_subscribers"], 0);
        assert_eq!(first["voice"]["wake"]["detected"], 7);
        assert_eq!(first["voice"]["wake"]["published"], 1);
        assert_eq!(first["voice"]["wake"]["recovered"], 1);
        assert_eq!(first["voice"]["wake"]["guard_blocked_frames"], 17);
        assert_eq!(first["voice"]["wake"]["playback_blocked_frames"], 4);
        for (name, count) in [
            ("guard_normal_frames", 111),
            ("guard_strict_frames", 52),
            ("guard_cooldown_frames", 39),
            ("guard_strict_blocked_frames", 11),
            ("guard_cooldown_blocked_frames", 6),
            ("guard_strict_blocked_voice_frames", 7),
            ("guard_cooldown_blocked_voice_frames", 2),
            ("guard_normal_voice_frames", 33),
            ("guard_strict_voice_frames", 19),
            ("guard_cooldown_voice_frames", 14),
        ] {
            assert_eq!(first["voice"]["wake"][name], count, "{name}");
        }
        assert_eq!(first["playback"]["state"], "degraded");
        assert_eq!(first["playback"]["failures"], 2);
        assert_eq!(first["playback"]["open_retries"], 1);
        let second = &data["microphones"][1];
        assert!(second["voice"]["wake"].is_null());
        assert_eq!(second["connection"], "reconnecting");
        assert_eq!(second["capture"]["stale"], true);
        assert_eq!(second["playback"]["state"], "ok");
        assert_eq!(data["stale_after_s"], 2.0);
        Ok(())
    }

    #[test]
    fn http_acceptance_does_not_claim_an_observed_effect() {
        for (status, projected, dispatch, effect) in [
            ("accepted", "accepted", "accepted", "unknown"),
            ("confirmed", "confirmed", "accepted", "observed"),
            ("not_sent", "failed", "not_sent", "unknown"),
            ("rejected", "failed", "rejected", "unknown"),
            ("partial", "partial", "partial", "unknown"),
            ("uncertain", "uncertain", "unknown", "unknown"),
            ("unrecognized", "uncertain", "unknown", "unknown"),
        ] {
            let value = home_receipt(HomeActionReceipt {
                status: status.into(),
                ..Default::default()
            });
            assert_eq!(value["status"], projected);
            assert_eq!(value["dispatch"], dispatch);
            assert_eq!(value["effect"], effect);
            assert_eq!(value["observation_scope"].is_null(), status != "confirmed");
        }
    }
}
