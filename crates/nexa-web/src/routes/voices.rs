mod analysis;
mod private;

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Action {
    VoiceSwitch,
    VoiceSwitchWrite,
    VoiceProfiles,
    VoiceLink,
    VoiceReview(bool),
    VoiceCaptures,
    Capture,
    CaptureWrite,
    ForgetCarried,
    Ambient,
    AmbientWrite,
    EvaluationGrants,
    EvaluationSample,
}

pub(super) async fn execute(
    op: Action,
    state: &AppState,
    fields: &Fields,
    lease: &Lease,
    proof: &Presented,
    policy: Policy,
) -> Result<Response> {
    use Action::*;
    let brain = &state.clients.brain;
    let audio = &state.clients.audio;
    let memory = &state.clients.memory;
    let id = fields.id();
    let body = &fields.body;
    // This opt-in belongs only to the private capture POST. In particular,
    // never ignore it as an extra URL parameter or an unrelated body field.
    if PRIVATE_KEYS
        .iter()
        .any(|&key| fields.query.contains_key(key))
        || (!matches!(op, VoiceCaptures) && contains_private_key(body, &[]))
    {
        return Err(INVALID);
    }
    let actor = || Some(lease.actor());
    let actor_request = || ActorRequest { actor: actor() };
    let mut status = StatusCode::OK;
    let value = match op {
        VoiceSwitch => voice_switch(brain.get_voice_global_switch(actor_request()).await?),
        VoiceSwitchWrite => {
            exact_fields(body, &["enabled", "expected_revision"])?;
            voice_switch(
                brain
                    .set_voice_global_switch(SetVoiceGlobalSwitchRequest {
                        enabled: boolean(body, "enabled")?,
                        expected_revision: fields.revision()?,
                        actor: actor(),
                    })
                    .await?,
            )
        }
        VoiceProfiles => {
            let include_person = optional_bool(&fields.query, "include_person")?.unwrap_or(false);
            if include_person {
                lease.require(&[AdminManage])?;
            } else if fields.query.contains_key("person_id") {
                return Err(INVALID);
            }
            let cursor = page_cursor(&fields.query, &["cursor"])?;
            let connection =
                state
                    .live
                    .authorize(&fields.headers, lease, ws::Channel::VoiceProfiles)?;
            let page = memory
                .list_voice_profiles(ListVoiceProfilesRequest {
                    include_person,
                    actor: actor(),
                    cursor: cursor.into(),
                })
                .await?;
            let rows = page
                .profiles
                .into_iter()
                .filter(|row| {
                    !include_person
                        || fields
                            .query
                            .get("person_id")
                            .is_none_or(|id| row.linked_person_id == *id)
                })
                .map(|row| voice_profile(row, include_person))
                .collect::<Vec<_>>();
            state.live.projection(
                connection,
                ws::Channel::VoiceProfiles,
                json!({
                    "rows": rows,
                    "next_cursor": (!page.next_cursor.is_empty()).then_some(page.next_cursor),
                }),
            )?
        }
        VoiceLink => {
            let row = memory
                .link_voice_profile_to_person(LinkVoiceProfileRequest {
                    profile_id: id.into(),
                    person_id: optional_string(body, "user_id")?.unwrap_or("").into(),
                    expected_profile_revision: unsigned(body, "expected_profile_revision")?,
                    expected_link_revision: unsigned(body, "expected_link_revision")?,
                    actor: actor(),
                })
                .await?;
            json!({"ok":true,"profile_id":row.profile_id,"link_revision":row.link_revision})
        }
        VoiceReview(transcript) => {
            let analysis_room = if fields.query.contains_key("view") {
                lease.require(&[AdminManage])?;
                if !transcript || fields.query("view") != "analysis" || fields.query.len() != 2 {
                    return Err(INVALID);
                }
                Some(request_id(fields.query("room_id"))?)
            } else {
                None
            };
            let connection =
                state
                    .live
                    .authorize(&fields.headers, lease, ws::Channel::VoiceReview)?;
            let mut doc = non_private_voice_projection(
                brain
                    .get_voice_capture_review(VoiceCaptureReviewRequest {
                        fingerprint_id: id.into(),
                        include_transcript: transcript,
                        actor: actor(),
                    })
                    .await?
                    .payload_json,
            )?;
            if let Some(room) = analysis_room {
                validate_analysis_lease(state, proof, lease).await?;
                doc = analysis::preview(&doc, id, room)?;
            } else if let Some(obj) = doc.as_object_mut()
                && !obj.contains_key("rows")
            {
                if !obj.contains_key("id")
                    && let Some(capture_id) = obj
                        .get("capture_id")
                        .or_else(|| obj.get("fingerprint_id"))
                        .cloned()
                {
                    obj.insert("id".into(), capture_id);
                }
                if !obj.contains_key("transcript")
                    && let Some(preview) = obj.get("transcript_preview").cloned()
                {
                    obj.insert("transcript".into(), preview);
                    obj.entry("transcript_scope")
                        .or_insert_with(|| json!("preview"));
                }
                doc = json!({ "rows": [doc] });
            }
            state
                .live
                .projection(connection, ws::Channel::VoiceReview, doc)?
        }
        VoiceCaptures => {
            if body.get("text").is_some_and(|value| !value.is_null()) {
                lease.require(&[AdminManage])?;
            }
            let connection =
                state
                    .live
                    .authorize(&fields.headers, lease, ws::Channel::VoiceCaptures)?;
            let mut raw_query = if fields.query.is_empty() {
                body.clone()
            } else if body == &json!({}) {
                json!(fields.query)
            } else {
                return Err(INVALID);
            };
            if raw_query.get("view").and_then(Value::as_str) == Some("private_review") {
                let original = lease.actor();
                let panel = private::take_panel(&mut raw_query)?;
                let (room, revision, before) =
                    private::authorize_query(&original, !fields.query.is_empty(), &raw_query)?;
                let response = brain
                    .query_voice_captures(VoiceCaptureQueryRequest {
                        query_json: panel.rpc(&raw_query),
                        actor: actor(),
                    })
                    .await?;
                let active = brain.get_command_review(actor_request()).await?;
                let current = state.auth.validate(proof, private::READ).await?;
                private::confirm(&original, &current.actor(), revision, &active)?;
                let page = private::page_for_panel(
                    projection(response.payload_json)?,
                    room,
                    before,
                    crate::auth::now() as u64,
                    panel,
                )?;
                let result = state
                    .live
                    .projection(connection, ws::Channel::VoiceCaptures, page)?;
                return Ok((status, Json(result)).into_response());
            }
            let analysis_page = if raw_query.get("view").is_some() {
                lease.require(&[AdminManage])?;
                if !fields.query.is_empty() {
                    return Err(INVALID);
                }
                Some(analysis::query(&raw_query)?)
            } else {
                None
            };
            let query = if let Some((room, limit)) = analysis_page {
                json!({"view":"analysis","room_id":room,"limit":limit})
            } else {
                filter_capture_query(&raw_query)?
            };
            let mut doc = non_private_voice_projection(
                brain
                    .query_voice_captures(VoiceCaptureQueryRequest {
                        query_json: query.to_string(),
                        actor: actor(),
                    })
                    .await?
                    .payload_json,
            )?;
            if let Some((room, limit)) = analysis_page {
                validate_analysis_lease(state, proof, lease).await?;
                doc = analysis::list(&doc, room, limit)?;
            } else {
                normalize_voice_captures(&mut doc);
            }
            state
                .live
                .projection(connection, ws::Channel::VoiceCaptures, doc)?
        }
        Capture => capture(audio.get_capture_control(Empty {}).await?),
        CaptureWrite => {
            exact_fields(body, &["muted", "expected_revision"])?;
            let doc = audio
                .set_capture_mute(SetCaptureMuteRequest {
                    muted: boolean(body, "muted")?,
                    expected_revision: fields.revision()?,
                    actor: actor(),
                })
                .await?;
            status = StatusCode::ACCEPTED;
            capture(doc)
        }
        ForgetCarried => {
            exact_fields(body, &["expected_carried", "no_capture_running"])?;
            if !boolean(body, "no_capture_running")? {
                return Err(INVALID);
            }
            let receipt = audio
                .forget_carried_owners(ForgetCarriedOwnersRequest {
                    expected_carried: unsigned(body, "expected_carried")?
                        .try_into()
                        .map_err(|_| INVALID)?,
                    no_capture_running: true,
                    actor: actor(),
                })
                .await?;
            json!({"status":capture(receipt.status.ok_or(BAD_UPSTREAM)?),"forgotten_capture_owners":receipt.forgotten_capture_owners})
        }
        Ambient => ambient(memory.get_ambient_control(lease.actor()).await?),
        AmbientWrite => {
            exact_fields(body, &["paused", "expected_revision"])?;
            let value = memory
                .set_ambient_pause(SetAmbientPauseRequest {
                    paused: boolean(body, "paused")?,
                    expected_revision: fields.revision()?,
                    actor: actor(),
                })
                .await?;
            status = StatusCode::ACCEPTED;
            ambient(value)
        }
        EvaluationGrants => {
            require_evaluator(lease)?;
            lease.evaluation_grants()
        }
        EvaluationSample => {
            require_evaluator(lease)?;
            let modality = fields.query("modality");
            if fields.query.len() != 1 || !["audio_preview", "transcript_full"].contains(&modality)
            {
                return Err(INVALID);
            }
            let sources = lease.evaluation_sources(id, modality)?;
            let connection =
                state
                    .live
                    .authorize(&fields.headers, lease, ws::Channel::Evaluation)?;
            let doc = non_private_voice_projection(
                brain
                    .get_evaluation_sample(EvaluationSampleRequest {
                        fingerprint_id: id.into(),
                        actor: actor(),
                    })
                    .await?
                    .payload_json,
            )?;
            let current = state.auth.validate(proof, policy.permissions).await?;
            current.evaluation_sources(id, modality)?;
            state.live.projection(
                connection,
                ws::Channel::Evaluation,
                verified_sample(doc, id, modality, sources)?,
            )?
        }
    };
    Ok((status, Json(value)).into_response())
}

async fn validate_analysis_lease(state: &AppState, proof: &Presented, lease: &Lease) -> Result<()> {
    let current = state
        .auth
        .validate(proof, &[VoicesRead, VoicesReview, AdminManage])
        .await?;
    if current.actor() != lease.actor() {
        return Err(AuthError::Forbidden.into());
    }
    Ok(())
}

// Protect the measurements as well as their enclosing keys. Ordinary
// projections may include arbitrary nested fields from an upstream service.
const PRIVATE_KEYS: &[&str] = &[
    "spanish_pair",
    "cap_levels",
    "ch0_dbfs",
    "ch1_dbfs",
    "literal_probe",
    "read_coverage",
    "phase_contrast",
    "onset_contrast",
    "second",
    "third",
    "command_origin",
    "acoustic_only",
    "channel_contrast",
    "rounding_contrast",
    "trial_coverage",
    "pair_available",
    "trial_state",
    "trial_signal",
    "trial_margin",
    "signal_bands",
    "bands",
    "voice_bounds",
    "bounds",
    "first",
    "last",
    "first_strong",
    "last_strong",
    "turn_signals",
    "signal_trials",
    "trial_voice",
    "frames",
    "voiced",
    "strong",
    "longest",
    "channel_timing",
    "strong_at_zero",
    "confident_halves",
    "contrast",
    "ticks_10ms",
    "live_zero",
    "live_corrected",
    "other_zero",
    "other_corrected",
    "quality_reasons",
    "second_quality",
    "third_quality",
    "quality",
    "rate_replay",
    "peak_11",
    "frame_11",
    "peak_12",
    "frame_12",
    "paired_windows",
    "both_quiet",
    "live_quiet_other_strong",
    "other_quiet_live_strong",
    "live_gap",
    "other_gap",
];

fn contains_private_key(value: &Value, extra_keys: &[&str]) -> bool {
    match value {
        Value::Object(fields) => fields.iter().any(|(key, v)| {
            PRIVATE_KEYS.contains(&key.as_str())
                || extra_keys.contains(&key.as_str())
                || contains_private_key(v, extra_keys)
        }),
        Value::Array(rows) => rows.iter().any(|v| contains_private_key(v, extra_keys)),
        _ => false,
    }
}

// Ordinary capture lists, reviews and evaluation samples can forward upstream
// rows, including nested objects. Only the separate private_review branch may
// project signal trials, after consent checks and strict decoding of the page.
fn non_private_voice_projection(body: String) -> Result<Value> {
    let doc = projection(body)?;
    if contains_private_key(&doc, &["levels", "windows", "signal_windows"]) {
        return Err(BAD_UPSTREAM);
    }
    Ok(doc)
}

fn filter_capture_query(raw: &Value) -> Result<Value> {
    // Unlike unknown list filters, a private capability is never silently
    // ignored here. A nested key in a forwarded filter must not reach Brain.
    if contains_private_key(raw, &["signal_windows"]) {
        return Err(INVALID);
    }
    let Some(obj) = raw.as_object() else {
        return Ok(raw.clone());
    };
    let mut filtered = serde_json::Map::new();
    for (key, value) in obj {
        if matches!(
            key.as_str(),
            "room" | "room_id" | "cursor" | "limit" | "review_status"
        ) && !value.is_null()
        {
            filtered.insert(key.clone(), value.clone());
        }
    }
    Ok(Value::Object(filtered))
}

fn normalize_voice_captures(doc: &mut Value) {
    let Some(obj) = doc.as_object_mut() else {
        return;
    };
    if obj.contains_key("rows") {
        return;
    }
    let Some(captures) = obj.remove("captures").and_then(|v| match v {
        Value::Array(items) => Some(items),
        _ => None,
    }) else {
        return;
    };
    let rows: Vec<Value> = captures
        .into_iter()
        .map(|mut item| {
            if let Some(row) = item.as_object_mut() {
                if !row.contains_key("id")
                    && let Some(capture_id) = row
                        .get("capture_id")
                        .or_else(|| row.get("fingerprint_id"))
                        .cloned()
                {
                    row.insert("id".into(), capture_id);
                }
                row.entry("review_available")
                    .or_insert_with(|| json!(false));
            }
            item
        })
        .collect();
    let next = obj.remove("next").unwrap_or(Value::Null);
    obj.insert("rows".into(), Value::Array(rows));
    obj.entry("next_cursor").or_insert(next);
}

#[test]
fn signal_windows_never_enters_an_ordinary_capture_query() {
    for query in [
        json!({"signal_windows":"true"}),
        json!({"signal_windows":null}),
        json!({"ambient_signals":true,"signal_windows":true}),
        json!({"room":{"signal_windows":true}}),
        json!({"cursor":[{"signal_windows":true}]}),
        json!({"rate_replay":true}),
        json!({"quality_reasons":true}),
        json!({"channel_timing":true}),
        json!({"turn_signals":true}),
        json!({"cursor":[{"turn_signals":null}]}),
        json!({"room_id":{"signal_trials":{"neutral":{}}}}),
        json!({"trial_voice":true}),
        json!({"cursor":[{"trial_voice":null}]}),
        json!({"filter":{"voiced":1}}),
        json!({"room_id":{"channel_timing":null}}),
        json!({"filter":[{"ticks_10ms":0}]}),
        json!({"filter":[{"third_quality":1}]}),
        json!({"filter":{"second_quality":1}}),
        json!({"room_id":{"quality":1}}),
        json!({"room_id":{"rate_replay":null}}),
        json!({"cursor":[{"peak_11":0.5}]}),
        json!({"paired_windows":true}),
        json!({"paired_windows":null}),
        json!({"room_id":{"paired_windows":true}}),
        json!({"filter":[{"paired_windows":false}]}),
        json!({"cursor":{"aligned":{"live_gap":1}}}),
        json!({"ambient_signals":true,"signal_windows":true,"paired_windows":true}),
    ] {
        assert!(filter_capture_query(&query).is_err());
    }
    let analysis = json!({"view":"analysis","room_id":"fixture","signal_windows":true});
    assert!(analysis::query(&analysis).is_err());
    let analysis = json!({"view":"analysis","room_id":"fixture","paired_windows":true});
    assert!(analysis::query(&analysis).is_err());
    let analysis = json!({"view":"analysis","room_id":"fixture","rate_replay":true});
    assert!(analysis::query(&analysis).is_err());
    let analysis = json!({"view":"analysis","room_id":"fixture","channel_timing":true});
    assert!(analysis::query(&analysis).is_err());
    let analysis = json!({"view":"analysis","room_id":"fixture","trial_voice":true});
    assert!(analysis::query(&analysis).is_err());
    let analysis = json!({"view":"analysis","room_id":"fixture","turn_signals":true});
    assert!(analysis::query(&analysis).is_err());
    for key in [
        "spanish_pair",
        "literal_probe",
        "read_coverage",
        "phase_contrast",
        "onset_contrast",
        "second",
        "third",
        "command_origin",
        "acoustic_only",
        "channel_contrast",
        "rounding_contrast",
        "trial_coverage",
        "pair_available",
        "trial_state",
        "trial_signal",
        "trial_margin",
        "signal_bands",
        "bands",
        "voice_bounds",
        "bounds",
        "first",
        "last",
        "first_strong",
        "last_strong",
    ] {
        assert!(filter_capture_query(&json!({(key):true})).is_err());
        assert!(filter_capture_query(&json!({"cursor":[{(key):null}]})).is_err());
        assert!(
            analysis::query(&json!({"view":"analysis","room_id":"fixture",(key):true})).is_err()
        );
    }
    let plain = json!({"room_id":"signal_windows", "cursor":"paired_windows"});
    assert_eq!(filter_capture_query(&plain).ok(), Some(plain));
}

#[test]
fn public_capture_metadata_rejects_read_keys_but_leaves_ordinary_values_alone() {
    for key in [
        "read_coverage",
        "second",
        "third",
        "phase_contrast",
        "onset_contrast",
    ] {
        let mut doc = json!({"rows":[{"label":key, "metadata":[{"diagnostic":"done"}]}]});
        assert_eq!(
            non_private_voice_projection(doc.to_string()).ok(),
            Some(doc.clone())
        );
        doc["rows"][0]["metadata"][0] = json!({(key):"done"});
        assert_eq!(
            non_private_voice_projection(doc.to_string())
                .err()
                .map(|e| (e.0, e.1)),
            Some((BAD_UPSTREAM.0, BAD_UPSTREAM.1)),
            "{key}"
        );
    }
}

#[test]
fn only_private_capture_pages_can_project_signal_levels() {
    for row in [
        json!({"label":"literal_probe","band":"fixture"}),
        json!({"capture_id":"fixture","review_status":"pending","transcript_preview":"signal_trials"}),
        json!({"room_id":"levels","captured_at_unix_ms":91,"conversation_index":1}),
        json!({"fingerprint_id":"fixture","modality":"transcript_full","rows":[{"text":"levels"}]}),
    ] {
        assert_eq!(
            non_private_voice_projection(row.to_string()).ok(),
            Some(row)
        );
    }
    for field in [
        "spanish_pair",
        "literal_probe",
        "read_coverage",
        "phase_contrast",
        "onset_contrast",
        "second",
        "third",
        "command_origin",
        "acoustic_only",
        "channel_contrast",
        "rounding_contrast",
        "trial_coverage",
        "pair_available",
        "trial_state",
        "trial_signal",
        "trial_margin",
        "signal_bands",
        "bands",
        "voice_bounds",
        "bounds",
        "first",
        "last",
        "first_strong",
        "last_strong",
        "turn_signals",
        "trial_voice",
        "frames",
        "voiced",
        "strong",
        "longest",
        "channel_timing",
        "strong_at_zero",
        "confident_halves",
        "contrast",
        "ticks_10ms",
        "live_zero",
        "live_corrected",
        "other_zero",
        "other_corrected",
        "quality_reasons",
        "quality",
        "second_quality",
        "third_quality",
        "signal_trials",
        "levels",
        "windows",
        "signal_windows",
        "rate_replay",
        "peak_11",
        "frame_11",
        "peak_12",
        "frame_12",
        "paired_windows",
        "both_quiet",
        "live_quiet_other_strong",
        "other_quiet_live_strong",
        "live_gap",
        "other_gap",
    ] {
        let reading = json!({(field): {"samples":32000}});
        for doc in [
            reading.clone(),
            json!({"captures":[reading],"limit":1,"next":null}),
            json!({"rows":[{"detail":[reading]}]}),
        ] {
            // Other protocols still use their own field contracts.
            assert!(projection(doc.to_string()).is_ok());
            assert!(non_private_voice_projection(doc.to_string()).is_err());
        }
    }
}
