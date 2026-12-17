//! HF25. Synthetic S16 only. No transcript, speaker or action.
use super::*;
use nexa_proto::pair::incomplete::seal_with_levels;

fn connection(r: &Arc<Review>, advertise: bool) -> (Session, ReviewGrant) {
    let clear = AmbientControlStatus::default();
    let mut s = r
        .pair_session(0, 10_001, clear)
        .unwrap()
        .with_cap_levels(advertise);
    let mut grant = s.renew(&clear, 10_001).unwrap();
    for i in 1..=7 {
        grant = s.renew(&clear, 10_001 + i * 1000).unwrap();
        assert_eq!(grant.cap_levels, advertise);
        assert!(enabled(&grant));
    }
    (s, grant)
}

fn observed(g: &ReviewGrant, live: u8, other: u64) -> ReviewIncomplete {
    let n = 6280 * 16;
    let mut sums = [other; 2];
    sums[usize::from(live)] = n as u64 * 2048_u64.pow(2);
    seal_with_levels(
        g,
        ReviewIncomplete {
            room_id: "living".into(),
            utterance_id: ID.into(),
            audio_start_bound_unix_ms: 10_100,
            captured_at_unix_ms: 12_000,
            vad_voice_ms: 240,
            ..Default::default()
        },
        &vec![0.0625; n],
        Some((live, sums)),
    )
    .unwrap()
}

async fn query(r: &Review) -> Value {
    let mut q: Value = serde_json::from_str(&page(r).await).unwrap();
    for field in [
        "quality_reasons",
        "channel_timing",
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "literal_probe",
        "cap_levels",
    ] {
        q[field] = json!(true);
    }
    q
}

fn read(r: &Review, q: &Value) -> Value {
    let body = r.transcript_page(&q.to_string(), LAST + 3).unwrap();
    assert!(!body.contains(ID));
    serde_json::from_str(&body).unwrap()
}

#[tokio::test]
async fn exact_pair_is_private_before_analysis_and_only_the_active_measurement_is_bound() {
    let clear = AmbientControlStatus::default();
    for (live, energy, expected) in [
        (0, 0, json!({"live":0,"ch0_dbfs":-24,"ch1_dbfs":null})),
        (1, 1, json!({"live":1,"ch0_dbfs":-140,"ch1_dbfs":-24})),
        (
            0,
            6280 * 16 * (1_u64 << 30),
            json!({"live":0,"ch0_dbfs":-24,"ch1_dbfs":0}),
        ),
    ] {
        let (_dir, r) = opened(true).await;
        let (mut s, g) = connection(&r, true);
        let m = observed(&g, live, energy);
        assert!(s.accept_incomplete(m.clone(), &clear, || LAST + 1));
        assert!(!s.accept_incomplete(m, &clear, || LAST + 2));
        let mut q = query(&r).await;
        let mut page = read(&r, &q);
        let row = &mut page["rows"][0];
        assert_eq!(row["evaluation"]["cap_levels"], expected);
        assert_eq!(row["duration_ms"], 6280);
        assert_eq!(row["kind"], "incomplete");
        assert_eq!(row["admitted"], false);
        assert!(row.get("channels").is_none());
        assert!(row["signal_trials"].get("other_neutral").is_none());
        assert_eq!(row["evaluation"]["possible_miss"], false);
        row["evaluation"]
            .as_object_mut()
            .unwrap()
            .remove("cap_levels");
        q.as_object_mut().unwrap().remove("cap_levels");
        assert_eq!(read(&r, &q), page);
        q.as_object_mut().unwrap().remove("literal_probe");
        q["acoustic_only"] = json!(true);
        for origin in [false, true] {
            if origin {
                q["command_origin"] = json!(true);
            }
            assert!(!read(&r, &q).to_string().contains("cap_levels"));
        }
        assert_eq!(r.status(LAST + 4).await.saved_requests, 1);
        r.forget(ID);
        assert_eq!(r.status(LAST + 5).await.saved_requests, 0);
        assert!(s.cancelled.is_cancelled());
    }
}

#[tokio::test]
async fn incomplete_measurement_needs_explicit_full_scope_and_cannot_be_requested_as_counts() {
    let (_dir, r) = opened(true).await;
    let q = query(&r).await;
    assert!(r.transcript_page(&q.to_string(), LAST + 1).is_ok());
    for name in [
        "literal_probe",
        "signal_bands",
        "quality_reasons",
        "turn_signals",
        "voice_bounds",
        "trial_voice",
        "channel_timing",
        "acoustic_only",
        "command_origin",
    ] {
        let mut bad = q.clone();
        let map = bad.as_object_mut().unwrap();
        if map.remove(name).is_none() {
            bad[name] = json!(true);
        }
        assert_eq!(
            r.transcript_page(&bad.to_string(), LAST + 1)
                .unwrap_err()
                .code(),
            tonic::Code::InvalidArgument
        );
    }
    for value in [json!(false), json!(null), json!(1), json!("true")] {
        let mut bad = q.clone();
        bad["cap_levels"] = value;
        assert!(r.transcript_page(&bad.to_string(), LAST + 1).is_err());
    }
}

#[tokio::test]
async fn no_invented_levels_on_legacy_mono_missing_measurement_or_invalid_other_energy() {
    for (advertise, include, energy) in [(false, true, 0), (true, false, 0), (true, true, u64::MAX)]
    {
        let (_dir, r) = opened(true).await;
        let (mut s, g) = connection(&r, advertise);
        let m = if include {
            observed(&g, 1, energy)
        } else {
            sample(&g)
        };
        assert!(s.accept_incomplete(m, &AmbientControlStatus::default(), || LAST + 1));
        let page = read(&r, &query(&r).await);
        assert_eq!(page["rows"][0]["duration_ms"], 6280);
        assert!(!page.to_string().contains("cap_levels"));
    }
}

#[tokio::test]
async fn pause_erases_evidence_and_invalidates_pending_payload_and_page() {
    let clear = AmbientControlStatus::default();
    let (_dir, r) = opened(true).await;
    let (mut s, g) = connection(&r, true);
    let q = query(&r).await;
    assert!(s.accept_incomplete(observed(&g, 1, 0), &clear, || LAST + 1));
    assert!(read(&r, &q).to_string().contains("cap_levels"));
    let next = s.renew(&clear, LAST + 1000).unwrap();
    let status = r.status(LAST + 1001).await;
    let paused = r
        .configure(request_state(false, &status.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(!paused.enabled && s.cancelled.is_cancelled());
    assert!(r.transcript_page(&q.to_string(), LAST + 1002).is_err());
    assert!(!s.accept_incomplete(observed(&next, 0, 1), &clear, || LAST + 1002));
    let fresh = r
        .configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert_eq!(fresh.saved_requests, 0);
    assert!(r.transcript_page(&q.to_string(), LAST + 1003).is_err());
}
