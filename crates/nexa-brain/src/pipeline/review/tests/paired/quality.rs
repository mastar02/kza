//! RC1. Private page negotiation must not outlive a single request.
use super::*;
use nexa_proto::v1::TranscribeResponse;
use serde_json::{Value, json};
use tonic::Code;

const NOW: u64 = 12_100;

fn query(revision: &str) -> Value {
    json!({"view":"private_review","room_id":"living","before":0,"revision":revision})
}

#[tokio::test]
async fn rc1_only_the_named_true_value_negotiates_the_private_extension() {
    let (_dir, r) = opened(true).await;
    let rev = r.status(NOW).await.revision;
    let invalid = |wire: String| {
        let error = r.transcript_page(&wire, NOW).unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
    };
    for flag in [
        json!(false),
        Value::Null,
        json!("true"),
        json!(1),
        json!([true]),
        json!({}),
    ] {
        let mut body = query(&rev);
        body["quality_reasons"] = flag;
        invalid(body.to_string());
    }
    invalid(json!(["private_review", "living", rev, 0, true]).to_string());
    let mut body = query(&rev);
    body["quality_reasons"] = json!(true);
    let wire = body.to_string();
    invalid(format!(
        r#"{},"quality_reasons":true}}"#,
        wire.trim_end_matches('}')
    ));
    body["rate_replay"] = json!(true);
    invalid(body.to_string());
    body.as_object_mut().unwrap().remove("rate_replay");
    body["view"] = json!("history");
    invalid(body.to_string());

    let (_dir, legacy) = opened(false).await;
    let mut request = query(&legacy.status(NOW).await.revision);
    request["quality_reasons"] = json!(true);
    assert_eq!(
        legacy
            .transcript_page(&request.to_string(), NOW)
            .unwrap_err()
            .code(),
        Code::FailedPrecondition
    );
}

#[tokio::test(start_paused = true)]
async fn rc1_opt_in_is_request_local_and_cannot_bypass_erasure_or_pause() {
    let (_dir, r) = opened(true).await;
    let rev = r.status(NOW).await.revision;
    let old = query(&rev).to_string();
    let mut body = query(&rev);
    body["quality_reasons"] = json!(true);
    let detailed = body.to_string();
    let u = turn();
    r.attempt(&u, NOW);
    assert_eq!(
        r.transcript_page(&old, NOW).unwrap(),
        r.transcript_page(&detailed, NOW).unwrap()
    );
    {
        let mut state = r.lock();
        let archive = state.window.as_mut().unwrap().archive.as_mut().unwrap();
        let (id, _) = archive.next("es").unwrap();
        let reply = TranscribeResponse {
            text: "rechazo sintético".into(),
            no_speech_prob: 0.98,
            avg_logprob: -1.6,
            compression_ratio: 1.0,
            ..Default::default()
        };
        archive.finish(id, Ok(&reply));
        assert_eq!(archive.comparison(20_000).unwrap().0, id);
        // The CPU model ID check precedes numerical filtering.
        archive.finish_comparison(id, Ok(&reply));
    }
    let legacy = r.transcript_page(&old, NOW).unwrap();
    let extended = r.transcript_page(&detailed, NOW).unwrap();
    assert!(!extended.contains("rechazo sintético") && !extended.contains("0.98"));
    let mut page: Value = serde_json::from_str(&extended).unwrap();
    let e = page["rows"][0]["evaluation"].as_object_mut().unwrap();
    assert_eq!(e["second_failure"], "quality");
    assert_eq!(e.remove("second_quality"), Some(json!(3)));
    assert_eq!(e["third_failure"], "operation");
    assert!(!e.contains_key("third_quality"));
    assert_eq!(page, serde_json::from_str::<Value>(&legacy).unwrap());
    assert_eq!(r.transcript_page(&old, NOW).unwrap(), legacy);

    let pending = r.register_change().unwrap();
    assert!(r.transcript_page(&detailed, NOW).is_err());
    drop(pending);
    r.forget(&u.utterance_id);
    let empty = r.transcript_page(&detailed, NOW).unwrap();
    assert_eq!(empty, r.transcript_page(&old, NOW).unwrap());
    assert!(!empty.contains("second_quality"));
    let paused = r
        .configure(request_state(false, &rev), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(r.transcript_page(&detailed, NOW).is_err());
    r.configure(all_present(&paused.revision), Arc::new(TestClock))
        .await
        .unwrap();
    assert!(r.transcript_page(&detailed, NOW).is_err());
}
