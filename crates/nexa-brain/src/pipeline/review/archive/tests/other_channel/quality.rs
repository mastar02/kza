//! RC1. Only the rejection class is retained. Exercise both projections.
use super::*;

fn projection(r: TranscribeResponse, requested: bool) -> Value {
    let rpc = Ok(Ok(r));
    let mut check = Check::Running;
    let mut card = json!({});
    if check.accept(classify(&rpc)).is_none() {
        let Check::Failed(failure) = check else {
            panic!("missing cause")
        };
        failure.project(&mut card, "failure", "quality", requested);
    }
    card
}

#[test]
fn rc1_closed_intervals_and_transport_precedence_match_the_old_gate() {
    fn edges(lo: f32, hi: f32, bit: u8) -> [(f32, u8); 7] {
        [
            (lo.next_down(), bit),
            (lo, 0),
            (hi, 0),
            (hi.next_up(), bit),
            (f32::NAN, 8),
            (f32::NEG_INFINITY, 8),
            (f32::INFINITY, 8),
        ]
    }
    for (speech, a) in edges(0.0, 0.7, 1) {
        for (logprob, b) in edges(-1.1, 0.0, 2) {
            for (ratio, c) in edges(0.1, 2.4, 4) {
                let reply = TranscribeResponse {
                    no_speech_prob: speech,
                    avg_logprob: logprob,
                    compression_ratio: ratio,
                    ..response("reservado")
                };
                let old = (0.0..=0.7).contains(&speech)
                    && (-1.1..=0.0).contains(&logprob)
                    && (0.1..=2.4).contains(&ratio);
                let mask = (a | b | c).min(8);
                let legacy = if old {
                    json!({})
                } else {
                    json!({"failure":"quality"})
                };
                assert_eq!(projection(reply.clone(), false), legacy);
                let mut expected = legacy;
                if !old {
                    expected["quality"] = json!(mask);
                }
                assert_eq!(projection(reply, true), expected);
            }
        }
    }
    let mut blank = response(" \u{feff} ");
    blank.no_speech_prob = 0.99;
    assert_eq!(projection(blank, true), json!({"failure":"empty"}));
    assert_eq!(projection(response(&"x".repeat(4096)), true), json!({}));
    assert_eq!(
        projection(response(&"x".repeat(4097)), true),
        json!({"failure":"quality","quality":8})
    );
}

fn rejected(mask: u8) -> TranscribeResponse {
    let mut r = result("reservado");
    if mask & 1 != 0 {
        r.no_speech_prob = 0.99;
    }
    if mask & 2 != 0 {
        r.avg_logprob = -1.2;
    }
    if mask & 4 != 0 {
        r.compression_ratio = 2.5;
    }
    if mask == 8 {
        r.text.push('\n');
    }
    r
}

fn detailed(a: &mut Archive) -> Value {
    let mut doc = a
        .private_page(
            0,
            "living",
            0,
            NOW,
            crate::pipeline::review::archive::Detail::Quality,
        )
        .unwrap();
    Archive::preview(&mut doc, "living").unwrap();
    doc
}

#[tokio::test(start_paused = true)]
async fn rc1_six_failures_per_row_are_bounded_and_only_add_the_requested_masks() {
    let mut a = Archive::new().unwrap();
    for n in 1..=MAX_PAGE + 1 {
        let (u, other) = pair(n as u64, 0, 2);
        assert!(a.insert(0, 1000, &u, NOW, None));
        let id = a.other_request(0, &u, NOW).unwrap().index;
        assert!(a.attach_other(0, id, &other, NOW));
        assert_eq!(a.next("es").unwrap().0, id);
        a.finish(id, Ok(&rejected(3)));
        assert_eq!(a.comparison(20_000).unwrap().0, id);
        a.finish_comparison(
            id,
            Ok(&TranscribeResponse {
                model_id: comparison::MODEL.into(),
                ..rejected(7)
            }),
        );
        for mask in [1, 2, 4, 8] {
            let (index, mut ticket, mut input) = take(&mut a);
            assert_eq!(index, id);
            assert!(ticket.prepare(&mut input));
            a.finish_signal(id, ticket, Ok(&rejected(mask)));
        }
    }
    let used = a.used;
    let old = page(&mut a);
    let mut new = detailed(&mut a);
    let wire = new.to_string();
    assert!(!wire.contains("reservado"));
    let growth = r#","second_quality":3,"third_quality":7"#.len() + 4 * r#","quality":1"#.len();
    assert_eq!(wire.len(), old.to_string().len() + MAX_PAGE * growth);
    assert!(wire.len() < 2 * 1024 * 1024);
    let rows = new["rows"].as_array_mut().unwrap();
    assert_eq!(rows.len(), MAX_PAGE);
    assert_eq!(rows.last().unwrap()["older"], true);
    for row in rows {
        let e = row["evaluation"].as_object_mut().unwrap();
        assert_eq!(e.remove("second_quality"), Some(json!(3)));
        assert_eq!(e.remove("third_quality"), Some(json!(7)));
        for (view, mask) in [
            ("neutral", 1),
            ("other_neutral", 2),
            ("peak", 4),
            ("hp100", 8),
        ] {
            let v = row["signal_trials"][view].as_object_mut().unwrap();
            assert_eq!(v.remove("quality"), Some(json!(mask)));
        }
    }
    assert_eq!(new, old);
    assert_eq!(a.used, used);
    assert!(a.purge(u64::MAX));
    assert!(!a.visible(&new));
    assert_eq!(detailed(&mut a)["rows"], json!([]));
}

#[tokio::test(start_paused = true)]
async fn rc1_late_results_cannot_attach_a_reason_to_a_retry_or_other_failure() {
    let (mut a, _, _, _) = requested();
    let (id, stale, _) = take(&mut a);
    a.finish_signal(id, stale, Err(Failure::Busy));
    let (_, retry, _) = take(&mut a);
    a.finish_signal(id, stale, Ok(&rejected(7)));
    assert_eq!(detailed(&mut a), page(&mut a));
    a.finish_signal(id, retry, Err(Failure::Interrupted));
    let (_, last, _) = take(&mut a);
    a.finish_signal(id, last, Err(Failure::Busy));
    a.finish_signal(id, last, Ok(&rejected(6)));
    let (_, good, _) = take(&mut a);
    a.finish_signal(id, good, Ok(&result("correcto")));
    let (_, blank, _) = take(&mut a);
    a.finish_signal(id, blank, Ok(&result(" ")));
    let p = detailed(&mut a);
    assert_eq!(p, page(&mut a));
    let s = &p["rows"][0]["signal_trials"];
    assert_eq!(s["neutral"]["failure"], "busy");
    assert_eq!(s["peak"]["status"], "done");
    assert_eq!(s["hp100"]["failure"], "empty");
    for failure in [
        Failure::Timeout,
        Failure::Interrupted,
        Failure::Operation,
        Failure::Storage,
    ] {
        let mut card = json!({});
        failure.project(&mut card, "failure", "quality", true);
        assert!(card.get("quality").is_none());
    }
}
