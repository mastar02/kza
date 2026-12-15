//! Trust only externally pinned native v2 evidence for the published 348-case
//! tune manifest. Never open WAVs, run decoders, modify artifacts or emit text.

use std::{
    collections::BTreeMap,
    env,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
};

use ring::digest::{SHA256, digest};
use serde_json::{Value, json};

use super::{
    Query, RouterEngine, addressed_body, normalize_utterance, question, same_question, words,
};

const TUNE: &str = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da";
type Result<T> = std::result::Result<T, &'static str>;

fn pinned(path: &Path, pin: &str) -> Result<String> {
    let meta = fs::symlink_metadata(path).map_err(|_| "missing artifact")?;
    if !meta.is_file() || meta.len() > 64 * 1024 * 1024 {
        return Err("invalid artifact");
    }
    let raw = fs::read_to_string(path).map_err(|_| "invalid artifact")?;
    let mut hex = String::new();
    for b in digest(&SHA256, raw.as_bytes()).as_ref() {
        write!(&mut hex, "{b:02x}").map_err(|_| "cannot hash")?;
    }
    if hex != pin {
        return Err("mismatched sha256");
    }
    Ok(raw)
}

fn parse(line: &str) -> Result<Value> {
    serde_json::from_str(line).map_err(|_| "invalid JSON")
}

fn load(name: &str) -> Result<String> {
    env::var(name).map_err(|_| "missing readcheck input")
}

fn sha256_text(value: &Value) -> bool {
    value
        .as_str()
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
}

fn validate_source(run: &Value) -> Result<()> {
    let git = run["source"]["git"].as_str().ok_or("missing revision")?;
    let opts = &run["decoder"];
    if run["schema"] != "nexa-experiment-v2"
        || !matches!(run["state"].as_str(), Some("blocked" | "complete"))
        || run["mode"] != "native"
        || run["engine"] != "turbo"
        || run["scope"] != "synthetic_pipeline"
        || run["bank"] != json!({"manifest_sha256":TUNE, "cases":348, "split":"tune"})
        || run["production_authorized_by_report"] != false
        || run["source"]["dirty"] != false
        || !sha256_text(&run["source"]["runners"]["tests-v2/voice_lab/recognize.py"])
        || run["concurrency"].as_u64().is_none_or(|k| k == 0)
        || git.len() != 40
        || !git.bytes().all(|b| b.is_ascii_hexdigit())
        || run.get("forced_score").is_some()
        || run.get("suggestion") != Some(&Value::Null)
        || opts["engine"] != "turbo"
        || opts["pad"] != 0
        || opts["vad"] != false
        || opts["hints"] != false
        || opts.get("vocabulary").is_some()
        || opts.get("prompt").is_some()
        || !["nemo-parakeet-tdt-0.6b-v3", "whisper-v3-turbo"]
            .iter()
            .all(|&model| sha256_text(&run["models"][model]["sha256"]))
    {
        return Err("expected a clean native tune run with neutral Turbo and Parakeet");
    }
    Ok(())
}

fn verify_clip(case: &Value, clip: &Value, index: usize, read: &Value, turn: &Value) -> Result<()> {
    let start = clip["start"].as_u64().ok_or("missing start")?;
    let end = clip["end"].as_u64().ok_or("missing end")?;
    if start >= end
        || end > case["samples"].as_u64().ok_or("missing samples")?
        || read["samples"] != end - start
        || read["schema"] != "nexa-synthetic-v1"
        || read["sha256"] != case["sha256"]
        || read["reads"][0]["model_id"] != "whisper-v3-turbo"
        || ![read, turn]
            .iter()
            .all(|r| r["id"] == case["id"] && r["clip"] == index)
        // The two historical runs predate command_tail. Its absence is
        // permitted on both sides only and never counts as a tail proof.
        || read.get("command_tail") != clip.get("command_tail")
        || !["kind", "score", "solo", "rms", "shadow", "leading_speech_cut"]
        .iter()
        .all(|&k| read[k] == clip[k])
        || !read["score"].is_number()
        || !read["rms"].is_number()
        || !read["solo"].is_boolean()
        || !read["shadow"].is_string()
        || !read["leading_speech_cut"].is_boolean()
        || !matches!(read["kind"].as_u64(), Some(1 | 5))
        || !turn["admitted"].is_boolean()
        || !turn["posts"].is_array()
    {
        return Err("inconsistent capture, ASR or TURN");
    }
    Ok(())
}

// An original disagreement is necessary but not sufficient. Require an
// otherwise silent single rejection. Never assume that two of the original
// Whisper reads are independent, or that a missing receipt implies a veto.
fn isolated_veto(turn: &Value) -> bool {
    turn["admitted"] == false
        && turn["reason"] == "unverified_multi_rate_wake"
        && turn["multi_rate_gate"] == "tokens_disagree"
        && turn["reply"] == ""
        && turn["playback"] == "silent"
        && turn["reads_used"] == 1
        && turn["reads_requested"] == 1
        && turn["missing_read"] == false
        && turn["llm_calls"] == 0
        && turn["posts"] == json!([])
        && turn["receipts"] == json!([])
        && turn["confirmed"] == false
}

#[test]
fn missing_provenance_and_matching_omissions_do_not_prove_a_clip() {
    let hash = "a".repeat(64);
    let mut run = json!({
        "schema":"nexa-experiment-v2", "state":"complete", "mode":"native",
        "scope":"synthetic_pipeline", "engine":"turbo", "suggestion":null,
        "bank":{"manifest_sha256":TUNE,"cases":348,"split":"tune"},
        "decoder":{"engine":"turbo","pad":0,"vad":false,"hints":false},
        "source":{"dirty":false,"git":"1".repeat(40),
          "runners":{"tests-v2/voice_lab/recognize.py":hash}},
        "production_authorized_by_report":false, "concurrency":1,
        "models":{"nemo-parakeet-tdt-0.6b-v3":{"sha256":hash},"whisper-v3-turbo":{"sha256":hash}}
    });
    assert!(validate_source(&run).is_ok());
    run["concurrency"] = json!(0);
    assert!(validate_source(&run).is_err());
    run["concurrency"] = json!(1);
    run["source"]["runners"] = json!({});
    assert!(validate_source(&run).is_err());

    let case = json!({"id":"synthetic","samples":1280,"sha256":hash});
    let mut clip = json!({"kind":1,"score":0.95,"solo":true,"rms":0.1,
        "shadow":"","leading_speech_cut":false,"start":0,"end":1280});
    let mut read = json!({"id":"synthetic","clip":0,"schema":"nexa-synthetic-v1",
        "samples":1280,"sha256":hash,"kind":1,"score":0.95,"solo":true,"rms":0.1,
        "shadow":"","leading_speech_cut":false,"reads":[{"model_id":"whisper-v3-turbo"}]});
    let turn = json!({"id":"synthetic","clip":0,"admitted":false,"posts":[]});
    assert!(verify_clip(&case, &clip, 0, &read, &turn).is_ok());
    for key in ["score", "solo", "rms", "shadow", "leading_speech_cut"] {
        let old = clip[key].take();
        read[key] = Value::Null;
        assert!(verify_clip(&case, &clip, 0, &read, &turn).is_err(), "{key}");
        clip[key] = old.clone();
        read[key] = old;
    }
}

fn evidence(read: &Value) -> bool {
    let first = &read["reads"][0];
    // The pinned tune manifest uses 16 kHz. Bound the entire clip to
    // <10 s even though capture_scripted subtracts up to 2 s of pre-roll.
    // The receipts have no independent clock or sample-rate measurement.
    read["kind"] == 5
        && read["solo"] == true
        && read["leading_speech_cut"] == false
        && read["samples"]
            .as_u64()
            .is_some_and(|n| (1..160_000).contains(&n))
        && read["score"]
            .as_f64()
            .is_some_and(|n| (0.60..=1.0).contains(&n))
        && read["rms"].as_f64().is_some_and(|n| n > 0.0 && n <= 1.0)
        && first["no_speech_prob"]
            .as_f64()
            .is_some_and(|n| (0.0..=0.03).contains(&n))
        && first["avg_logprob"]
            .as_f64()
            .is_some_and(|n| (-0.50..=0.0).contains(&n))
        && first["compression_ratio"]
            .as_f64()
            .is_some_and(|n| (0.1..=2.0).contains(&n))
}

#[derive(Default)]
struct Summary {
    counts: BTreeMap<&'static str, usize>,
    comparisons: Vec<Value>,
}

impl Summary {
    fn count(&mut self, label: &'static str, present: bool) {
        *self.counts.entry(label).or_default() += usize::from(present);
    }

    fn observe(
        &mut self,
        router: &RouterEngine,
        case: &Value,
        single: bool,
        read: &Value,
        turn: &Value,
    ) -> Result<()> {
        let primary = read["reads"][0]["text"].as_str().ok_or("missing Whisper")?;
        let shadow = read["shadow"].as_str().ok_or("missing shadow field")?;
        let independent = read["kind"] == 5 && !words(shadow).is_empty();
        let different = independent && words(primary) != words(shadow);
        let (first, second) = if independent {
            (question(router, primary), question(router, shadow))
        } else {
            (None, None)
        };
        let pair = same_question(first, second);
        let both_named = independent
            && [primary, shadow]
                .into_iter()
                .all(|text| addressed_body(&normalize_utterance(text)).is_some());
        let veto = different && isolated_veto(turn);
        let candidate = veto && pair.is_some() && single && evidence(read);

        // Consult the synthetic label only after the independent comparison.
        let expected = case["expected"].as_str().ok_or("missing label")?;
        let target = matches!(expected, "time" | "state");
        let correct = pair.map(Query::expected) == Some(expected);
        self.count("clips", true);
        self.count("historical_admissions", turn["admitted"] == true);
        self.count("query_clips", target);
        self.count(
            "historical_query_admissions",
            target && turn["admitted"] == true,
        );
        self.count("independent_pairs", independent);
        self.count("unequal_words", different);
        self.count("confirmed_disagreement_vetoes", veto);
        self.count("query_disagreement_vetoes", target && veto);
        let named_veto = target && veto && both_named;
        self.count("query_veto_both_named", named_veto);
        self.count(
            "named_veto_only_turbo",
            named_veto && first.is_some() && second.is_none(),
        );
        self.count(
            "named_veto_only_parakeet",
            named_veto && second.is_some() && first.is_none(),
        );
        self.count(
            "named_veto_neither",
            named_veto && first.is_none() && second.is_none(),
        );
        self.count(
            "named_veto_both_valid",
            named_veto && first.is_some() && second.is_some(),
        );
        self.count("typed_equal_words", !different && pair.is_some());
        self.count("typed_unequal_words", different && pair.is_some());
        self.count("candidate_expected", candidate && correct);
        self.count("candidate_unexpected", candidate && !correct);
        if target || pair.is_some() {
            self.comparisons.push(json!({
                "id":case["id"], "clip":read["clip"], "expected":expected,
                "historical_admitted":turn["admitted"], "independent":independent,
                "both_named":both_named, "turbo_query":first, "parakeet_query":second,
                "unequal_words":different, "historical_disagreement_veto":veto,
                "typed_pair":pair, "single":single, "recorded_evidence":evidence(read),
                "candidate":candidate
            }));
        }
        Ok(())
    }
}

pub(super) fn measure() -> Result<Value> {
    let path = PathBuf::from(load("NEXA_READCHECK_RUN")?);
    let pin = load("NEXA_READCHECK_SHA256")?;
    let bank = PathBuf::from(load("NEXA_READCHECK_BANK")?);
    if path.file_name().and_then(|p| p.to_str()) != Some("run.json") {
        return Err("expected run.json");
    }
    let run = parse(&pinned(&path, &pin)?)?;
    validate_source(&run)?;
    let manifest = pinned(&bank.join("manifest.jsonl"), TUNE)?;
    let hashes = &run["artifacts"];
    let file = |key: &str| {
        pinned(
            &path.with_file_name(key),
            hashes[key].as_str().ok_or("missing pin")?,
        )
    };
    let report = parse(&file("report.json")?)?;
    let meta = parse(&file("reads.meta.json")?)?;
    if report["scope"] != "synthetic_single_room"
        || report["manifest"] != TUNE
        || report["production_authorized_by_report"] != false
        || report["capture_sha256"] != hashes["capture.jsonl"]
        || report["reads_sha256"] != hashes["reads.jsonl"]
        || report["receipts_sha256"] != hashes["receipts.jsonl"]
        || meta["mode"] != "native"
        || meta["capture"] != hashes["capture.jsonl"]
        || meta["manifest"] != TUNE
        || meta["git"] != run["source"]["git"]
        || meta["options"] != run["decoder"]
        || meta["runner"] != run["source"]["runners"]["tests-v2/voice_lab/recognize.py"]
    {
        return Err("inconsistent report or decoder provenance");
    }

    let capture = file("capture.jsonl")?;
    let reads = file("reads.jsonl")?;
    let receipts = file("receipts.jsonl")?;
    // The native Rust receipt stores the 32 raw bytes as a JSON array.
    // Run manifests, above, use hexadecimal strings instead.
    let input = json!(digest(&SHA256, reads.as_bytes()).as_ref());
    let mut captures = capture.lines();
    let mut rows = reads.lines();
    let mut turns = receipts.lines();
    let router = RouterEngine::default();
    let mut stats = Summary::default();
    for case in manifest.lines() {
        let case = parse(case)?;
        let event = parse(captures.next().ok_or("missing event")?)?;
        if event["id"] != case["id"] || event["sha256"] != case["sha256"] {
            return Err("mismatched capture");
        }
        let clips = event["clips"].as_array().ok_or("missing clips")?;
        let target = matches!(case["expected"].as_str(), Some("time" | "state"));
        stats.count("query_cases", target);
        stats.count("queries_without_clips", target && clips.is_empty());
        let id = case["id"].as_str().ok_or("missing case ID")?;
        let original = report["cases"][id]
            .as_str()
            .ok_or("missing original outcome")?;
        stats.count(
            "historical_correct_replies",
            target && original == "correct_reply",
        );
        for (i, clip) in clips.iter().enumerate() {
            let read = parse(rows.next().ok_or("missing ASR")?)?;
            let turn = parse(turns.next().ok_or("missing TURN")?)?;
            verify_clip(&case, clip, i, &read, &turn)?;
            if turn["input_sha256"] != input
                || turn.get("suggestion") != run.get("suggestion")
                || turn["concurrency"] != run["concurrency"]
            {
                return Err("receipt not bound to original reads");
            }
            stats.observe(&router, &case, clips.len() == 1, &read, &turn)?;
        }
    }
    if captures.next().is_some()
        || rows.next().is_some()
        || turns.next().is_some()
        || meta["rows"] != reads.lines().count()
    {
        return Err("incomplete or extra evidence");
    }
    Ok(json!({
        "scope":"synthetic_tune_textual_ceiling", "production_authorized_by_report":false,
        "historical_git":run["source"]["git"], "run_sha256":pin,
        "live_timing_verified":false, "replayed":false, "counts":stats.counts,
        "comparisons":stats.comparisons,
    }))
}

#[test]
fn a_rejected_clip_is_not_automatically_a_candidate() -> Result<()> {
    let router = RouterEngine::default();
    let case = json!({"expected":"time","id":"tune-0-015-0"});
    let read = json!({
        "kind":5,"clip":0,"solo":true,"leading_speech_cut":false,"score":0.60,
        "rms":0.05,"samples":32000,"shadow":"Nexa que hora es",
        "reads":[{"text":"Nexa decime la hora","avg_logprob":-0.50,
                  "compression_ratio":1.0,"no_speech_prob":0.03},
                 {"text":"Nexa que hora es"}]
    });
    let turn = json!({
        "admitted":false,"reason":"unverified_multi_rate_wake","multi_rate_gate":"tokens_disagree",
        "reply":"","playback":"silent","reads_used":1,"reads_requested":1,"missing_read":false,
        "llm_calls":0,"posts":[],"receipts":[],"confirmed":false
    });
    let measure = |read: &Value, turn: &Value, single| {
        let mut s = Summary::default();
        s.observe(&router, &case, single, read, turn)?;
        Ok::<_, &'static str>(s.counts["candidate_expected"])
    };
    assert_eq!(measure(&read, &turn, true)?, 1);
    assert_eq!(measure(&read, &turn, false)?, 0);
    let mut stats = Summary::default();
    for (a, b) in [
        ("Nexa decime en la hora", "Nexa decime la hora"),
        ("Nexa qué hora tenemos", "Nexa qué ahora tenemos"),
        ("Alexa decime la hora", "Nexa qué hora es"),
    ] {
        let mut changed = read.clone();
        changed["reads"][0]["text"] = json!(a);
        changed["shadow"] = json!(b);
        stats.observe(&router, &case, true, &changed, &turn)?;
    }
    assert_eq!(stats.counts["query_disagreement_vetoes"], 3);
    assert_eq!(stats.counts["query_veto_both_named"], 2);
    assert_eq!(stats.counts["named_veto_only_turbo"], 1);
    assert_eq!(stats.counts["named_veto_only_parakeet"], 1);
    assert_eq!(stats.counts["candidate_expected"], 0);
    // A spurious agreement on a control must be counted as unexpected.
    stats.observe(&router, &json!({"expected":"none"}), true, &read, &turn)?;
    assert_eq!(stats.counts["candidate_unexpected"], 1);
    for (key, value) in [
        ("admitted", json!(true)),
        ("reason", json!("preceding_speech_cut")),
        ("multi_rate_gate", Value::Null),
        ("reads_requested", json!(2)),
        ("posts", json!([{}])),
        ("llm_calls", json!(1)),
        ("playback", json!("completed")),
    ] {
        let mut changed = turn.clone();
        changed[key] = value;
        assert_eq!(measure(&read, &changed, true)?, 0);
    }
    for (key, value) in [
        ("kind", json!(1)),
        ("solo", json!(false)),
        ("score", json!(0.59)),
        ("rms", json!(0.0)),
        ("leading_speech_cut", json!(true)),
        ("samples", json!(160000)),
        ("shadow", json!("")),
        ("shadow", json!("Nexa, decime la hora.")),
    ] {
        let mut changed = read.clone();
        changed[key] = value;
        assert_eq!(measure(&changed, &turn, true)?, 0);
    }
    for key in ["avg_logprob", "compression_ratio", "no_speech_prob"] {
        let mut changed = read.clone();
        changed["reads"][0][key] = Value::Null;
        assert_eq!(measure(&changed, &turn, true)?, 0);
    }
    Ok(())
}
