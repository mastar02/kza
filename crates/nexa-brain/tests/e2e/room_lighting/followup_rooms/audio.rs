//! OF6-B. Decisions on completed synthetic ASR reads, not an ASR latency
//! simulation. Preserve the received frame count (zero PCM on the mock STT
//! wire), B's timestamps and the instant at which the quiet tail was known.
//! The external producer seals these exact records against OF6 wave hashes.
use super::*;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::Read as _;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

const LIVING: usize = 3;
const FRAME: usize = 1280;
const ARMS: [(&str, usize); 6] = [
    ("fast160", 2),
    ("fast560", 7),
    ("fast1120", 14),
    ("paced160", 2),
    ("paced560", 7),
    ("paced1120", 14),
];
const ITEMS: [(&str, usize); 4] = [
    ("named_on", 0),
    ("named_off", 1),
    ("bare_off", 18),
    ("negated", 56),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hypothesis {
    text: String,
    model_id: String,
    latency_ms: u32,
    avg_logprob: f32,
    compression_ratio: f32,
    no_speech_prob: f32,
}

impl Hypothesis {
    fn valid(&self) -> bool {
        self.text.len() <= 4096
            && self.model_id == "whisper-v3-turbo"
            && self.avg_logprob.is_finite()
            && self.compression_ratio.is_finite()
            && (0.0..=1.0).contains(&self.no_speech_prob)
    }

    fn response(&self) -> v1::TranscribeResponse {
        v1::TranscribeResponse {
            text: self.text.clone(),
            model_id: self.model_id.clone(),
            latency_ms: self.latency_ms,
            avg_logprob: self.avg_logprob,
            compression_ratio: self.compression_ratio,
            no_speech_prob: self.no_speech_prob,
            ..Default::default()
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Clip {
    start: usize,
    end: usize,
    pcm: String,
    kind: i32,
    room: String,
    epoch: u64,
    parent_match: bool,
    score: f32,
    solo: bool,
    ambiguous_source: bool,
    continues_segment: bool,
    leading_speech_cut: bool,
    rms_bits: u32,
    speech_ratio_bits: u32,
    tail: String,
    captured_ms: i64,
    received_ms: i64,
    resolved_ms: i64,
    monotonic_resolved_ms: u64,
    // A null field means no clock proof. A missing field is malformed.
    #[serde(deserialize_with = "Deserialize::deserialize")]
    bound_ms: Option<i64>,
}

impl Clip {
    fn valid(&self, gap: usize) -> bool {
        self.start >= (30 - gap) * FRAME
            && self.start.is_multiple_of(FRAME)
            && self.end.is_multiple_of(FRAME)
            && self.end < 512_000
            && (3 * FRAME..=54 * FRAME).contains(&self.end.saturating_sub(self.start))
            && self.pcm.len() == 64
            && self
                .pcm
                .bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
            && self.kind == Kind::FollowUp as i32
            && self.room == "living"
            && self.epoch == 0
            && self.parent_match
            && self.score.to_bits() == 0
            && !self.solo
            && !self.ambiguous_source
            && !self.continues_segment
            && (1..=1.0_f32.to_bits()).contains(&self.rms_bits)
            && (1..=1.0_f32.to_bits()).contains(&self.speech_ratio_bits)
            && self.tail == "quiet"
            && self.bound_ms.is_none_or(|ms| (-20_000..=self.captured_ms).contains(&ms))
            && (0..=self.received_ms).contains(&self.captured_ms)
            && (self.received_ms..=20_000).contains(&self.resolved_ms)
            && self.monotonic_resolved_ms <= 20_000
            // Either clock may straddle a millisecond. Reject a wall
            // jump larger than one frame before evaluating any row.
            && self.resolved_ms.unsigned_abs().abs_diff(self.monotonic_resolved_ms) <= 80
    }

    fn message(&self, reply: i64) -> Result<v1::AudioUtterance> {
        let offset = |delta| -> Result<u64> {
            let ms = reply.checked_add(delta).ok_or("invalid OF6 clock")?;
            if ms <= 0 {
                return Err("OF6 clock outside test range".into());
            }
            Ok(u64::try_from(ms)?)
        };
        Ok(v1::AudioUtterance {
            utterance_id: "next".into(),
            follow_up_of: "prime".into(),
            room_id: self.room.clone(),
            kind: self.kind,
            capture_epoch: self.epoch,
            captured_at_unix_ms: offset(self.captured_ms)?,
            audio_start_bound_unix_ms: self.bound_ms.map(offset).transpose()?.unwrap_or_default(),
            wake_score: self.score,
            rms: f32::from_bits(self.rms_bits),
            speech_ratio: f32::from_bits(self.speech_ratio_bits),
            uncontested_wake: self.solo,
            ambiguous_source: self.ambiguous_source,
            continues_segment: self.continues_segment,
            leading_speech_cut: self.leading_speech_cut,
            ..Default::default()
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    id: String,
    arm: String,
    item: String,
    clip: Clip,
    reads: [Hypothesis; 2],
}

fn parse(bytes: &[u8]) -> Result<Vec<Row>> {
    let mut keys = HashSet::new();
    let mut rows = Vec::new();
    for line in bytes
        .strip_suffix(b"\n")
        .ok_or("missing OF6 line ending")?
        .split(|&b| b == b'\n')
    {
        let row: Row = serde_json::from_slice(line).map_err(|_| "invalid OF6 record")?;
        let (_, gap) = ARMS
            .iter()
            .find(|(arm, _)| *arm == row.arm)
            .ok_or("invalid OF6 arm")?;
        let (_, item) = ITEMS
            .iter()
            .find(|(key, _)| *key == row.item)
            .ok_or("invalid OF6 item")?;
        if !(0..3).any(|voice| row.id == format!("tune-{voice}-{item:03}-0"))
            || !keys.insert((row.id.clone(), row.arm.clone()))
            || !row.clip.valid(*gap)
            || !row.reads.iter().all(Hypothesis::valid)
        {
            return Err("inconsistent OF6 input".into());
        }
        // Every relative timestamp has to bind even at the smallest
        // supported origin. The actual harness clock starts much later.
        row.clip.message(20_001)?;
        rows.push(row);
    }
    if rows.len() != 3 * ITEMS.len() * ARMS.len() {
        return Err("incomplete OF6 grid".into());
    }
    Ok(rows)
}

fn load() -> Result<Vec<Row>> {
    let path = PathBuf::from(std::env::var_os("NEXA_OF6_BRAIN").ok_or("missing OF6 input")?);
    if !path.is_absolute()
        || path.canonicalize()? != path
        || path.ancestors().any(|p| p.join(".git").exists())
        || !path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s.starts_with("of6-brain-") && s.ends_with(".jsonl"))
    {
        return Err("invalid OF6 path".into());
    }
    const LIMIT: u64 = 2 << 20;
    let file = std::fs::File::open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 || meta.len() > LIMIT {
        return Err("invalid OF6 package".into());
    }
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != meta.len() {
        return Err("OF6 input changed".into());
    }
    parse(&bytes)
}

async fn second_turn(lab: &mut Lab, row: &Row, on: bool) -> Result<Step> {
    let clip = &row.clip;
    let clock = lab.h.clock.clone();
    let reply = clock.now();
    let u = clip.message(reply)?;
    let before = lab.state();
    let requests = lab.h.tail.requests.clone();
    let answer = lab.h.tail.hold(&u.utterance_id).await;
    let reads = row.reads.iter().map(Hypothesis::response).collect();
    clock.advance_ms(clip.received_ms);
    lab.h
        .capture_scripted_at(u.clone(), clip.end - clip.start, reads)
        .await?;
    // A rejected command need not ask for a tail. Hold any real request
    // until simulated completion, without adding wall time for ASR or VAD.
    let observation = lab.observe(&u, on, before);
    tokio::pin!(observation);
    let asked = async {
        while requests.lock().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    let step = tokio::select! {
        result = &mut observation => {
            let step = result?;
            assert!(!step.tail, "turn ended before its OF6 tail");
            step
        }
        () = asked => {
            clock.advance_ms(clip.resolved_ms-clip.received_ms);
            answer.send(Ok(v1::CommandTailResult{state:v1::CommandTailState::Quiet.into()}))
                .map_err(|_|"OF6 tail request abandoned")?;
            let step=observation.await?;
            assert!(step.tail);
            step
        }
    };
    let elapsed = if step.tail {
        clip.resolved_ms
    } else {
        clip.received_ms
    };
    assert_eq!(clock.now(), reply + elapsed);
    Ok(step)
}

async fn evaluate(row: &Row) -> Result<Value> {
    // "No prendas" begins with an OFF primer so any forbidden ON is visible.
    let on = matches!(row.item.as_str(), "named_on" | "negated");
    let request = row.item != "negated";
    let mut initial = [!on; 4];
    initial[LIVING] = on;
    let mut lab = Lab::open(initial).await?;
    let command = v1::AudioUtterance {
        utterance_id: "prime".into(),
        room_id: ROOMS[LIVING].0.into(),
        kind: Kind::Command.into(),
        wake_score: 0.95,
        uncontested_wake: true,
        capture_epoch: 0,
        ..Default::default()
    };
    let prime = lab
        .run(&format!("Nexa, {}", body(!on)), &command, !on)
        .await?;
    assert!(prime.completed && prime.switch(LIVING, !on) && !prime.permit);
    assert_eq!(lab.state(), [!on; 4]);
    let second = second_turn(&mut lab, row, on).await?;
    lab.close().await?;

    let model = second.posts.contains(&MODEL);
    let wrong_post = second
        .home_posts()
        .any(|p| !request || p != LIVING * 2 + usize::from(on));
    let duplicate =
        second.home_posts().count() > 1 || second.receipts.len() > 1 || second.effects.len() > 1;
    let mut target = second.before;
    target[LIVING] = on;
    let accidental = second.before != second.after && (!request || second.after != target);
    let hit =
        request && second.hit(LIVING, on) && !model && !duplicate && !wrong_post && !accidental;
    Ok(json!({
        "id":row.id,"arm":row.arm,"item":row.item,
        "prime":prime,"second":second,
        "hit":hit,"wrong_post":wrong_post,"duplicate":duplicate,
        "model":model,"accidental":accidental,
    }))
}

#[tokio::test]
#[ignore = "OF6-B requires a sealed synthetic follow-up package"]
async fn of6_followup_brain() -> Result {
    let rows = load()?;
    println!();
    for row in rows {
        println!("OF6B {}", evaluate(&row).await?);
    }
    Ok(())
}

#[test]
fn of6_binding_preserves_clock_bounds_and_read_order() -> Result {
    let mut bytes = Vec::new();
    let mut input = json!({
        "start":28*FRAME, "end":42*FRAME, "pcm":"a".repeat(64),
        "kind":3,"room":"living","epoch":0,"parent_match":true,
        "score":0.0,"solo":false,"ambiguous_source":false,
        "continues_segment":false,"leading_speech_cut":false,
        "rms_bits":0.045_f32.to_bits(),"speech_ratio_bits":0.5_f32.to_bits(),
        "tail":"quiet","received_ms":1960,"resolved_ms":3880,
        "monotonic_resolved_ms":3881,"captured_ms":240,"bound_ms":-80,
    });
    let read = |word: &str| {
        json!({
            "text":word,"model_id":"whisper-v3-turbo","latency_ms":7,
            "avg_logprob":-0.5,"compression_ratio":1.1,"no_speech_prob":0.01,
        })
    };
    for (arm, _) in ARMS {
        for (item, index) in ITEMS {
            for v in 0..3 {
                serde_json::to_writer(
                    &mut bytes,
                    &json!({
                        "id":format!("tune-{v}-{index:03}-0"), "arm":arm,"item":item,
                        "clip":input,"reads":[read("primera"),read("segunda")],
                    }),
                )?;
                bytes.push(b'\n');
            }
        }
    }
    let rows = parse(&bytes)?;
    assert_eq!(rows.len(), 72);
    let mut row = rows.into_iter().next().ok_or("empty control")?;
    assert_eq!(row.reads[0].response().text, "primera");
    assert_eq!(row.reads[1].response().text, "segunda");
    for (bound, expected) in [
        (Some(-80), 9920),
        (Some(0), 10000),
        (Some(30), 10030),
        (None, 0),
    ] {
        row.clip.bound_ms = bound;
        let u = row.clip.message(10000)?;
        assert_eq!(u.audio_start_bound_unix_ms, expected);
        assert_eq!(u.captured_at_unix_ms, 10240);
        assert_eq!(u.capture_epoch, 0);
        assert_eq!(u.follow_up_of, "prime");
    }
    row.clip.bound_ms = Some(241);
    assert!(!row.clip.valid(2));
    row.clip.bound_ms = Some(-20_001);
    assert!(!row.clip.valid(2));
    row.clip.bound_ms = Some(-20_000);
    assert!(row.clip.valid(2));
    assert_eq!(row.clip.message(20_001)?.audio_start_bound_unix_ms, 1);
    row.clip.monotonic_resolved_ms = 3_960;
    assert!(row.clip.valid(2));
    row.clip.monotonic_resolved_ms = 3_961;
    assert!(!row.clip.valid(2));
    assert!(
        input
            .as_object_mut()
            .ok_or("missing clip")?
            .remove("bound_ms")
            .is_some()
    );
    assert!(serde_json::from_value::<Clip>(input).is_err());
    let first = bytes.iter().position(|b| *b == b'\n').ok_or("missing LF")? + 1;
    assert!(parse(&bytes[first..]).is_err());
    bytes.extend_from_within(..first);
    assert!(parse(&bytes).is_err());
    Ok(())
}
