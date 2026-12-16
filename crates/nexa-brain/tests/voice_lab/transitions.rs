//! TR1. Both observations come from the same isolated mock as the POSTs.
//! One explicit starting state per batch, never chosen from the transcript.
use super::*;
use rustix::fs::OFlags;
use std::{io::ErrorKind, os::unix::fs::MetadataExt, path::Path};
use tokio::io::AsyncReadExt;

#[derive(Clone, Copy)]
pub(super) struct Initial {
    light_on: bool,
    cosmos: bool,
}

impl Initial {
    pub(super) fn parse(value: &str) -> Result<Self> {
        let (light_on, cosmos) = match value {
            "off_off" => (false, false),
            "off_on" => (false, true),
            "on_off" => (true, false),
            "on_on" => (true, true),
            _ => return Err("invalid TR1 initial lighting".into()),
        };
        Ok(Self { light_on, cosmos })
    }
}

fn external(path: &Path) -> Result {
    let parent = path.parent().ok_or("missing TR1 directory")?;
    if !path.is_absolute() || path.file_name().is_none() || parent.canonicalize()? != parent {
        return Err("TR1 requires an absolute canonical directory".into());
    }
    for ancestor in parent.ancestors() {
        match ancestor.join(".git").symlink_metadata() {
            Err(e) if e.kind() == ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
            Ok(_) => return Err("TR1 paths must be outside Git".into()),
        }
    }
    Ok(())
}

pub(super) async fn read(input: &Path, output: &Path) -> Result<String> {
    external(input)?;
    external(output)?;
    match output.symlink_metadata() {
        Err(e) if e.kind() == ErrorKind::NotFound => (),
        Err(e) => return Err(e.into()),
        Ok(_) => return Err("TR1 needs a new output path".into()),
    }
    let mut file = tokio::fs::OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(input)
        .await?;
    let metadata = file.metadata().await?;
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err("TR1 needs a regular synthetic input file".into());
    }
    let mut raw = String::new();
    file.read_to_string(&mut raw).await?;
    let after = input.symlink_metadata()?;
    if after.dev() != metadata.dev()
        || after.ino() != metadata.ino()
        || after.modified()? != metadata.modified()?
        || after.len() != metadata.len()
        || after.len() != raw.len() as u64
        || after.nlink() != 1
    {
        return Err("TR1 input changed during read".into());
    }
    Ok(raw)
}

fn state(house: &Mutex<House>) -> Result<Value> {
    let h = house.lock().map_err(|_| "invalid TR1 fixture state")?;
    Ok(json!({
        "light_on": h.light_on, "cosmos": h.cosmos,
        "brightness": h.brightness, "rgb": h.rgb,
    }))
}

pub(super) async fn run(
    initial: Initial,
    row: Clip,
    suggestion: Option<Suggestion>,
    dispatches: &Dispatches,
) -> Result<Value> {
    let house = fixture(initial.light_on, initial.cosmos);
    let server = serve_home(suggestion, Arc::clone(&house)).await;
    let before = state(&house)?;
    // run_on stops the harness and accounts for every POST before returning.
    let mut outcome = run_on(row, suggestion, dispatches, server).await?;
    let after = state(&house)?;
    outcome["transition"] = json!({ "before": before, "after": after });
    Ok(outcome)
}

#[test]
fn unknown_initial_states_and_internal_paths_are_rejected() -> Result {
    for value in [
        "",
        "on",
        "on_on ",
        "11",
        "OFF_ON",
        "true_false",
        "off_on_on",
    ] {
        assert!(Initial::parse(value).is_err());
    }
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    assert!(external(Path::new("relative.jsonl")).is_err());
    std::fs::write(root.join(".git"), b"")?;
    assert!(external(&root.join("out")).is_err());
    Ok(())
}

#[tokio::test]
async fn refused_paths_do_not_overwrite_input_or_follow_links() -> Result {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir()?;
    let root = dir.path().canonicalize()?;
    let input = root.join("reads.jsonl");
    let output = root.join("out.jsonl");
    let link = root.join("alias");
    std::fs::write(&input, b"")?;
    symlink(&input, &link)?;
    assert!(read(&input, &input).await.is_err());
    assert!(read(&input, &link).await.is_err());
    assert!(read(&link, &output).await.is_err());
    assert_eq!(read(&input, &output).await?, "");
    std::fs::hard_link(&input, root.join("copy"))?;
    assert!(read(&input, &output).await.is_err());
    assert!(!output.exists());
    Ok(())
}

fn synthetic(text: &str) -> String {
    let read =
        json!({"text":text,"avg_logprob":-0.1,"compression_ratio":1.0,"no_speech_prob":0.001});
    json!({
        "schema":"nexa-synthetic-v1","id":"guard-tr1","clip":0,"kind":1,"score":0.95,
        "solo":true,"rms":0.04,"samples":42000,"shadow":"","command_tail":"quiet",
        "reads":[read,read]
    })
    .to_string()
}

fn snapshot(light_on: bool, cosmos: bool) -> Value {
    json!({"light_on":light_on, "cosmos":cosmos, "brightness":255,"rgb":[0,0,255]})
}

async fn trial(initial: &str, text: &str, tail: Tail) -> Result<Value> {
    let mut clip = parse(&synthetic(text))?.pop().ok_or("missing test clip")?;
    clip.command_tail = tail;
    let row = run(
        Initial::parse(initial)?,
        clip,
        Some(Suggestion::On),
        &Dispatches::default(),
    )
    .await?;
    assert_eq!(row["llm_calls"], 0);
    assert_eq!(row["missing_read"], false);
    assert_eq!(row["failure"], Value::Null);
    Ok(row)
}

#[tokio::test]
async fn confirmed_off_separates_a_real_mock_change_from_an_already_satisfied_request() -> Result {
    let text = "Nexa, apagá la luz";
    for (initial, light_on, cosmos) in [
        ("on_on", true, true),
        ("on_off", true, false),
        ("off_on", false, true),
        ("off_off", false, false),
    ] {
        let row = trial(initial, text, Tail::Quiet).await?;
        assert_eq!(row["transition"]["before"], snapshot(light_on, cosmos));
        assert_eq!(row["transition"]["after"], snapshot(false, cosmos));
        assert_eq!(row["confirmed"], true);
        assert_eq!(
            row["posts"],
            json!([{"path":"light/turn_off","body":{"entity_id":LAMP}}])
        );
    }
    let veto = trial("on_on", text, Tail::Continued).await?;
    assert_eq!(veto["reason"], "speech_continued");
    assert_eq!(veto["confirmed"], false);
    assert_eq!(veto["posts"], json!([]));
    assert_eq!(veto["transition"]["after"], snapshot(true, true));
    Ok(())
}

#[tokio::test]
async fn room_off_changes_both_devices_while_an_on_state_query_changes_neither() -> Result {
    let room = trial("on_on", "Nexa, apagá el escritorio", Tail::Quiet).await?;
    assert_eq!(room["confirmed"], true);
    assert_eq!(
        room["posts"],
        json!([
            {"path":"switch/turn_off","body":{"entity_id":COSMOS}},
            {"path":"light/turn_off","body":{"entity_id":LAMP}}
        ])
    );
    assert_eq!(room["transition"]["before"], snapshot(true, true));
    assert_eq!(room["transition"]["after"], snapshot(false, false));
    let query = trial(
        "on_off",
        "Nexa, ¿cómo está la luz del escritorio?",
        Tail::Quiet,
    )
    .await?;
    assert_eq!(query["admitted"], true);
    assert_eq!(query["reply"], "La luz está encendida al 100 por ciento.");
    assert_eq!(query["playback"], "completed");
    assert_eq!(query["posts"], json!([]));
    assert_eq!(query["receipts"], json!([]));
    assert_eq!(query["transition"]["before"], snapshot(true, false));
    assert_eq!(query["transition"]["after"], snapshot(true, false));
    Ok(())
}

#[test]
fn observed_attributes_do_not_depend_on_a_brain_receipt() -> Result {
    let house = fixture(true, false);
    let before = state(&house)?;
    let body = json!({"entity_id":LAMP,"brightness_pct":40,"rgb_color":[255,255,0]});
    house
        .lock()
        .map_err(|_| "poisoned test house")?
        .apply("light/turn_on", &body)
        .ok_or("mock operation failed")?;
    assert_eq!(before, snapshot(true, false));
    assert_eq!(
        state(&house)?,
        json!({
            "light_on":true,"cosmos":false,"brightness":102,"rgb":[255,255,0]
        })
    );
    Ok(())
}

#[tokio::test]
async fn legacy_and_tr1_share_the_receipt_except_for_timings_and_the_extra_field() -> Result {
    let dir = tempfile::tempdir()?;
    let legacy = dir.path().join("legacy.jsonl");
    let transition = dir.path().join("tr1.jsonl");
    let raw = synthetic("Nexa, prendé la luz") + "\n";
    run_batch(raw.clone(), &legacy, None).await?;
    run_batch(raw.clone(), &transition, Some(Initial::parse("off_off")?)).await?;
    assert!(
        run_batch(raw.clone(), &transition, Some(Initial::parse("on_on")?))
            .await
            .is_err()
    );
    let mut a: Value = serde_json::from_slice(&std::fs::read(legacy)?)?;
    let mut b: Value = serde_json::from_slice(&std::fs::read(&transition)?)?;
    assert_eq!(transition.metadata()?.mode() & 0o777, 0o600);
    assert_eq!(
        b["input_sha256"],
        json!(digest(&SHA256, raw.as_bytes()).as_ref())
    );
    assert!(a.get("transition").is_none());
    assert_eq!(b["transition"]["before"], snapshot(false, false));
    assert_eq!(b["transition"]["after"], snapshot(true, false));
    b.as_object_mut()
        .ok_or("missing TR1 receipt")?
        .remove("transition");
    for row in [&mut a, &mut b] {
        for key in ["decision_ms", "observation_ms"] {
            assert!(row[key].is_u64());
            row[key] = Value::Null;
        }
    }
    assert_eq!(a, b);
    Ok(())
}
