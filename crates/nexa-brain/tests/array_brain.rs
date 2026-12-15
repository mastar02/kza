//! One synthetic microphone election per isolated Brain. No real audio or HA.
//! See tests-v2/voice_lab/ARRAY_BRAIN_NATIVE.md for the input and proof limits.
#[path = "array_brain/admission.rs"]
mod admission;
#[path = "array_brain/house.rs"]
mod house;
#[path = "array_brain/input.rs"]
mod input;
#[allow(dead_code)]
mod support;
#[path = "array_brain/tests.rs"]
mod tests;

use std::{
    env,
    path::PathBuf,
    time::{Duration, Instant},
};

use futures_util::{StreamExt, stream};
use nexa_proto::v1::{self as v1, LiveEventKind as Event, Permission as P, Role, SttMode};
use prost::Message;
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};
use support::{Harness, Result, actor};
use tokio::{io::AsyncWriteExt, time::timeout};

use house::{Audit, Fixture};
use input::{Clip, Tail};

const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];

fn sha256(raw: &[u8]) -> String {
    const HEX: &[u8] = b"0123456789abcdef";
    let mut output = String::with_capacity(64);
    for &byte in digest(&SHA256, raw).as_ref() {
        output.push(char::from(HEX[(byte >> 4) as usize]));
        output.push(char::from(HEX[(byte & 15) as usize]));
    }
    output
}

fn operator() -> v1::ActorContext {
    actor(
        Role::Operator,
        &[
            P::AdminManage,
            P::DiagnosticsRead,
            P::ConversationsRead,
            P::VoicesRead,
            P::VoicesReview,
            P::AmbientControl,
        ],
    )
}

async fn run(clip: Clip) -> Result<Value> {
    let fixture = Fixture::new(clip.initial_on).await?;
    let mut h = Harness::start_with_sync(|cfg| fixture.configure(cfg)).await?;
    let measurement = admission::observe(&mut h, &fixture, &clip).await;
    // Shutdown even if observation failed, and count late HTTP effects too.
    let stopped = h.stop().await;
    let (result, audit) = measurement?;
    stopped?;
    audit.verify_closed(&fixture).await?;
    Ok(result)
}

fn absolute(key: &str) -> Result<PathBuf> {
    let path = PathBuf::from(env::var_os(key).ok_or("missing array lab path")?);
    if !path.is_absolute() || path.extension().is_none_or(|s| s != "jsonl") {
        return Err("array lab requires absolute JSONL paths".into());
    }
    Ok(path)
}

#[tokio::test]
#[ignore = "synthetic array input and a new output file required"]
async fn synthetic_array_brain() -> Result {
    let source = absolute("NEXA_ARRAY_INPUT")?;
    let target = absolute("NEXA_ARRAY_OUTPUT")?;
    let meta = tokio::fs::symlink_metadata(&source).await?;
    if !meta.is_file() || meta.len() > input::MAX_BYTES {
        return Err("not a bounded array lab input".into());
    }
    let raw = tokio::fs::read_to_string(source).await?;
    let rows = input::parse(&raw)?;
    let sha = sha256(raw.as_bytes());
    let mut results = stream::iter(rows)
        .map(|clip| timeout(Duration::from_secs(30), run(clip)))
        .buffered(4);
    let mut out = tokio::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(target)
        .await?;
    while let Some(result) = results.next().await {
        let mut row = result??;
        row["input_sha256"] = json!(sha);
        let mut line = serde_json::to_vec(&row)?;
        line.push(b'\n');
        out.write_all(&line).await?;
    }
    out.flush().await?;
    Ok(())
}
