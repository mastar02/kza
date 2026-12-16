//! Voice turns, per-zone cancellation, and streaming playback.

#![allow(
    clippy::result_large_err,
    reason = "Tonic status carries gRPC metadata and codes across this boundary"
)]

mod command_tail;
mod compound;
mod dispatch;
mod followup;
pub(crate) mod llm;
mod multi_rate;
mod pending_light;
mod reread;
pub(crate) mod review;
mod source;
mod split_light;
mod tts;
mod turns;
mod withdrawal;

pub(crate) use turns::{ActiveTurns, Turn};
