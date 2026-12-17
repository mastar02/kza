//! WE5 is a separate target so previously sealed capture runners do not change.
#![cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#![allow(clippy::unwrap_used)]

#[path = "voice_lab/wake_postfix.rs"]
mod wake_postfix;
