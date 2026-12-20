//! Portable audio processing and transport contracts for Nexa's audio daemon.

pub mod ambient_guard;
pub mod arbiter;
pub mod barge_in;
pub mod capture_seal;
pub mod capture_store;
mod channel_comparison;
mod command_tail;
pub mod dsp;
mod echo;
pub mod endpoint;
pub mod grpc;
pub mod hw;
#[cfg(feature = "voice-lab")]
pub mod lab_intervals;
pub mod ma1260;
mod output_watchdog;
mod paired;
mod prefix_guard;
pub mod ring;
pub mod runtime;
mod signal_watchdog;
pub mod socket;
pub mod traits;
pub mod wake_bank;
mod wake_drop;
mod wake_peak;
