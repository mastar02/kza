//! HF12. Complete private pair denominator, independent of the HF4–10 bands.
//! Keep no positions or samples and never infer a zero from an absent frame.

use crate::channel_comparison::s16::{S16Floor, S16Pair};
use nexa_proto::v1::{PrivateChannelFloor, PrivateRawPairs};

pub(super) fn observe(totals: &mut PrivateChannelFloor, pair: Option<S16Pair>) {
    if totals.paired_frames == 1 {
        totals.raw_pairs = Some(PrivateRawPairs::default());
    }
    if let Some(raw) = &mut totals.raw_pairs
        && pair.and_then(|p| add(raw, p)).is_none()
    {
        // Never reconstruct a partial aggregate after a missing measurement.
        totals.raw_pairs = None;
    }
}

fn add(r: &mut PrivateRawPairs, p: S16Pair) -> Option<()> {
    let bump = |dst: &mut u64, n: u8| {
        *dst = dst.checked_add(u64::from(n))?;
        Some(())
    };
    let zero = p.live.floor == S16Floor::Zero;
    let low = p.live.floor != S16Floor::Above;
    bump(&mut r.live_zero, u8::from(zero))?;
    bump(&mut r.live_unit, u8::from(p.live.floor == S16Floor::Unit))?;
    bump(&mut r.peer_zero, u8::from(p.peer.floor == S16Floor::Zero))?;
    bump(&mut r.peer_unit, u8::from(p.peer.floor == S16Floor::Unit))?;
    bump(
        &mut r.both_floor,
        u8::from(low && p.peer.floor != S16Floor::Above),
    )?;
    bump(&mut r.mismatch, u8::from(p.mismatch))?;
    bump(&mut r.live_varying, p.live.varying)?;
    bump(&mut r.live_raised, p.live.raised)?;
    bump(&mut r.live_strong, p.live.strong)?;
    bump(&mut r.peer_varying, p.peer.varying)?;
    bump(&mut r.peer_raised, p.peer.raised)?;
    bump(&mut r.peer_strong, p.peer.strong)?;
    if low {
        bump(&mut r.during_floor_varying, p.peer.varying)?;
        bump(&mut r.during_floor_raised, p.peer.raised)?;
        bump(&mut r.during_floor_strong, p.peer.strong)?;
        if zero {
            bump(&mut r.during_zero_varying, p.peer.varying)?;
        }
    }
    Some(())
}

#[cfg(test)]
mod tests;
