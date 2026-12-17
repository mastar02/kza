//! HF20. Borrow only the pre-roll already in use, immediately before a
//! primary decision can consume it. Never store samples or create a second
//! ring here. Only the sealed packet may be handed to a blocking worker.
use super::{AmbientStamp, FrameOrigin, PrerollFrame, VecDeque, WAKE_LOOKBACK_FRAMES};
use crate::channel_comparison::Totals;
use crate::dsp::FRAME_SAMPLES;
use crate::paired::Position;
use zeroize::Zeroizing;

#[cfg(test)]
mod fixture;
#[cfg(test)]
pub(crate) use fixture::ResetFixture;

const FRAMES: usize = 25;
const BYTES: usize = FRAME_SAMPLES * 2;
const _: () = assert!(WAKE_LOOKBACK_FRAMES + 1 == FRAMES);

#[derive(Clone, Copy)]
pub(crate) struct LiveWindow<'a> {
    prior: &'a VecDeque<PrerollFrame>,
    current: &'a [f32; FRAME_SAMPLES],
    end: FrameOrigin,
}

impl<'a> LiveWindow<'a> {
    pub(super) fn at(
        prior: &'a VecDeque<PrerollFrame>,
        current: &'a [f32; FRAME_SAMPLES],
        origin: Option<FrameOrigin>,
    ) -> Option<Self> {
        let end = origin?;
        end.channels?;
        (prior.len() == FRAMES - 1).then_some(Self {
            prior,
            current,
            end,
        })
    }

    /// Called once, synchronously, only when HF18 has a worker slot and a
    /// current grant for a homogeneous window with complete live evidence.
    pub(crate) fn encode(
        self,
        expected: Totals,
        position: Position,
        opened: AmbientStamp,
        since: u64,
    ) -> Option<Zeroizing<Vec<u8>>> {
        if self.end.index != position.number
            || self.end.bound.at != position.bound.at
            || self.end.bound.unix_ms != position.bound.unix_ms
            || self.end.bound.source_bound_ms != position.bound.source_bound_ms
        {
            return None;
        }
        let mut index = position.number.checked_sub(FRAMES as u64)?;
        let mut previous: Option<AmbientStamp> = None;
        let mut actual = Totals::default();
        let mut encoded = Zeroizing::new(Vec::new());
        encoded.try_reserve_exact(FRAMES * BYTES).ok()?;
        encoded.resize(FRAMES * BYTES, 0);
        let sequence = self
            .prior
            .iter()
            .map(|(pcm, _, stamp)| (pcm, *stamp))
            .chain(std::iter::once((self.current, Some(self.end))));
        for ((pcm, stamp), out) in sequence.zip(encoded.as_chunks_mut::<BYTES>().0.iter_mut()) {
            let current = stamp?;
            let bound = current.bound;
            index = index.checked_add(1)?;
            // Reapply the original grant fence even if a renewal arrived
            // between the start of the pre-roll and this observation.
            if current.index != index
                || bound.at <= opened.at
                || bound.source_bound_ms <= opened.unix_ms.max(since)
                || bound.source_bound_ms > bound.unix_ms
                || !bound.same_clock(opened)
                || previous.is_some_and(|last| !bound.accepts(last))
            {
                return None;
            }
            previous = Some(bound);
            let channels = current.channels?;
            actual = actual.append(channels, FRAME_SAMPLES)?;
            channels.copy_active(pcm, out)?;
        }
        (index == position.number && actual.same_reset_span(expected)).then_some(encoded)
    }
}
