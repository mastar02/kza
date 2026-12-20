//! RT55. Only the exact pair requested by this private comparison can
//! contribute eight surface codes. No spelling, scores or interpretation.
#[cfg(test)]
mod tests;

use super::{Literal, Segment, SpanishPairRecipe, TranscribeResponse, Zeroizing};
use crate::pipeline::review::archive::Source;
use nexa_proto::v1::UtteranceKind;

const SAMPLES: std::ops::RangeInclusive<u32> = 5120..=64_000;

pub(super) fn recipe(row: &Segment, samples: u32) -> SpanishPairRecipe {
    use UtteranceKind::{Command, FollowUp, MultiRateWake, RecoveredCommand};
    if row.request()
        && matches!(
            row.kind,
            Source::Published(Command | FollowUp | RecoveredCommand | MultiRateWake)
        )
        && SAMPLES.contains(&samples)
    {
        SpanishPairRecipe::EsRnnt160V1
    } else {
        SpanishPairRecipe::Off
    }
}

// Same closed marks as review_spanish.Pair.valid. An empty reading uses four explicit zeroes.
// A literal action requires the initial name, no caution and a known object.
pub(super) fn valid(codes: &[u8; 8]) -> bool {
    codes.as_chunks::<4>().0.iter().all(|marks| {
        matches!(
            marks,
            [0, 0, 0, 0] | [1..=2, 0..=4, 0..=3, 0] | [2, 0, 1..=3, 1..=4]
        )
    })
}

pub(super) fn checked(
    pending: Literal,
    response: &TranscribeResponse,
) -> Option<Zeroizing<[u8; 8]>> {
    let Literal::Pending {
        samples,
        spanish: SpanishPairRecipe::EsRnnt160V1,
    } = pending
    else {
        return None;
    };
    let pair = response.wake_replay.as_ref()?.spanish_pair.as_ref()?;
    if !SAMPLES.contains(&samples)
        || pair.recipe != SpanishPairRecipe::EsRnnt160V1 as i32
        || pair.samples != Some(samples)
    {
        return None;
    }
    // Read the raw optional enums. Generated accessors default missing
    // or unrecognized values to zero, which is a legitimate observation.
    let mut codes = Zeroizing::new([0; 8]);
    for (out, marks) in codes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip([pair.plain.as_ref()?, pair.lead160.as_ref()?])
    {
        *out = [
            u8::try_from(marks.address?).ok()?,
            u8::try_from(marks.caution?).ok()?,
            u8::try_from(marks.target?).ok()?,
            u8::try_from(marks.action?).ok()?,
        ];
    }
    valid(&codes).then_some(codes)
}
