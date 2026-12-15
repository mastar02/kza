//! A quoted wake in continuous speech can look like a perfect direct order
//! once its introduction falls off the front of the ASR crop. Remember only
//! short-lived activity bits, never send the omitted audio to the recognizer.

const GAP: usize = 8; // 640 ms, same quiet boundary as connected speech.
const MIN_VOICE: usize = 3;
const MIN_AUDIBLE: usize = 2;
const CONTIGUOUS: usize = GAP + MIN_VOICE;
// Before an isolated wake, a sentence can still be a quotation. Use the
// same 2.56 s interval as the no-speech endpoint. Across a pause insist
// on four consecutive voice decisions, at least three of them audible.
const CLAUSE_GAP: usize = 32;
const CLAUSE_VOICE: usize = 4;
const CLAUSE_AUDIBLE: u32 = 3;
const CLAUSE: u64 = (1 << CLAUSE_VOICE) - 1;
const LOOK_BEHIND: usize = CLAUSE_GAP + CLAUSE_VOICE;
const MAX_PREFIX: usize = crate::runtime::WAKE_LOOKBACK_FRAMES;
const _: () = assert!(MAX_PREFIX + LOOK_BEHIND < u64::BITS as usize);
const MASK: u64 = (1 << (MAX_PREFIX + LOOK_BEHIND)) - 1;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct PrefixGuard {
    speech: u64,
    audible: u64,
}

impl PrefixGuard {
    /// Match a delivered prefix without losing newer look-behind evidence
    /// outside the PCM ring, such as speech leading into a quoted wake.
    pub(super) fn retain_latest(&mut self, count: usize) {
        let keep = (1u64 << count.min(MAX_PREFIX + LOOK_BEHIND)) - 1;
        self.speech &= keep;
        self.audible &= keep;
    }

    pub(super) fn push(&mut self, voice: bool, rms: f32) {
        self.speech = ((self.speech << 1) | u64::from(voice)) & MASK;
        self.audible = ((self.audible << 1) | u64::from(voice && rms >= 0.002)) & MASK;
    }

    /// Count the quiet gap on BOTH sides of the crop. A single clatter or
    /// VAD hangover without two audible frames cannot veto a turn.
    pub(super) fn clipped_speech(&self, kept: usize) -> bool {
        if kept == 0 || kept > MAX_PREFIX {
            return false;
        }
        let voiced = |n: &usize| (self.speech >> n) & 1 != 0;
        let head = (0..kept).rev().take_while(|n| !voiced(n)).count();
        let history = kept..kept + CONTIGUOUS;
        let tail = history.clone().take_while(|n| !voiced(n)).count();
        let prior = history.skip(tail).take_while(voiced);
        if head + tail < GAP
            && prior.clone().count() >= MIN_VOICE
            && prior.filter(|n| (self.audible >> n) & 1 != 0).count() >= MIN_AUDIBLE
        {
            return true;
        }

        // The first syllable can straddle the cut. A stray voiced frame
        // there must not hide the earlier clause. Scan only omitted frames.
        (kept..kept + CLAUSE_GAP.saturating_sub(head)).any(|offset| {
            (self.speech >> offset) & CLAUSE == CLAUSE
                && ((self.audible >> offset) & CLAUSE).count_ones() >= CLAUSE_AUDIBLE
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(input: &str) -> PrefixGuard {
        let mut g = PrefixGuard::default();
        for b in input.bytes() {
            g.push(
                matches!(b, b'#' | b'+'),
                if b == b'#' || b == b'!' { 0.1 } else { 0.0002 },
            );
        }
        g
    }

    #[test]
    fn retiring_a_delivered_prefix_preserves_the_look_behind_of_later_speech() {
        assert_eq!(MAX_PREFIX, 24);
        let mut guard = trace(&"#".repeat(MAX_PREFIX + LOOK_BEHIND));
        guard.retain_latest(usize::MAX);
        assert!(guard.clipped_speech(MAX_PREFIX));
        guard.retain_latest(MAX_PREFIX + MIN_VOICE);
        assert!(guard.clipped_speech(MAX_PREFIX));
        guard.retain_latest(MAX_PREFIX);
        assert!(!guard.clipped_speech(MAX_PREFIX));
        assert!(guard.clipped_speech(MAX_PREFIX - MIN_VOICE));
        guard.retain_latest(0);
        assert!(!guard.clipped_speech(1));
    }

    #[test]
    fn uses_the_actual_crop_and_rejects_a_severed_quote_across_a_short_pause() {
        // Two preceding words, brief VAD tail, a pause, then the quoted wake.
        let guard = trace(".......###++...######......");
        assert!(guard.clipped_speech(15));
        assert!(!guard.clipped_speech(20));
        assert!(trace("##+......########+.....#").clipped_speech(15));
        assert!(trace("####......########").clipped_speech(8));
        // A sustained clause now vetoes even at the former 640 ms
        // boundary. A brief onset still requires a connected phrase.
        assert!(trace("####........########").clipped_speech(8));
        assert!(!trace("###........########").clipped_speech(8));
        // The quiet boundary can straddle the cut.
        assert!(trace("####........########").clipped_speech(12));
        assert!(!trace("###........########").clipped_speech(12));
    }

    #[test]
    fn a_clause_outside_the_crop_can_be_separated_from_the_name() {
        for kept in 15..=24 {
            for quiet in [8, 14, 22, 30, 31] {
                for head in [0, 6, 8] {
                    let older = format!("#####+{}", ".".repeat(quiet - head));
                    let clip = format!("{}{}", ".".repeat(head), "#".repeat(kept - head));
                    let mut guard = trace(&(older + &clip));
                    assert!(guard.clipped_speech(kept), "{kept} {quiet} {head}");
                    // Never inherit a clause already delivered in an earlier turn.
                    guard.retain_latest(kept);
                    assert!(!guard.clipped_speech(kept));
                }
            }
        }
        // A single extra frame of the wake can fall outside the crop.
        assert!(trace("#####+............########+.#######").clipped_speech(15));
    }

    #[test]
    fn a_delayed_clause_needs_sustained_audible_voice_and_expires() {
        for kept in 1..=24 {
            let clip = "#".repeat(kept);
            for prior in ["####+", "########", "+++#####+", "#######++"] {
                let older = format!("{prior}{}", ".".repeat(32));
                assert!(!trace(&(older + &clip)).clipped_speech(kept));
            }
            for prior in ["###", "##++", "#+++", "####!", "!!!!", "##!##", "#+#"] {
                let last = if prior == "####!" { 31 } else { 10 };
                let older = format!("{prior}{}", ".".repeat(last));
                assert!(!trace(&(older + &clip)).clipped_speech(kept), "{prior}");
            }
        }
        // An isolated syllable inside a kept prefix is not an omitted clause.
        let clip = ".......####........#####";
        assert!(!trace(clip).clipped_speech(clip.len()));
    }

    #[test]
    fn only_sustained_real_speech_can_veto_and_old_evidence_expires() {
        for prior in [
            "!",
            "!!!!",
            "#",
            "##",
            "#+#........",
            "+++++",
            "#+++",
            "#!#",
        ] {
            let input = format!("{prior}{}", "#".repeat(15));
            assert!(!trace(&input).clipped_speech(15), "{prior}");
        }
        for kept in 1..=24 {
            assert!(trace(&format!("###{}", "#".repeat(kept))).clipped_speech(kept));
            assert!(
                !trace(&format!("###{}{}", ".".repeat(30), "#".repeat(kept))).clipped_speech(kept)
            );
        }
        let g = trace(&"#".repeat(64));
        assert_eq!(g.speech, MASK);
        assert!(!g.clipped_speech(0));
        assert!(!g.clipped_speech(25));
        assert!(!PrefixGuard::default().clipped_speech(15));
    }
}
