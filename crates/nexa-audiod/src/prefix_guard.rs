//! A quoted wake in continuous speech can look like a perfect direct order
//! once its introduction falls off the front of the ASR crop. Remember only
//! short-lived activity bits, never send the omitted audio to the recognizer.

const GAP: usize = 8; // 640 ms, same quiet boundary as connected speech.
const MIN_VOICE: usize = 3;
const MIN_AUDIBLE: usize = 2;
const LOOK_BEHIND: usize = GAP + MIN_VOICE;
const MAX_PREFIX: usize = crate::runtime::WAKE_LOOKBACK_FRAMES;
const _: () = assert!(MAX_PREFIX + LOOK_BEHIND < u64::BITS as usize);
const MASK: u64 = (1 << (MAX_PREFIX + LOOK_BEHIND)) - 1;

#[derive(Debug, Default)]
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
        let history = kept..kept + LOOK_BEHIND;
        let tail = history.clone().take_while(|n| !voiced(n)).count();
        if head + tail >= GAP {
            return false;
        }
        let prior = history.skip(tail).take_while(voiced);
        prior.clone().count() >= MIN_VOICE
            && prior.filter(|n| (self.audible >> n) & 1 != 0).count() >= MIN_AUDIBLE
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
        assert!(!trace("####........########").clipped_speech(8));
        // The quiet boundary can straddle the cut.
        assert!(!trace("####........########").clipped_speech(12));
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
