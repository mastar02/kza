//! Synthetic 80 ms stamps. Only the order of the two terminal calls varies.
//! The arbiter sees W0; the endpoint starts counting *after* that frame.
use super::*;
use crate::endpoint::{
    EndpointDecision::{self, Complete, IncompleteAtMax, Listening, NoSpeech},
    PostWakeEndpoint,
};

const QUIET: (f32, f32) = (0.002, 0.02);
const VOICE: (f32, f32) = (0.08, 0.94);

struct Input {
    at: Instant,
    claim: WakeClaim,
    endpoint: PostWakeEndpoint,
}

impl Input {
    fn start(
        arb: &WakeArbiter,
        room: &str,
        at: Instant,
        floor: f32,
        (rms, vad): (f32, f32),
    ) -> Self {
        let time = FrameTime::captured(at, Some(at), at);
        let endpoint = PostWakeEndpoint::new(floor).with_late_onset_allowed(vad < 0.2);
        let claim = arb.begin_with_lead(room, time, 0.80, rms, [0.; 2]);
        claim.observe_frame_at(rms, vad, endpoint.level_threshold(), Some(time));
        Self {
            at,
            claim,
            endpoint,
        }
    }

    fn stamp(&self) -> FrameTime {
        FrameTime::captured(self.at, Some(self.at), self.at)
    }

    fn step(&mut self, (rms, vad): (f32, f32), expected: EndpointDecision) {
        let tick = Duration::from_millis(80);
        self.at += tick;
        self.claim.observe_frame_at(
            rms,
            vad,
            self.endpoint.level_threshold(),
            Some(self.stamp()),
        );
        // The final 80 ms block at the cap contributes only 40 ms to the endpoint.
        let used = self.endpoint.remaining().min(tick);
        assert_eq!(
            self.endpoint
                .observe_primary(rms, Some(vad), used, true, || false),
            expected
        );
    }

    fn retire_silent(self) {
        assert!(self.endpoint.telemetry().peak_vad < 0.2);
        let end = self.stamp();
        self.claim.reject_silence_at(Some(end));
    }

    fn finish(self) -> (ArbitrationOutcome, SourceEvidence) {
        let end = self.stamp();
        // A closing RMS below the observed peak cannot raise the rank.
        let (outcome, hold, source) = self.claim.finish_capture(0.05, end, true);
        assert!(hold.is_none());
        (outcome, source)
    }
}

// Retire hall after a full NoSpeech run while living remains active.
// Its pending claim carries the veto to the next reader.
fn bridge(arb: &WakeArbiter, t: Instant, wake_vad: f32, start: u64) -> Input {
    let mut hall = Input::start(arb, "hall", t, 0.002, (0.16, wake_vad));
    for _ in 1..=start {
        hall.step(QUIET, Listening);
    }
    let mut living = Input::start(arb, "living", at(t, start * 80), 0.002, QUIET);
    for n in start + 1..=32 {
        hall.step(QUIET, if n == 32 { NoSpeech } else { Listening });
        living.step(QUIET, Listening);
    }
    hall.retire_silent();
    living
}

fn short_turn(wake_vad: f32, prior: Option<u64>) -> (ArbitrationOutcome, SourceEvidence) {
    let arb = WakeArbiter::default();
    let origin = Instant::now();
    if prior.is_some() {
        recorded(&arb, origin, "cocina", 0, 1040);
    }
    let t = at(origin, prior.unwrap_or_default());
    let mut living = bridge(&arb, t, wake_vad, 16);
    let mut desk = Input::start(&arb, "escritorio", at(t, 2640), 0.005, VOICE);
    living.step(QUIET, Listening);
    for n in 1..=15 {
        living.step(QUIET, if n == 15 { NoSpeech } else { Listening });
        desk.step(if n <= 8 { VOICE } else { QUIET }, Listening);
    }
    living.retire_silent();
    desk.step(QUIET, Complete);
    desk.finish()
}

fn ambiguous_win() -> (ArbitrationOutcome, SourceEvidence) {
    (
        ArbitrationOutcome::Won,
        SourceEvidence {
            alone: false,
            ambiguous: true,
        },
    )
}

#[test]
fn a_quiet_endpoint_cannot_certify_a_voiced_or_uncertain_trigger() {
    // The terminal VAD and all 32 later observations are identical.
    assert_eq!(short_turn(0.2_f32.next_down(), None), ambiguous_win());
    for wake_vad in [0.2, 0.49, 0.50, 0.94] {
        assert_eq!(
            short_turn(wake_vad, None),
            (lost_to("hall"), SourceEvidence::default()),
            "W0 VAD {wake_vad}"
        );
    }
}

#[test]
fn a_silent_copy_of_a_recorded_winner_cannot_lend_a_silence_certificate() {
    // The new command is far from cocina. Move only the old election
    // relative to the quiet trigger across the inclusive duplicate guard.
    assert_eq!(short_turn(0.02, Some(1520)), ambiguous_win());
    for lag in [1440, 1500] {
        assert_eq!(
            short_turn(0.02, Some(lag)),
            (lost_to("hall"), SourceEvidence::default())
        );
    }
}

fn concurrent_completion(start: u64, retire_first: bool) -> (ArbitrationOutcome, SourceEvidence) {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let mut living = bridge(&arb, t, 0.02, start);
    let mut desk = Input::start(&arb, "escritorio", at(t, 2640), 0.005, VOICE);
    // Same onset on both channels. Living has lower peak but stronger
    // sustained evidence relative to its own floor, and never falls quiet.
    let last = start + 63;
    for n in 33..=last {
        living.step(
            (0.06, 0.94),
            if n == last {
                IncompleteAtMax
            } else {
                Listening
            },
        );
        if n > 33 {
            desk.step(
                if n <= last - 8 { VOICE } else { (0.005, 0.02) },
                if n == last { Complete } else { Listening },
            );
        }
    }
    assert_eq!(living.at, at(t, last * 80));
    assert_eq!(desk.at, living.at);
    let a = living.endpoint.telemetry();
    let b = desk.endpoint.telemetry();
    assert!(a.peak_voice_rms < b.peak_voice_rms);
    assert!(a.peak_voice_rms / a.level_threshold > b.peak_voice_rms / b.level_threshold);
    if retire_first {
        living.claim.reject_endpoint();
        desk.finish()
    } else {
        let result = desk.finish();
        living.claim.reject_endpoint();
        result
    }
}

fn assert_voiced_blocker(start: u64) {
    // The reported blocker can differ. Neither serialization should turn
    // the old hall rejection into an exemption from a stronger live voice.
    assert_eq!(
        concurrent_completion(start, false),
        (lost_to("living"), SourceEvidence::default())
    );
    let (result, source) = concurrent_completion(start, true);
    assert!(
        matches!(result, ArbitrationOutcome::Yielded { .. }),
        "{result:?} {source:?}"
    );
    assert_eq!(source, SourceEvidence::default());
}

#[test]
fn retiring_a_stronger_voiced_endpoint_must_not_unlock_the_old_silence_exception() {
    assert_voiced_blocker(16); // 1360 ms between triggers, both close at 6320 ms.
}

#[test]
fn a_stronger_voiced_endpoint_outside_close_starts_still_overlaps_during_speech() {
    // Living starts at 1120 ms. The triggers are 1520 ms apart but
    // the endpoints have over three seconds in common before 6160 ms.
    assert_voiced_blocker(14);
}
