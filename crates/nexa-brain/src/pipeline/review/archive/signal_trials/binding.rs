//! AC182. Isolate one identity field at a time, holding a valid neutral
//! reference constant. A response cannot validate a neighbor's samples.
use super::*;
use nexa_proto::v1::TrialVoice;

const FULL: u32 = 9 * 1280;
const HALF: u32 = FULL + 640;

impl TrialPower {
    pub(in crate::pipeline::review) fn assert_sibling(&self, next: &Self) {
        assert_eq!(self.id, next.id);
        assert_eq!(self.samples, next.samples);
        assert_eq!(self.attempt, next.attempt);
        assert_ne!(self.slot, next.slot);
    }
}

fn checked(samples: u32) -> (Ticket, View, TrialPower) {
    let mut ticket = Ticket {
        id: 9,
        slot: OTHER,
        attempt: 1,
        levels: None,
        pair: None,
    };
    let mut pcm = Vec::new();
    for level in [0.015625_f32, 0.125, 0.0625] {
        pcm.extend(level.to_le_bytes().repeat(3 * 1280));
    }
    pcm.extend((-1.0_f32).to_le_bytes().repeat((samples - FULL) as usize));
    let mut input = TranscribeRequest {
        sample_rate: 16_000,
        mode: SttMode::SignalTrial.into(),
        pcm_f32le: pcm.clone(),
        ..Default::default()
    };
    let mut power = None;
    assert!(ticket.prepare_measured(&mut input, &mut power));
    assert_eq!(input.pcm_f32le, pcm);
    let mut view = View::new();
    view.check = Check::Running;
    view.attempts = ticket.attempt;
    view.levels = ticket.levels;
    let levels = view.levels.as_ref().unwrap();
    assert_eq!(levels.samples, samples);
    assert_eq!(json!(levels)["rails"], samples - FULL);
    view.voice = Activity::checked(
        &TrialVoice {
            recipe: "silero80-v1".into(),
            frames: Some(9),
            voiced: Some(0),
            strong: Some(0),
            longest: Some(0),
            bounds: None,
        },
        levels,
    );
    assert!(view.voice.is_some());
    (ticket, view, power.unwrap())
}

#[test]
fn ac182_binds_powers_to_row_slot_attempt_and_both_observed_lengths() {
    for samples in [FULL, HALF] {
        let anchor = Some((samples, 4, 6));
        let (t, v, p) = checked(samples);
        assert_eq!(
            p.reduce(t, &v, anchor).unwrap().pair(),
            Some(["eight_up", "under_four"])
        );
        for axis in 0..5 {
            let (t, mut v, mut p) = checked(samples);
            match axis {
                0 => p.id += 1,
                1 => p.slot = 2,
                2 => p.attempt += 1,
                3 => p.samples -= 1,
                _ => v.levels.as_mut().unwrap().samples -= 1,
            }
            assert_eq!(p.reduce(t, &v, anchor), None, "axis {axis}");
        }
        let (t, v, p) = checked(samples);
        assert_eq!(p.reduce(t, &v, Some((samples - 1, 4, 6))), None);
    }
}

#[test]
fn sustained_neutral_prefix_survives_a_missing_tail_but_not_a_wrong_attempt() {
    for samples in [FULL, HALF] {
        for last in 7..=9 {
            let anchor = Some((samples, 4, last));
            let (t, v, p) = checked(samples);
            let measured = p.reduce(t, &v, anchor).unwrap();
            assert_eq!(measured.pair(), None);
            assert_eq!(measured.onset(), "under_eight");
            let (t, v, mut p) = checked(samples);
            p.attempt += 1;
            assert_eq!(p.reduce(t, &v, anchor), None);
            let (t, mut v, p) = checked(samples);
            v.voice = None;
            assert_eq!(p.reduce(t, &v, anchor), None);
        }
        for bounds in [
            None,
            Some((samples, 3, 9)),
            Some((samples, 7, 8)),
            Some((samples, 4, 10)),
            Some((samples - 1, 4, 9)),
        ] {
            let (t, v, p) = checked(samples);
            assert_eq!(p.reduce(t, &v, bounds), None);
        }
    }
}

#[test]
fn ac182_failed_render_clears_the_old_buffer_and_entire_measurement() {
    let (mut t, _, p) = checked(FULL);
    let live = 0.125_f32.to_le_bytes().repeat(FULL as usize);
    let other = 4096_i16.to_le_bytes().repeat(FULL as usize);
    t.pair = PairMeasurement::measure(&live, &other);
    assert!(t.levels.is_some() && t.pair.is_some());
    let mut carried = Some(p);
    let mut bad = TranscribeRequest {
        sample_rate: 16_000,
        mode: SttMode::SignalTrial.into(),
        pcm_f32le: (-0.0_f32).to_le_bytes().repeat(FULL as usize),
        ..Default::default()
    };
    assert!(!t.prepare_measured(&mut bad, &mut carried));
    assert!(
        bad.pcm_f32le.is_empty() && carried.is_none() && t.levels.is_none() && t.pair.is_none()
    );
}
