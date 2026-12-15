//! Deterministic synthetic observations, not audio or real source labels.
//! Each row is an arbitration, not an independent statistical trial.
use super::*;

const ROOMS: [&str; 4] = ["living", "hall", "escritorio", "cocina"];

#[derive(Copy, Clone, Debug)]
enum Profile {
    Clean,
    PartialVad,
    Dropped,
    Rejected,
    Rejoined,
    Narrow,
    Tie,
    Impact2,
    Impact3,
    LoudUnvoiced,
    ShortRequest,
    WrongFloor,
}

#[derive(Default)]
struct Signals {
    peak: f32,
    floor: f32,
    frames: [(f32, f32); 8],
}

impl Signals {
    fn simulated(profile: Profile, role: usize, n: usize, gain: f32) -> Self {
        // The simulated speaker is near role 0. Distances are labels of
        // this generator only. With three rooms the ratios are 15:4:1.
        let floor = gain / 64.;
        let ratio = match role {
            0 => 15.,
            1 => 4.,
            _ if role + 1 == n => 1.,
            _ => 2.,
        };
        let mut samples = Self {
            peak: floor * ratio,
            floor,
            frames: [(floor * ratio, 0.90); 8],
        };
        match profile {
            Profile::PartialVad if role + 1 == n => {
                for i in [2, 5] {
                    samples.frames[i].1 = 0.49;
                }
            }
            Profile::Rejected if role + 1 == n => {
                samples.frames.fill((0., 0.));
            }
            Profile::Narrow if role == 1 => samples.frames.fill((12. * floor, 0.90)),
            Profile::Tie if role == 1 => samples.frames.fill((15. * floor, 0.90)),
            Profile::Impact2 | Profile::Impact3 if role == 1 => {
                // A transient misclassified as speech for two or three blocks.
                let stop = if matches!(profile, Profile::Impact2) {
                    4
                } else {
                    5
                };
                samples.frames[2..stop].fill((27. * floor, 0.90));
            }
            Profile::LoudUnvoiced if role + 1 == n => {
                samples.frames.fill((27. * floor, 0.49));
            }
            Profile::ShortRequest if role == 0 => samples.frames[4..].fill((0., 0.)),
            // Deliberately wrong calibration. A distant mic can dominate
            // the normalized rank for much longer than either test window.
            Profile::WrongFloor if role == 1 => samples.floor /= 8.,
            _ => (),
        }
        samples
    }

    fn observe(&self, claim: &WakeClaim) {
        for (level, vad) in self.frames {
            claim.observe_frame(level, vad, self.floor);
        }
    }

    fn held(&self, blocks: usize) -> f32 {
        self.frames
            .windows(blocks)
            .map(|window| {
                window
                    .iter()
                    .map(|&(rms, vad)| {
                        if (0.5..=1.).contains(&vad) && rms >= self.floor {
                            rms / self.floor
                        } else {
                            0.
                        }
                    })
                    .fold(f32::INFINITY, f32::min)
            })
            .fold(0., f32::max)
    }
}

// Experimental veto only: no relabeling, no recovery and no relaxation of
// a production abstention. Compare 480 ms of the winner against each other
// room's 240 ms maximum. No access to truth, scenario, gain or start order.
fn holds_longer(signals: &[Signals], winner: usize, source: SourceEvidence) -> bool {
    if source.alone || source.ambiguous {
        return false;
    }
    let lead = signals[winner].held(6);
    signals
        .iter()
        .enumerate()
        .all(|(i, other)| i == winner || Group::clear_lead(lead, other.held(3)))
}

#[derive(Debug, Default)]
struct Counts {
    trials: usize,
    selected_correct: usize,
    missing: usize,
    ambiguous: usize,
    clear_correct: usize,
    clear_wrong: usize,
    vetoed_correct: usize,
    vetoed_wrong: usize,
}

impl Counts {
    fn run(
        &mut self,
        profile: Profile,
        start: &[usize],
        finish: &[usize],
        spacing: u64,
        gains: [f32; 4],
    ) {
        let n = start.len();
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let mut claims: [Option<WakeClaim>; 4] = std::array::from_fn(|_| None);
        let signals: Vec<_> = (0..n)
            .map(|i| Signals::simulated(profile, i, n, gains[i]))
            .collect();
        // Rotate physical labels as well as the order of activation.
        let name = |i: usize| ROOMS[(i + start[0]) % ROOMS.len()];
        let open = |i: usize, ms| {
            let claim = arb.begin(name(i), t + Duration::from_millis(ms), 0.8, signals[i].peak);
            signals[i].observe(&claim);
            claim
        };
        for (k, &i) in start.iter().enumerate() {
            claims[i] = Some(open(i, k as u64 * spacing));
        }
        match profile {
            Profile::Dropped | Profile::Rejoined => {
                drop(claims[n - 1].take());
                if matches!(profile, Profile::Rejoined) {
                    claims[n - 1] = Some(open(n - 1, 2_000));
                }
            }
            Profile::Rejected => claims[n - 1].take().unwrap().reject_silence(),
            _ => (),
        }

        let mut winners = Vec::new();
        let mut held = Vec::new();
        for (k, &i) in finish.iter().enumerate() {
            let Some(claim) = claims[i].take() else {
                continue;
            };
            let at = t + Duration::from_millis(3_200 + 160 * k as u64);
            let (verdict, reserve, source) = claim.finish_capture(0., at, true);
            assert_ne!(verdict, ArbitrationOutcome::Expired);
            if verdict == ArbitrationOutcome::Won {
                winners.push((i, source));
            }
            if let Some(reserve) = reserve {
                held.push(reserve);
            }
        }
        for pending in held {
            // No scenario has a released reserve. Never silently discard
            // an unresolved candidate or ignore a delayed second winner.
            assert!(matches!(
                pending.poll(t + Duration::from_secs(4), false),
                Some(ArbitrationOutcome::Yielded { .. })
            ));
        }
        self.trials += 1;
        assert!(
            winners.len() <= 1,
            "{profile:?} starts={start:?} ends={finish:?}"
        );
        let Some(&(winner, source)) = winners.first() else {
            self.missing += 1;
            return;
        };
        assert!(!source.alone);
        self.selected_correct += usize::from(winner == 0);
        let kept = holds_longer(&signals, winner, source);
        if source.ambiguous {
            assert!(!kept);
            self.ambiguous += 1;
        } else if winner == 0 {
            self.clear_correct += 1;
            self.vetoed_correct += usize::from(!kept);
        } else {
            self.clear_wrong += 1;
            self.vetoed_wrong += usize::from(!kept);
        }
    }
}

#[test]
fn compare_current_and_stricter_localization_across_room_orders() {
    use Profile::*;
    for profile in [
        Clean,
        PartialVad,
        Dropped,
        Rejected,
        Rejoined,
        Narrow,
        Tie,
        Impact2,
        Impact3,
        LoudUnvoiced,
        ShortRequest,
        WrongFloor,
    ] {
        for n in 2..=4 {
            let orders: Vec<_> = completion_orders()
                .into_iter()
                .filter(|o| o[n..].iter().copied().eq(n..4))
                .collect();
            let mut c = Counts::default();
            for a in &orders {
                for b in &orders {
                    for spacing in [80, 640] {
                        for gains in [[1.; 4], [0.75, 2., 1.5, 1.]] {
                            c.run(profile, &a[..n], &b[..n], spacing, gains);
                        }
                    }
                }
            }
            eprintln!("source_matrix profile={profile:?} rooms={n} {c:?}");
            assert_eq!(c.trials, 4 * orders.len().pow(2));
            assert_eq!(
                c.trials,
                c.missing + c.ambiguous + c.clear_correct + c.clear_wrong
            );
            match profile {
                Clean | Impact2 => {
                    assert_eq!(c.clear_correct, c.trials);
                    assert_eq!(c.vetoed_correct, 0);
                }
                PartialVad | Dropped | Rejected | Rejoined | Narrow | Tie => {
                    assert_eq!(c.ambiguous, c.trials);
                }
                Impact3 => assert_eq!(c.vetoed_wrong, c.trials),
                LoudUnvoiced => assert_eq!(c.missing + c.ambiguous, c.trials),
                ShortRequest => assert_eq!(c.vetoed_correct, c.trials),
                WrongFloor => {
                    assert_eq!(c.clear_wrong, c.trials);
                    assert_eq!(c.vetoed_wrong, 0);
                }
            }
        }
    }
}
