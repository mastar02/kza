use super::*;
use crate::command_tail::CommandTails;

mod pulse;
mod screen;

const CROSS: u64 = 39;
const DETECTION: u64 = 47;

struct Tick {
    primary: f32,
    bank: Option<f32>,
    probe: Option<f32>,
    available: bool,
    voice: bool,
    level: Option<f32>,
    blank: bool,
    lost: bool,
    revoked: bool,
    rival: bool,
}

impl Tick {
    fn at(i: u64) -> Self {
        Self {
            primary: 0.01,
            bank: Some(0.01),
            probe: Some(match i {
                CROSS => PROBE_MIN,
                45 => 0.97,
                94 => 1.,
                _ => 0.04,
            }),
            available: true,
            voice: (29..=53).contains(&i),
            level: None,
            blank: false,
            lost: false,
            revoked: false,
            rival: false,
        }
    }
}

struct Result {
    at: u64,
    rec: Recording,
    probe: Probe,
}

fn simulate(count: u64, edit: impl FnMut(u64, &mut Tick)) -> Option<Result> {
    let (probe, out, _) = simulate_until(count, edit);
    out.map(|(at, rec)| Result { at, rec, probe })
}

fn simulate_until(
    count: u64,
    edit: impl FnMut(u64, &mut Tick),
) -> (Probe, Option<(u64, Recording)>, AmbientStamp) {
    simulate_probe(Probe::default(), false, count, edit)
}

fn simulate_probe(
    mut probe: Probe,
    enqueue: bool,
    count: u64,
    mut edit: impl FnMut(u64, &mut Tick),
) -> (Probe, Option<(u64, Recording)>, AmbientStamp) {
    let mut history = VecDeque::new();
    let mut prefix = PrefixGuard::default();
    let arbiter = WakeArbiter::default();
    let guard = AmbientGuard::default();
    let registry = CommandTails::default();
    let (_closed, closed) = watch::channel(false);
    let (_stop, stop) = watch::channel(false);
    let tails = registry.open("lab", 1, closed, stop);
    let base = AmbientStamp::now();
    let mut out = None;
    for i in 0..count {
        let mut t = Tick::at(i);
        edit(i, &mut t);
        let ms = i * 80;
        let observed = AmbientStamp {
            at: base.at + Duration::from_millis(ms),
            unix_ms: base.unix_ms + ms,
            source_bound_ms: base.unix_ms + ms,
        };
        let origin = (!t.lost).then_some(FrameOrigin {
            index: i + 1,
            bound: observed,
            channels: None,
        });
        let rms = if t.blank {
            0.
        } else if let Some(level) = t.level {
            level
        } else if t.voice {
            0.04
        } else {
            0.0003
        };
        let speech = if t.voice { 0.9 } else { 0.01 };
        let samples = [rms; FRAME_SAMPLES];
        if t.revoked {
            tails.gap();
        }
        if t.rival {
            drop(arbiter.begin("other", observed.at, 0.8, 0.04));
        }
        tails.frame(speech, rms, !t.available);
        if let Some(rec) = probe.step(Frame {
            available: t.available,
            room_id: "escritorio",
            primary: t.primary,
            bank_pending: false,
            score: t.probe,
            bank: t.bank,
            samples: &samples,
            speech,
            rms,
            floor: 0.002,
            history: &history,
            prefix,
            origin,
            observed,
            time: observed.at.into(),
            arbiter: &arbiter,
            guard: &guard,
            tails: &tails,
        }) {
            assert!(tails.lab_quiet(rec.id));
            if enqueue {
                probe.enqueued(i + 1);
            }
            assert!(
                out.replace((i, rec)).is_none(),
                "second supplemental submission"
            );
        }
        if history.len() == WAKE_LOOKBACK_FRAMES {
            history.pop_front();
        }
        history.push_back((samples, t.voice, origin));
        prefix.push(t.voice, rms);
    }
    (probe, out, base)
}

fn baseline() -> Result {
    simulate(110, |_, _| {}).expect("one independent candidate")
}

#[test]
fn one_anchored_secondary_keeps_first_peak_and_excludes_the_entire_tail() {
    let Result { at, rec, probe } = baseline();
    let (_, last) = rec.sample_span.unwrap();
    let start = DETECTION - WAKE_LOOKBACK_FRAMES as u64;
    assert_eq!(rec.kind, UtteranceKind::MultiRateWake);
    assert_eq!(rec.score, 0.97);
    assert!(!rec.leading_speech_cut && !rec.uncontested_wake);
    assert_eq!(at + 1, last.index + u64::from(FRAMES));
    assert_eq!(
        rec.samples.len(),
        (last.index - start) as usize * FRAME_SAMPLES
    );
    assert_eq!(
        rec.samples.iter().position(|&s| s > 0.02),
        Some((29 - start) as usize * FRAME_SAMPLES)
    );
    assert!(rec.quiet_proof.unwrap().current());
    let permit = rec.lab_permit.unwrap();
    assert!(permit.upgrade().is_some());
    drop(probe);
    assert!(permit.upgrade().is_none());
    assert!(simulate(at, |_, _| {}).is_none(), "EOF one frame short");
}

#[test]
fn ordinary_crossing_or_loss_at_any_position_up_to_the_last_frame_owns_the_stream() {
    let at = baseline().at;
    for hit in 0..=at {
        for rule in 0..4 {
            let got = simulate(110, |i, t| {
                if i == hit {
                    match rule {
                        0 => t.bank = Some(0.55),
                        1 => t.available = false,
                        2 => t.lost = true,
                        _ => t.probe = None,
                    }
                }
            });
            assert!(got.is_none(), "failure at {hit}, rule {rule}");
        }
    }
    let late = simulate(at + 2, |i, t| {
        if i == at + 1 {
            t.bank = Some(0.9);
        }
    })
    .unwrap();
    assert_eq!(late.at, at);
    assert!(
        late.rec.lab_permit.unwrap().upgrade().is_none(),
        "queued verification must be revoked"
    );
}

#[test]
fn late_speech_blanks_and_revoked_observation_beat_a_perfect_peak() {
    let at = baseline().at;
    let first = at - u64::from(FRAMES) + 1;
    for hit in first..=at {
        for rule in 0..3 {
            assert!(
                simulate(110, |i, t| match rule {
                    0 => t.blank |= i == hit,
                    1 => t.voice |= i == hit || i == hit + 1,
                    _ => t.revoked = i == hit,
                })
                .is_none(),
                "unsafe tail at {hit} rule {rule}"
            );
        }
    }
    assert!(
        simulate(110, |i, t| t.voice |= i == first).is_some(),
        "one weak clatter is not speech"
    );
}

#[test]
fn no_rearm_after_missing_voice_truncation_or_competition() {
    for rule in 0..6 {
        assert!(
            simulate(140, |i, t| match rule {
                0 if i == 3 => t.probe = Some(1.),
                1 if i == CROSS => t.bank = Some(f32::NAN),
                2 => t.rival = i == CROSS,
                3 => t.rival = i == DETECTION + 1,
                4 => t.voice |= (18..=21).contains(&i),
                5 => t.voice |= i >= 54,
                _ => (),
            })
            .is_none(),
            "accepted {rule}"
        );
    }
}
