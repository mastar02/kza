//! PR2 fixtures. Each programmed score is measured against the source
//! clock even though the two real interpolators advance different cursors.
use super::*;
use nexa_audiod::wake_bank::WakeBank;

pub(super) const FRAMES: usize = 96;
pub(super) const PULSE: usize = 34;
pub(super) const PRIMARY: f32 = 0.65;
const DESK: u8 = 1;
const KITCHEN: u8 = 4;
const HALL: u8 = 8;
const PAIR: u8 = DESK | HALL;
const ALL: u8 = 15;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Arm {
    Primary,
    Desk,
    All,
}

impl Arm {
    pub(super) fn tag(self) -> &'static str {
        match self {
            Self::Primary => "primary",
            Self::Desk => "desk",
            Self::All => "all",
        }
    }

    pub(super) fn enabled(self, room: usize) -> bool {
        self == Self::All || (self == Self::Desk && room == 0)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Goal {
    Room(usize),
    Tie,
    Control,
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    pub tag: &'static str,
    pub goal: Goal,
    pub silent: bool,
    pub delayed: bool,
    pub peak: f32,
    near: u8,
    ordinary: u8,
    at: usize,
    tempo: u8,
    reject: u8,
}

pub(super) fn grid() -> [Case; 24] {
    let desk = |tag| Case {
        tag,
        goal: Goal::Room(0),
        silent: false,
        delayed: false,
        peak: 0.84,
        near: DESK,
        ordinary: 0,
        at: PULSE,
        tempo: DESK,
        reject: 0,
    };
    let hall = |tag| Case {
        goal: Goal::Room(3),
        near: HALL,
        tempo: HALL,
        ..desk(tag)
    };
    let tie = |tag| Case {
        goal: Goal::Tie,
        near: PAIR,
        tempo: PAIR,
        ..desk(tag)
    };
    let far = |tag, at| Case {
        ordinary: HALL,
        at,
        ..desk(tag)
    };
    let control = |tag| Case {
        goal: Goal::Control,
        ..desk(tag)
    };
    [
        Case {
            ordinary: DESK,
            ..desk("local_primary")
        },
        desk("local_tempo"),
        hall("remote_tempo"),
        Case {
            tempo: HALL,
            ..desk("far_only")
        },
        far("far_pending", 36),
        far("far_boundary", 42),
        far("far_open", 45),
        Case {
            delayed: true,
            ..far("far_verifying", 60)
        },
        Case {
            ordinary: DESK,
            at: 45,
            ..desk("local_open")
        },
        Case {
            tempo: PAIR,
            ..desk("pair_desk")
        },
        Case {
            tempo: PAIR,
            ..hall("pair_hall")
        },
        tie("equal_tempo"),
        Case {
            ordinary: PAIR,
            ..tie("equal_primary")
        },
        control("control_verified"),
        Case {
            reject: DESK,
            ..control("control_rejected")
        },
        Case {
            silent: true,
            ..control("silence_tempo")
        },
        Case {
            silent: true,
            ordinary: DESK,
            ..control("silence_primary")
        },
        Case {
            tempo: ALL,
            ..desk("four_tempo")
        },
        Case {
            peak: 0.55_f32.next_down(),
            ..desk("below")
        },
        Case {
            peak: 0.55,
            ..desk("exact")
        },
        Case {
            tempo: 0,
            ..desk("miss")
        },
        Case {
            ordinary: ALL,
            tempo: ALL,
            ..desk("four_primary")
        },
        Case {
            tempo: PAIR,
            reject: HALL,
            ..desk("mixed")
        },
        Case {
            tempo: HALL | KITCHEN,
            ..hall("pair_remote")
        },
    ]
}

impl Case {
    pub(super) fn primary(self, room: usize) -> Option<usize> {
        (self.ordinary & (1 << room) != 0).then_some(self.at)
    }

    pub(super) fn extra(self, arm: Arm, room: usize) -> Option<f32> {
        arm.enabled(room)
            .then_some(if self.tempo & (1 << room) == 0 {
                0.
            } else {
                self.peak
            })
    }

    pub(super) fn accepts(self, room: usize) -> bool {
        self.reject & (1 << room) == 0
    }

    pub(super) fn speech(self, room: usize) -> std::ops::Range<usize> {
        let start = if self.delayed && room == 3 { 36 } else { 24 };
        start..if self.silent { start } else { start + 25 }
    }

    pub(super) fn inputs(self) -> [Input; 4] {
        std::array::from_fn(|room| {
            let level = if self.near & (1 << room) != 0 {
                0.08
            } else {
                0.025
            };
            let mut pcm = Vec::with_capacity(FRAMES * FRAME_SAMPLES);
            let mut voiced = Vec::with_capacity(FRAMES);
            for n in 0..FRAMES {
                let speech = self.speech(room).contains(&n);
                voiced.push(speech);
                let rms = if speech { level } else { 0.001 };
                // Encode the room and frame in the first nine signs. No gain
                // advantage in equal-level tests, even in the quiet prefix.
                let code = 4 * n + room;
                for i in 0..FRAME_SAMPLES {
                    let positive = if i < 9 {
                        code & (1 << i) != 0
                    } else {
                        i % 2 == 0
                    };
                    pcm.push(if positive { rms } else { -rms });
                }
            }
            let pcm: Arc<[f32]> = pcm.into();
            let trigger = self.primary(room).unwrap_or(FRAMES);
            // Forced arm uses the proxy and trigger directly. The fixture
            // cache supplies the exact per-call PCM checks and drain fence.
            let feed = measured::Cache::new(Proxy, pulse(trigger, PRIMARY), None, std::io::sink())
                .resolve(pcm.clone());
            Input {
                pcm,
                feed: Some(feed),
                voiced,
                trigger,
                score: PRIMARY,
            }
        })
    }
}

struct Proxy;
impl VadEngine for Proxy {
    fn speech_probability(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        Ok(if frame[0].abs() > 0.006 { 1. } else { 0. })
    }
}

fn pulse(trigger: usize, score: f32) -> TimedWake {
    TimedWake {
        feed: None,
        index: 0,
        trigger,
        score,
    }
}

pub(super) struct Bank {
    bank: WakeBank<TimedWake>,
    index: usize,
    ordinary: usize,
    extra: Option<f32>,
}

impl Bank {
    pub(super) fn new(primary: TimedWake, extra: Option<f32>) -> Self {
        // At the beginning of source frame n, floor(n*r/10) complete
        // frames have already reached the corresponding model.
        let views = extra.map(|peak| {
            [
                pulse(PULSE * 11 / 10, peak * 0.5),
                pulse(PULSE * 12 / 10, peak),
            ]
        });
        Self {
            ordinary: primary.trigger,
            index: 0,
            bank: WakeBank::new(primary, views),
            extra,
        }
    }
}

impl WakeEngine for Bank {
    fn reset(&mut self) {
        assert_eq!(self.index, 0);
        self.bank.reset();
    }

    fn wake_score(&mut self, frame: &[f32]) -> Result<f32, AudioError> {
        let score = self.bank.wake_score(frame)?;
        assert_eq!(
            score,
            if self.index == self.ordinary {
                PRIMARY
            } else {
                0.
            }
        );
        let expected = self.extra.map(|v| if self.index == PULSE { v } else { 0. });
        assert_eq!(self.bank.additional_score(), expected);
        self.index += 1;
        Ok(score)
    }

    fn additional_score(&self) -> Option<f32> {
        self.bank.additional_score()
    }
}

#[test]
fn real_tempo_paths_keep_the_primary_separate_on_the_source_clock() {
    for peak in [
        None,
        Some(0.),
        Some(0.55_f32.next_down()),
        Some(0.55),
        Some(0.84),
    ] {
        let mut bank = Bank::new(pulse(45, PRIMARY), peak);
        for n in 0..FRAMES {
            let p = bank.wake_score(&[0.01; FRAME_SAMPLES]).unwrap();
            assert_eq!(p, if n == 45 { PRIMARY } else { 0. });
            assert_eq!(
                bank.additional_score(),
                peak.map(|v| if n == PULSE { v } else { 0. })
            );
        }
    }
}
