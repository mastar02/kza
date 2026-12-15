//! Match counterfactual microphone input despite closed-loop playback.
//! A tape exists only in memory, for one synthetic trial. It is never serialized.

use super::{AudioUtterance, Instant, Value, cancel::Canceller, json, playback, signal};

pub(super) struct Block {
    mic: Vec<f32>,
    previous_write: Option<Vec<f32>>,
}

pub(super) enum Route<'a> {
    Baseline(Option<&'a mut Vec<Block>>),
    Live(&'a [Block]),
    Shadow(&'a [Block]),
}

pub(super) struct Pass<'a> {
    route: Route<'a>,
    filter: Option<Canceller>,
    submitted: Vec<f32>,
    identical: bool,
    changed: usize,
    active_ns: Vec<u64>,
    total_ns: u64,
}

impl<'a> Pass<'a> {
    pub fn new(route: Route<'a>) -> Self {
        let filter = (!matches!(&route, Route::Baseline(_))).then(Canceller::new);
        Self {
            route,
            filter,
            submitted: Vec::new(),
            identical: true,
            changed: 0,
            active_ns: Vec::new(),
            total_ns: 0,
        }
    }

    pub fn frame(
        &mut self,
        n: usize,
        mix: &mut signal::Mix<'_>,
        speaker: &mut playback::Playback,
    ) -> Vec<f32> {
        let previous = speaker.previous.take();
        let (mut mic, reference) = match &mut self.route {
            Route::Baseline(tape) => {
                let mic = mix.input(n, speaker.emitted_until);
                if let Some(save) = tape {
                    save.push(Block {
                        mic: mic.clone(),
                        previous_write: previous,
                    });
                }
                return mic;
            }
            Route::Live(tape) => {
                let mic = mix.input(n, speaker.emitted_until);
                self.identical &= mic == tape[n].mic && previous == tape[n].previous_write;
                (mic, previous.as_deref())
            }
            Route::Shadow(tape) => {
                // The simulated client still observes its own interruptions.
                // The acoustic source follows the recorded baseline instead.
                let original = &tape[n];
                mix.injected.extend_from_slice(&original.mic);
                (original.mic.clone(), original.previous_write.as_deref())
            }
        };
        let filter = self.filter.as_mut().unwrap();
        let start = Instant::now();
        let active = filter.process(&mut mic, reference);
        let elapsed = start.elapsed().as_nanos() as u64;
        self.total_ns += elapsed;
        if active {
            self.active_ns.push(elapsed);
        }
        if !mix.injected.ends_with(&mic) {
            self.changed += 1;
        }
        self.submitted.extend_from_slice(&mic);
        mic
    }

    pub fn finish(
        self,
        mix: &signal::Mix<'_>,
        first: Option<&AudioUtterance>,
        mut result: Value,
    ) -> Value {
        if self.filter.is_none() {
            result["coverage"] = mix.coverage(first, &mix.injected, true);
            return result;
        }
        assert_eq!(mix.injected.len(), self.submitted.len());
        result["coverage"] = mix.coverage(first, &self.submitted, true);
        result["cancel"] = json!({
            "same_input":self.identical,
            "modified_frames":self.changed,
            "total_ns":self.total_ns,
            "active_ns":self.active_ns,
            "processed":mix.coverage(first,&self.submitted,false),
            "deviation":mix.deviation(&self.submitted),
        });
        result
    }
}
