//! Internal witnesses only. No file, journal, CLI or production subscriber.
use super::*;
use nexa_audiod::traits::ShadowStt;
use nexa_proto::v1::{AudioUtterance, WakeCounters};
use tracing::field::{Field, Visit};
use tracing_subscriber::layer::Context;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Clip {
    pub room: usize,
    start: usize,
    end: usize,
    sha: String,
}

impl Clip {
    fn identify(inputs: &[Input; 4], pcm: &[f32]) -> Self {
        assert!(!pcm.is_empty() && pcm.len().is_multiple_of(FRAME_SAMPLES));
        let code = (0..9).fold(0, |code, bit| code | (usize::from(pcm[bit] > 0.) << bit));
        let room = code % 4;
        let start = code / 4;
        let end = start + pcm.len() / FRAME_SAMPLES;
        assert!(end <= FRAMES);
        let expected = &inputs[room].pcm[start * FRAME_SAMPLES..end * FRAME_SAMPLES];
        assert!(
            expected
                .iter()
                .zip(pcm)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "foreign PCM"
        );
        Self {
            room,
            start,
            end,
            sha: measured::sha(pcm),
        }
    }

    pub(super) fn row(&self) -> Value {
        json!({"room":ROOMS[self.room], "start":self.start, "end":self.end, "sha256":self.sha})
    }
}

pub(super) type Calls = Arc<Mutex<Vec<Clip>>>;

pub(super) struct Verifier {
    pub calls: Calls,
    pub case: Case,
    pub inputs: Arc<[Input; 4]>,
}

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        const PAD: usize = 4 * FRAME_SAMPLES;
        assert!(samples.len() > 2 * PAD);
        let end = samples.len() - PAD;
        assert!(
            samples[..PAD]
                .iter()
                .chain(&samples[end..])
                .all(|v| v.to_bits() == 0)
        );
        let clip = Clip::identify(&self.inputs, &samples[PAD..end]);
        let accept = self.case.accepts(clip.room);
        self.calls.lock().unwrap().push(clip);
        Ok(if accept { "verified" } else { "" }.into())
    }
}

#[derive(Default)]
struct Fields {
    room: String,
    message: String,
    stage: String,
    cause: String,
    dropped: bool,
    tempo: bool,
}

impl Visit for Fields {
    fn record_bool(&mut self, field: &Field, value: bool) {
        match field.name() {
            "wake_dropped" => self.dropped = value,
            "multi_rate" => self.tempo = value,
            _ => (),
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        let target = match field.name() {
            "room_id" => &mut self.room,
            "message" => &mut self.message,
            "stage" => &mut self.stage,
            "cause" => &mut self.cause,
            _ => return,
        };
        value.clone_into(target);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if matches!(field.name(), "room_id" | "message" | "stage" | "cause") {
            self.record_str(field, &format!("{value:?}"));
        }
    }
}

struct Opening {
    room: usize,
    tempo: bool,
    frame: usize,
    at: Instant,
}

struct Loss {
    openings: usize,
    room: usize,
    stage: String,
    cause: String,
}

#[derive(Default)]
pub(super) struct Observed {
    pub frame: usize,
    opened: Vec<Opening>,
    drops: Vec<Loss>,
}

#[derive(Clone, Default)]
pub(super) struct Trace(pub Arc<Mutex<Observed>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Trace {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        if !fields.dropped && fields.message != "wake word detected" {
            return;
        }
        let room = slot(&fields.room);
        let mut state = self.0.lock().unwrap();
        let frame = state.frame;
        if fields.dropped {
            assert!(!fields.stage.is_empty() && !fields.cause.is_empty());
            let openings = state.opened.len();
            state.drops.push(Loss {
                openings,
                room,
                stage: fields.stage,
                cause: fields.cause,
            });
        } else {
            state.opened.push(Opening {
                room,
                tempo: fields.tempo,
                frame,
                at: Instant::now(),
            });
        }
    }
}

impl Observed {
    pub(super) fn row(&self, case: Case) -> Value {
        let opens = self
            .opened
            .iter()
            .map(|o| {
                let onset = case.speech(o.room).start;
                let delay = (!case.silent).then(|| (o.frame + 1 - onset) * 80);
                json!({"room":ROOMS[o.room],"tempo":o.tempo,"frame":o.frame,"signal_ms":delay})
            })
            .collect::<Vec<_>>();
        let losses = self
            .drops
            .iter()
            .map(|d| json!({"room":ROOMS[d.room],"stage":d.stage,"cause":d.cause}))
            .collect::<Vec<_>>();
        json!({"opened":opens,"drops":losses})
    }

    pub(super) fn settled(&self, room: usize, w: &WakeCounters) -> bool {
        let relevant = self.drops.iter().filter(|d| d.room == room);
        let prior = relevant
            .clone()
            .filter(|d| d.stage == "provisional")
            .count() as u64;
        let dropped = relevant.count() as u64;
        // The RPC snapshot and the tracing subscriber do not share a
        // lock. A transient skew in either direction cannot settle a room.
        if w.dropped != dropped
            || w.detected != self.opened.iter().filter(|o| o.room == room).count() as u64
        {
            return false;
        }
        // A provisional can be vetoed before selection, then a primary
        // from the very same room selected. Never credit its drop twice.
        w.detected == w.no_speech + w.incomplete + w.yielded + w.selected + prior
            && w.selected == w.published + dropped - prior
    }

    pub(super) fn withheld(&self, room: usize) -> bool {
        let count = self
            .drops
            .iter()
            .filter(|d| d.room == room && d.cause == "lab_secondary_yield")
            .count();
        assert!(count <= 1);
        count == 1
    }

    pub(super) fn check(
        &self,
        case: Case,
        arm: Arm,
        room: usize,
        calls: &[Clip],
        election: bool,
    ) -> Value {
        let enabled = case.extra(arm, room);
        let crossed = enabled.is_some_and(|s| s >= 0.55);
        let openings = self.opened.iter().filter(|o| o.room == room);
        let tempo = openings
            .clone()
            .filter(|o| o.tempo)
            .map(|o| o.frame)
            .collect::<Vec<_>>();
        let primary = openings
            .filter(|o| !o.tempo)
            .map(|o| o.frame)
            .collect::<Vec<_>>();
        assert!(primary.into_iter().eq(case.primary(room)));
        assert!(tempo.is_empty() || (crossed && !case.silent && tempo == [42]));
        // The frame-42 overlap depends on the service order. Require
        // every unopposed positive and every earlier primary as controls.
        let first = (0..4).filter_map(|r| case.primary(r)).min();
        if first != Some(42) {
            let expected = crossed && !case.silent && first.is_none_or(|f| f > 42);
            assert_eq!(
                tempo.len(),
                usize::from(expected),
                "{} {}",
                case.tag,
                ROOMS[room]
            );
        }
        let calls = calls.iter().filter(|c| c.room == room).count();
        let mut veto = false;
        for d in self.drops.iter().filter(|d| d.room == room) {
            match (d.stage.as_str(), d.cause.as_str()) {
                ("provisional", "primary_threshold_met" | "quiet_proof_invalid") => veto = true,
                ("secondary_verification", "empty_text") => assert!(!case.accepts(room)),
                ("secondary_publication", "quiet_proof_invalid") => {
                    assert!(case.accepts(room) && calls == 1 && !self.withheld(room));
                }
                ("secondary_publication", "lab_secondary_yield") => {
                    assert!(election && case.accepts(room) && !case.delayed && calls == 1);
                }
                _ => panic!("unexpected drop: {} {}", d.stage, d.cause),
            }
        }
        assert_eq!(calls, usize::from(!tempo.is_empty() && !veto));
        json!({"primary":case.primary(room),"tempo_peak":enabled,"tempo_frame":crossed.then_some(PULSE),
            "without_tempo_open":crossed && tempo.is_empty(),"verifications":calls})
    }

    // One programmed episode. A verified input must either match the
    // delivered PCM exactly or have its own, independently justified veto.
    pub(super) fn reconcile(&self, case: Case, election: bool, calls: &[Clip], sent: &[Clip]) {
        assert!(sent.len() <= 1, "duplicate secondary delivery");
        let mut expected = Vec::new();
        for clip in calls {
            if !case.accepts(clip.room) || self.withheld(clip.room) {
                continue;
            }
            let mut vetoes = self.drops.iter().filter(|d| {
                d.room == clip.room
                    && d.stage == "secondary_publication"
                    && d.cause == "quiet_proof_invalid"
            });
            let loss = vetoes.next();
            assert!(vetoes.next().is_none(), "duplicate proof veto");
            if case.delayed {
                let Some(loss) = loss else {
                    panic!("missing late primary veto");
                };
                assert!(
                    self.opened[..loss.openings].iter().any(|o| {
                        !o.tempo && o.frame >= clip.end && case.primary(o.room) == Some(o.frame)
                    }),
                    "no late primary before veto"
                );
            } else if let Some(loss) = loss {
                // In PR2 all tempo microphones open at source frame 42.
                // Check that a peer delivery is consistent with the veto.
                // Other invalidations can emit the same drop cause.
                assert!(!election, "unexpected veto during an election");
                assert!(
                    self.opened.iter().all(|o| o.tempo),
                    "unexpected primary in a secondary pair"
                );
                let [peer] = sent else {
                    panic!("proof veto without a delivery");
                };
                assert_ne!(peer.room, clip.room, "same-room proof veto");
                for c in [clip, peer] {
                    assert!(
                        self.opened[..loss.openings]
                            .iter()
                            .any(|o| { o.room == c.room && (c.start..c.end).contains(&o.frame) }),
                        "veto outside the shared opening"
                    );
                }
            } else {
                expected.push(clip);
            }
        }
        assert!(expected.into_iter().eq(sent), "unreconciled secondary PCM");
    }

    pub(super) fn publication(
        &self,
        inputs: &[Input; 4],
        case: Case,
        u: &AudioUtterance,
        received: Instant,
        election: bool,
    ) -> (Clip, Value) {
        let room = slot(&u.room_id);
        assert_eq!(u.sample_rate, 16_000);
        assert!(u.follow_up_of.is_empty());
        let secondary = match u.kind() {
            UtteranceKind::MultiRateWake => true,
            UtteranceKind::Command | UtteranceKind::RecoveredCommand => false,
            _ => panic!("unexpected publication"),
        };
        if secondary {
            assert!(case.accepts(room) && !u.ambiguous_source && !self.withheld(room));
            assert_eq!(
                u.uncontested_wake,
                !election || self.opened.iter().filter(|o| o.tempo).count() == 1
            );
            assert_eq!(u.parakeet_shadow_text, "verified");
            assert_eq!(u.wake_score, case.peak);
        } else {
            assert!(u.parakeet_shadow_text.is_empty());
            assert_eq!(u.parakeet_latency_ms, 0);
            assert_eq!(u.wake_score, PRIMARY);
        }
        let (bytes, tail) = u.pcm_f32le.as_chunks::<4>();
        assert!(tail.is_empty());
        let pcm = bytes
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>();
        let clip = Clip::identify(inputs, &pcm);
        assert_eq!(room, clip.room);
        let o = self
            .opened
            .iter()
            .find(|o| o.room == room && o.tempo == secondary)
            .unwrap();
        assert!(clip.start <= o.frame && o.frame < clip.end);
        let speech = case.speech(room);
        let complete = !case.silent && clip.start <= speech.start && clip.end >= speech.end;
        let row = json!({"clip":clip.row(),"kind":u.kind,"solo":u.uncontested_wake,
            "ambiguous":u.ambiguous_source,"cut":u.leading_speech_cut,"complete":complete,
            "listen_ms":(clip.end-o.frame-1)*80,"wall_ms":received.duration_since(o.at).as_millis()});
        (clip, row)
    }
}

#[path = "publication.rs"]
mod publication;

#[test]
#[should_panic(expected = "foreign PCM")]
fn crossed_rooms_with_equal_levels_cannot_pass_pcm_validation() {
    let inputs = grid()[11].inputs();
    let mut swapped = inputs[0].pcm[..2 * FRAME_SAMPLES].to_vec();
    swapped[FRAME_SAMPLES..].copy_from_slice(&inputs[3].pcm[FRAME_SAMPLES..2 * FRAME_SAMPLES]);
    Clip::identify(&inputs, &swapped);
}

#[test]
fn partial_evidence_waits_for_both_counters_and_observations() {
    let mut trace = Observed::default();
    let mut counters = WakeCounters {
        detected: 1,
        dropped: 1,
        ..Default::default()
    };
    assert!(!trace.settled(0, &counters));
    trace.opened.push(Opening {
        room: 0,
        tempo: true,
        frame: 42,
        at: Instant::now(),
    });
    assert!(!trace.settled(0, &counters));
    trace.drops.push(Loss {
        openings: trace.opened.len(),
        room: 0,
        stage: "provisional".into(),
        cause: "primary_threshold_met".into(),
    });
    assert!(trace.settled(0, &counters));
    counters.dropped = 0;
    assert!(!trace.settled(0, &counters));
    counters.dropped = 1;
    counters.detected = 0;
    assert!(!trace.settled(0, &counters));
    // A prior drop does not resolve a subsequent selected primary.
    counters.detected = 2;
    counters.selected = 1;
    trace.opened.push(Opening {
        room: 0,
        tempo: false,
        frame: 45,
        at: Instant::now(),
    });
    assert!(!trace.settled(0, &counters));
    counters.published = 1;
    assert!(trace.settled(0, &counters));
}
