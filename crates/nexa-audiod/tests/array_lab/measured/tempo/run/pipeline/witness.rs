//! The capture loop and publication worker run on the scoped runtime.
//! Account for dropped provisionals before selection exactly once.
use super::*;
use nexa_proto::v1::WakeCounters;
use tracing::field::{Field, Visit};
use tracing_subscriber::layer::Context;

#[derive(Default)]
struct Fields {
    room: String,
    message: String,
    score: Option<u32>,
    dropped: bool,
    tempo: bool,
    stage: String,
    cause: String,
    pr6_input: String,
    pr6_reference: Option<bool>,
    pr6_relative: Option<bool>,
    pr6_allowed: Option<bool>,
}

impl Visit for Fields {
    fn record_bool(&mut self, field: &Field, value: bool) {
        match field.name() {
            "wake_dropped" => self.dropped = value,
            "multi_rate" => self.tempo = value,
            "pr6_reference" => self.pr6_reference = Some(value),
            "pr6_relative" => self.pr6_relative = Some(value),
            "pr6_allowed" => self.pr6_allowed = Some(value),
            _ => (),
        }
    }

    fn record_f64(&mut self, field: &Field, value: f64) {
        if field.name() == "score" {
            self.score = Some((value as f32).to_bits());
        }
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        let dst = match field.name() {
            "room_id" => &mut self.room,
            "message" => &mut self.message,
            "stage" => &mut self.stage,
            "cause" => &mut self.cause,
            "pr6_input" => &mut self.pr6_input,
            _ => return,
        };
        value.clone_into(dst);
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if matches!(field.name(), "room_id" | "message" | "stage" | "cause") {
            self.record_str(field, &format!("{value:?}"));
        }
    }
}

#[derive(Serialize)]
struct Open {
    frame: usize,
    tempo: bool,
    score: u32,
}

#[derive(Serialize)]
struct Loss {
    stage: String,
    cause: String,
}

#[derive(Default)]
struct Room {
    opens: Vec<Open>,
    drops: Vec<Loss>,
}

#[derive(Default)]
pub(super) struct Observations {
    pub frame: usize,
    pub(super) vetoes: Vec<Value>,
    rooms: [Room; 4],
}

#[derive(Clone, Default)]
pub(super) struct Watch(pub Arc<Mutex<Observations>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Watch {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let mut fields = Fields::default();
        event.record(&mut fields);
        if fields.message == "synthetic room veto" {
            let mut all = self.0.lock().unwrap();
            all.vetoes.push(json!({
                "room":slot(&fields.room),
                "tempo":fields.tempo,
                "input":fields.pr6_input,
                "reference":fields.pr6_reference.unwrap(),
                "relative":fields.pr6_relative.unwrap(),
                "allowed":fields.pr6_allowed.unwrap(),
            }));
            return;
        }
        if !fields.dropped && fields.message != "wake word detected" {
            return;
        }
        let mut all = self.0.lock().unwrap();
        let frame = all.frame;
        let room = &mut all.rooms[slot(&fields.room)];
        if fields.dropped {
            assert!(!fields.cause.is_empty());
            room.drops.push(Loss {
                stage: fields.stage,
                cause: fields.cause,
            });
        } else {
            room.opens.push(Open {
                frame,
                tempo: fields.tempo,
                score: fields.score.unwrap(),
            });
        }
    }
}

impl Room {
    // A trace event and an RPC snapshot are not atomic. Defer any
    // consistency assertion until the observation deadline.
    fn pending(&self, w: &WakeCounters) -> Option<(u64, u64)> {
        if w.detected != self.opens.len() as u64 || w.dropped != self.drops.len() as u64 {
            return None;
        }
        let pre = self
            .drops
            .iter()
            .filter(|d| matches!(d.stage.as_str(), "provisional" | "standby" | "arbitration"))
            .count() as u64;
        let opened = w
            .detected
            .checked_sub(w.no_speech + w.incomplete + w.yielded + w.selected + pre)?;
        let queued = w.selected.checked_sub(w.published + (w.dropped - pre))?;
        Some((opened, queued))
    }

    fn row(&self, w: &WakeCounters, motion: &Motion, enabled: bool) -> Value {
        let (pending_capture, pending_send) = self.pending(w).unwrap_or_else(|| {
            panic!(
                "witness mismatch after settling: detected={} opens={} dropped={} losses={} selected={} published={}",
                w.detected, self.opens.len(), w.dropped, self.drops.len(), w.selected, w.published
            )
        });
        assert_eq!(w.playback_blocked_frames, 0);
        assert!(w.recovered <= w.selected);
        for o in &self.opens {
            let frame = o.frame;
            if o.tempo {
                assert!(enabled && f32::from_bits(o.score) >= 0.55);
                // SecondaryWake remembers a peak for at most 10 steps.
                assert!(motion.extra[frame.saturating_sub(10)..=frame].contains(&o.score));
            } else {
                assert_eq!(o.score, motion.primary.scores[frame]);
                assert!(f32::from_bits(o.score) >= 0.40);
            }
        }
        json!({"pcm":motion.pcm_sha256,"tempo":enabled,"opens":self.opens,"drops":self.drops,
            "detected":w.detected,"no_speech":w.no_speech,"incomplete":w.incomplete,
            "yielded":w.yielded,"selected":w.selected,"recovered":w.recovered,
            "published":w.published,"dropped":w.dropped,"guard":w.guard_blocked_frames,
            "pending_capture":pending_capture,"pending_send":pending_send})
    }
}

impl Observations {
    pub(super) fn ready(&self, snapshot: &[MicrophoneRoomStatus]) -> bool {
        // The stream is held at the final marker. An open endpoint cannot
        // receive more PCM. Only selected deliveries can still progress.
        snapshot.iter().all(|m| {
            self.rooms[slot(&m.room_id)]
                .pending(m.wake.as_ref().unwrap())
                .is_some_and(|(_, queued)| queued == 0)
        })
    }

    pub(super) fn rows(
        &self,
        snapshot: &[MicrophoneRoomStatus],
        motions: [&Motion; 4],
        policy: Policy,
    ) -> [Value; 4] {
        assert_eq!(snapshot.len(), 4);
        std::array::from_fn(|room| {
            let m = snapshot.iter().find(|m| m.room_id == ROOMS[room]).unwrap();
            assert_eq!(m.frames_captured as usize, motions[room].vad.len());
            assert_eq!(m.recoveries, 0);
            self.rooms[room].row(m.wake.as_ref().unwrap(), motions[room], policy.tempo(room))
        })
    }
}

#[test]
fn a_cancelled_provisional_does_not_resolve_a_primary_or_an_open_endpoint() {
    let mut room = Room::default();
    for frame in 0..3 {
        room.opens.push(Open {
            frame,
            tempo: frame == 0,
            score: 0,
        });
    }
    let mut w = WakeCounters {
        detected: 3,
        selected: 1,
        dropped: 1,
        ..Default::default()
    };
    assert_eq!(room.pending(&w), None);
    room.drops.push(Loss {
        stage: "provisional".into(),
        cause: "primary_threshold_met".into(),
    });
    assert_eq!(room.pending(&w), Some((1, 1)));
    w.published = 1;
    assert_eq!(room.pending(&w), Some((1, 0)));
    w.yielded = 1;
    assert_eq!(room.pending(&w), Some((0, 0)));
    w.yielded = 2;
    assert_eq!(room.pending(&w), None);
}
