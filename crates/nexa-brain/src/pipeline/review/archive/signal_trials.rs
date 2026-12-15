//! Same-crop comparisons for verified private stereo captures. No extra
//! audio is retained. Each view is reconstructed from the original only
//! when the idle worker can run it. Never feed a result into a live turn.
use super::super::{ACTIVE_RPC, Purpose, Work};
use super::{
    Archive, Check, Cipher, Failure, Part, Sealed, Segment, channels, readable,
    signal_dsp::{self, Profile},
};
use nexa_proto::v1::{
    AudioUtterance, SttMode, TranscribeRequest, TranscribeResponse, UtteranceKind,
};
use serde_json::{Value, json};
use tokio::time::Instant;
use zeroize::Zeroizing;

const MAX_TEXT: usize = 512;
const MAX_ATTEMPTS: u8 = 3;
const MODEL: &str = "whisper-v3-turbo";
// Text bytes, three AEAD tags and room for allocator bookkeeping.
pub(super) const RESERVATION: usize = 3 * (MAX_TEXT + 16) + size_of::<Series>() + 128;

struct View {
    check: Check,
    attempts: u8,
    text: Option<Sealed>,
}

impl View {
    fn new() -> Self {
        Self {
            check: Check::Ready,
            attempts: 0,
            text: None,
        }
    }
}

pub(super) struct Series([View; 3]);

// Bind both the cryptographic domain and the presentation key to a fixed
// position. A result cannot be substituted between recipes or retries.
const PROFILES: [(Profile, Part, &str); 3] = [
    (Profile::Neutral, Part::SignalNeutral, "neutral"),
    (Profile::Peak, Part::SignalPeak, "peak"),
    (Profile::Hp100, Part::SignalHp100, "hp100"),
];

#[derive(Clone, Copy)]
pub(in crate::pipeline::review) struct Ticket {
    slot: usize,
    attempt: u8,
}

impl Ticket {
    /// Do the two DSP passes outside the consent lock. Drop the decrypted
    /// source before transferring ownership of the single result to ML.
    pub(in crate::pipeline::review) fn prepare(self, input: &mut TranscribeRequest) -> bool {
        let pcm = Zeroizing::new(std::mem::take(&mut input.pcm_f32le));
        if input.sample_rate != 16_000 || input.mode() != SttMode::SignalTrial {
            return false;
        }
        let Some(rendered) = signal_dsp::render(&pcm, PROFILES[self.slot].0) else {
            return false;
        };
        input.pcm_f32le = rendered;
        true
    }

    fn current(self, view: &View) -> bool {
        view.check == Check::Running && view.attempts == self.attempt
    }
}

impl Series {
    pub(super) fn for_request(
        u: &AudioUtterance,
        paired: Option<&channels::Paired>,
    ) -> Option<Box<Self>> {
        paired?;
        if !matches!(
            u.kind(),
            UtteranceKind::Command | UtteranceKind::MultiRateWake
        ) || u.pcm_f32le.len() > super::super::MAX_PCM_BYTES
        {
            return None;
        }
        Some(Box::new(Self(std::array::from_fn(|_| View::new()))))
    }

    pub(super) fn card(&self, cipher: &Cipher, row: &Segment) -> Value {
        let mut card = json!({});
        for (view, (_, part, label)) in self.0.iter().zip(PROFILES) {
            let text = view
                .text
                .as_ref()
                .filter(|_| view.check == Check::Done)
                .and_then(|t| cipher.open(row.index, row.room, part, t))
                .and_then(|v| std::str::from_utf8(&v).ok().map(str::to_owned));
            let status = if view.check == Check::Done && text.is_none() {
                "unavailable"
            } else {
                view.check.label()
            };
            card[label] = json!({"status":status, "text":text, "guess":null});
        }
        card
    }
}

impl Archive {
    /// Called only after the two existing review queues have had their turn.
    /// Let other clips proceed when the ML queue or live audio interrupts us.
    pub(super) fn next_signal(&mut self, now: u64, expiry: Instant) -> Option<Work> {
        let until = now.checked_add(ACTIVE_RPC.as_millis() as u64)?;
        let deadline = Instant::now() + ACTIVE_RPC;
        if expiry <= deadline {
            return None;
        }
        let (row, slot) = self
            .rows
            .iter_mut()
            .filter_map(|r| {
                if r.until <= until
                    || r.deadline <= deadline
                    || !matches!(r.check, Check::Done | Check::Failed(_))
                    || !matches!(r.comparison.check, Check::Done | Check::Failed(_))
                {
                    return None;
                }
                let views = &r.signals.as_ref()?.0;
                if views.iter().any(|v| v.check == Check::Running) {
                    return None;
                }
                let slot = views.iter().position(|v| v.check == Check::Ready)?;
                let key = (views[slot].attempts, r.index);
                Some((key, r, slot))
            })
            .min_by_key(|x| x.0)
            .map(|(_, r, i)| (r, i))?;
        let view = &mut row.signals.as_mut()?.0[slot];
        view.check = Check::Failed(Failure::Storage);
        let mut pcm = self
            .cipher
            .open(row.index, row.room, Part::Audio, &row.audio)?;
        view.attempts += 1;
        view.check = Check::Running;
        Some(Work {
            id: row.index,
            purpose: Purpose::Signal(Ticket {
                slot,
                attempt: view.attempts,
            }),
            input: TranscribeRequest {
                pcm_f32le: std::mem::take(&mut *pcm),
                sample_rate: 16_000,
                language: "es".into(),
                mode: SttMode::SignalTrial.into(),
                beam_size: 5,
                ..Default::default()
            },
        })
    }

    pub(in crate::pipeline::review) fn signal_current(&self, id: u64, t: Ticket, now: u64) -> bool {
        self.rows.iter().any(|row| {
            row.index == id
                && row.until > now.saturating_add(ACTIVE_RPC.as_millis() as u64)
                && row.deadline > Instant::now() + ACTIVE_RPC
                && row
                    .signals
                    .as_ref()
                    .is_some_and(|v| t.current(&v.0[t.slot]))
        })
    }

    pub(in crate::pipeline::review) fn finish_signal(
        &mut self,
        id: u64,
        t: Ticket,
        response: Result<&TranscribeResponse, Failure>,
    ) {
        let Some(row) = self.rows.iter_mut().find(|r| r.index == id) else {
            return;
        };
        let Some(views) = row.signals.as_mut() else {
            return;
        };
        let view = &mut views.0[t.slot];
        if !t.current(view) {
            return;
        }
        if matches!(response, Err(Failure::Interrupted | Failure::Busy)) && t.attempt < MAX_ATTEMPTS
        {
            view.check = Check::Ready;
            return;
        }
        let Some(result) = view.check.accept(response) else {
            return;
        };
        if result.model_id != MODEL
            || result.text.len() > MAX_TEXT
            || !readable(&result.text)
            || result
                .text
                .chars()
                .any(|c| c.is_control() || c == '\u{feff}')
        {
            view.check = Check::Failed(Failure::Quality);
            return;
        }
        view.text = self
            .cipher
            .seal(id, row.room, PROFILES[t.slot].1, result.text.as_bytes());
        view.check = if view.text.is_some() {
            Check::Done
        } else {
            Check::Failed(Failure::Storage)
        };
    }
}
