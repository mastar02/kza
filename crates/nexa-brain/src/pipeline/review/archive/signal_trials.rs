//! Same-crop comparisons for verified private captures. An optional
//! opposite channel remains sealed only until its neutral pass terminates.
//! Never feed a result into a live turn.
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod binding;
mod paired;
mod voice;

use voice::Activity;

use super::super::{ACTIVE_RPC, Purpose, Work};
use super::{
    Archive, Check, Cipher, Failure, Part, Sealed, Segment, channels,
    comparison::Replay,
    fingerprint, readable,
    signal_dsp::{self, Profile},
    signal_levels::{
        Levels, PairMeasurement,
        phase::{Accumulator, contrast::Measurement},
    },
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
const OTHER: usize = 1;
const VARIANT_INTERVAL: u8 = 8;
const RESPONSE_TTL: std::time::Duration = std::time::Duration::from_secs(2);
// Text bytes, three AEAD tags and room for allocator bookkeeping.
pub(super) const RESERVATION: usize = 3 * (MAX_TEXT + 16) + size_of::<Series>() + 128;

pub(super) fn other_reservation(pcm_bytes: usize) -> usize {
    pcm_bytes + 16 + MAX_TEXT + 16 + 64
}

struct View {
    check: Check,
    attempts: u8,
    text: Option<Sealed>,
    // Included in size_of::<Series>(); no new store or additional PCM.
    replay: Option<Replay>,
    levels: Option<Levels>,
    voice: Option<Activity>,
    contrast: Option<Measurement>,
}

impl View {
    fn new() -> Self {
        Self {
            check: Check::Ready,
            attempts: 0,
            text: None,
            replay: None,
            levels: None,
            voice: None,
            contrast: None,
        }
    }

    fn anchor(&self) -> Option<(u32, u8, u8)> {
        let (first, last) = self.voice.as_ref()?.anchor()?;
        Some((self.levels?.samples, first, last))
    }
}

enum Attachment {
    Disabled,
    // Occupy the slot of the released ciphertext. No extra view, PCM,
    // transcript or reservation (the eligible room alone is 32 bytes).
    Measured(PairMeasurement),
    Eligible {
        epoch: u64,
        room: [u8; 32],
    },
    Waiting {
        sent: u64,
        deadline: Instant,
    },
    Sealed {
        audio: Zeroizing<Sealed>,
        pcm_bytes: usize,
    },
}

// Bound the slot to the existing 40-byte payload plus its aligned tag.
const _: () = assert!(size_of::<Attachment>() <= 48);

impl Attachment {
    fn release(&mut self, used: &mut usize, bytes: &mut usize, keep_text: bool) {
        if let Self::Sealed { pcm_bytes, .. } = self {
            let refund = if keep_text {
                *pcm_bytes + 16
            } else {
                other_reservation(*pcm_bytes)
            };
            *used -= refund;
            *bytes -= refund;
            *self = Self::Disabled;
        }
    }
}

#[test]
fn other_channel_monotonic_delivery_deadline_expires_even_with_a_frozen_clock() {
    let mut series = Series {
        other: Attachment::Waiting {
            sent: 100,
            deadline: Instant::now(),
        },
        views: std::array::from_fn(|_| None),
    };
    assert!(series.consume_request(100).is_none());
    assert!(matches!(series.other, Attachment::Disabled));
}

pub(super) struct Series {
    views: [Option<View>; 4],
    other: Attachment,
}

// AC6 reuses space in the per-view signal measurements. Bound the complete
// private series including all four optional views to its pre-AC6 budget.
const _: () = {
    assert!(size_of::<View>() <= 120);
    assert!(size_of::<Option<View>>() <= 120);
    assert!(size_of::<Series>() <= 528);
    assert!(RESERVATION <= 2240);
};

// Bind both the cryptographic domain and the presentation key to a fixed
// position. A result cannot be substituted between recipes or retries.
const PROFILES: [(Profile, Part, &str); 4] = [
    (Profile::Neutral, Part::SignalNeutral, "neutral"),
    (Profile::Neutral, Part::OtherNeutral, "other_neutral"),
    (Profile::Peak, Part::SignalPeak, "peak"),
    (Profile::Hp100, Part::SignalHp100, "hp100"),
];

#[derive(Clone, Copy)]
pub(in crate::pipeline::review) struct Ticket {
    id: u64,
    slot: usize,
    attempt: u8,
    levels: Option<Levels>,
    pair: Option<PairMeasurement>,
}

/// One attempt in the private worker. Neither a copyable ticket nor an
/// archive row owns the underlying energy sequence.
pub(in crate::pipeline::review) struct TrialPower {
    id: u64,
    slot: usize,
    attempt: u8,
    samples: u32,
    frames: Accumulator,
}

impl TrialPower {
    fn reduce(self, t: Ticket, view: &View, neutral: Option<(u32, u8, u8)>) -> Option<Measurement> {
        if (self.id, self.slot, self.attempt) != (t.id, t.slot, t.attempt) {
            return None;
        }
        // Check each rendering on its own reply, but never move the
        // reference interval when a filter changes the VAD result.
        view.voice.as_ref()?;
        let (samples, first, last) = if t.slot == 0 {
            view.anchor()?
        } else {
            neutral?
        };
        if self.samples != samples || view.levels?.samples != samples {
            return None;
        }
        Measurement::from_phases(self.frames.finish(first, last)?)
    }
}

fn replay(r: &TranscribeResponse, duration: u32) -> Option<Replay> {
    if r.model_id != MODEL || !super::super::valid_comparison(r) {
        return None;
    }
    Replay::checked(r.wake_replay.as_ref()?, duration)
}

// Trial-specific structural errors are RC1 8 even when a score also fails.
// Whisper supplies its model even with zero segments. Only an in-bounds
// blank from that model may reach Check::accept as an empty transcription.
fn trial_text(r: &TranscribeResponse) -> Result<&TranscribeResponse, Failure> {
    if r.model_id != MODEL
        || r.text.len() > MAX_TEXT
        || (readable(&r.text) && r.text.chars().any(|c| c.is_control() || c == '\u{feff}'))
    {
        return Err(Failure::Quality);
    }
    Ok(r)
}

impl Ticket {
    #[cfg(test)]
    pub(in crate::pipeline::review) fn prepare(&mut self, input: &mut TranscribeRequest) -> bool {
        self.prepare_measured(input, &mut None)
    }

    /// Do the DSP passes outside the consent lock. Drop the decrypted
    /// source before transferring ownership of the single result to ML.
    pub(in crate::pipeline::review) fn prepare_measured(
        &mut self,
        input: &mut TranscribeRequest,
        power: &mut Option<TrialPower>,
    ) -> bool {
        *power = None;
        self.levels = None;
        self.pair = None;
        let pcm = Zeroizing::new(std::mem::take(&mut input.pcm_f32le));
        if input.sample_rate != 16_000 || input.mode() != SttMode::SignalTrial {
            return false;
        }
        let Some(rendered) = signal_dsp::render(&pcm, PROFILES[self.slot].0) else {
            return false;
        };
        // Measure after filtering and before the model sees the signal.
        // A missing observation never changes the submitted samples.
        if let Some((levels, frames)) = Levels::measured_trial(&rendered) {
            self.levels = Some(levels);
            *power = frames.map(|frames| TrialPower {
                id: self.id,
                slot: self.slot,
                attempt: self.attempt,
                samples: levels.samples,
                frames,
            });
        }
        input.pcm_f32le = rendered;
        true
    }

    fn current(self, id: u64, view: &View) -> bool {
        self.id == id && view.check == Check::Running && view.attempts == self.attempt
    }
}

impl Series {
    // Count the three assigned profiles and, only after attachment, the
    // opposite channel. An offer alone does not create a review job.
    pub(super) fn assigned_checks(&self) -> impl Iterator<Item = Check> {
        self.views.iter().flatten().map(|v| v.check)
    }

    // Only for the expiry of an unrelated conversation. A rejected text
    // needs its own replay, validated against the trial model and duration.
    // An ordinary success keeps its existing semantics without optional data.
    pub(super) fn settled_trials(&self) -> bool {
        self.views
            .iter()
            .flatten()
            .all(|v| v.check == Check::Done || (v.replay.is_some() && v.check.settled_text()))
    }

    // A missing view alone could still have an offer in flight. Reject
    // impossible origins even before an opposite-channel read completes.
    pub(super) fn live_only(&self) -> bool {
        matches!(self.other, Attachment::Disabled) && self.views[OTHER].is_none()
    }

    #[cfg(test)]
    pub(super) fn rw9_terminal(&self) -> bool {
        // A missing partner can still be eligible or in flight. Treat it as
        // a veto even if the response is unlikely ever to arrive.
        matches!(self.other, Attachment::Disabled | Attachment::Measured(_))
            && self
                .views
                .iter()
                .flatten()
                .all(|v| matches!(v.check, Check::Done | Check::Failed(_)))
    }

    // RW29 may retain an unissued offer only once the row leaves the
    // active archive forever. A response in flight is never eligible.
    #[cfg(test)]
    pub(super) fn rw29_complete(&self) -> Option<bool> {
        let unissued = match self.other {
            Attachment::Waiting { .. } | Attachment::Sealed { .. } => return None,
            Attachment::Eligible { .. } if self.views[OTHER].is_none() => true,
            Attachment::Disabled | Attachment::Measured(_) if self.views[OTHER].is_some() => false,
            _ => return None,
        };
        self.views
            .iter()
            .enumerate()
            .all(|(i, view)| match view {
                None => i == OTHER,
                Some(view) => view.check == Check::Done && view.text.is_some(),
            })
            .then_some(unissued)
    }

    #[cfg(test)]
    pub(super) fn rw29_verified(&self, cipher: &Cipher, row: &Segment) -> bool {
        self.views.iter().zip(PROFILES).all(|(view, (_, part, _))| {
            view.as_ref().is_none_or(|view| {
                view.text
                    .as_ref()
                    .and_then(|t| cipher.open(row.index, row.room, part, t))
                    .is_some_and(|v| v.as_slice() == b"ensayo")
            })
        })
    }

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
        // The first running capture epoch can be zero. Bind its value
        // exactly, just like any later epoch.
        let other = if u.kind() == UtteranceKind::Command
            && !u.room_id.trim().is_empty()
            && !u.utterance_id.trim().is_empty()
            && !u.leading_speech_cut
            && !u.continues_segment
            && u.follow_up_of.is_empty()
        {
            Attachment::Eligible {
                epoch: u.capture_epoch,
                room: fingerprint(&u.room_id),
            }
        } else {
            Attachment::Disabled
        };
        Some(Self::new(other))
    }

    pub(super) fn for_turn(row: &Segment) -> Option<Box<Self>> {
        let pair = row.channels.as_ref()?;
        if !matches!(
            (row.kind, row.origin),
            (
                super::Source::Published(UtteranceKind::RecoveredCommand),
                "recovered"
            ) | (
                super::Source::Published(UtteranceKind::FollowUp),
                "follow_up"
            )
        ) || !(80..=6960).contains(&row.duration_ms)
            || !row.duration_ms.is_multiple_of(80)
            || pair.samples() != row.duration_ms * 16
        {
            return None;
        }
        Some(Self::new(Attachment::Disabled))
    }

    pub(super) fn for_conversation(u: &AudioUtterance, row: &Segment) -> Option<Box<Self>> {
        row.channels.as_ref()?;
        // first_read never replaces a conversation's sealed text. Share
        // only the unused part of its original allocation, so an optional
        // series cannot affect admission or evict another clip.
        let heard = row.heard.as_ref()?.reserved_bytes();
        if heard.checked_add(RESERVATION)? > super::MAX_TEXT
            || row.kind != super::Source::Published(UtteranceKind::Ambient)
            || row.origin != "ambient"
            || row.session.is_none()
            || row.interrupted
            || row.continuation
            || !(800..=6960).contains(&row.duration_ms)
            || !row.duration_ms.is_multiple_of(80)
            || u.continues_segment
            || u.leading_speech_cut
            || !u.follow_up_of.is_empty()
            || u.ambiguous_source
            || u.uncontested_wake
        {
            return None;
        }
        Some(Self::new(Attachment::Disabled))
    }

    pub(super) fn for_incomplete() -> Box<Self> {
        Self::new(Attachment::Disabled)
    }

    fn new(other: Attachment) -> Box<Self> {
        Box::new(Self {
            views: std::array::from_fn(|i| (i != OTHER).then(View::new)),
            other,
        })
    }

    pub(super) fn request_other(&mut self, u: &AudioUtterance, now: u64) -> Option<()> {
        if !matches!(&self.other, Attachment::Eligible { epoch, room }
            if *epoch == u.capture_epoch && *room == fingerprint(&u.room_id))
        {
            return None;
        }
        self.other = Attachment::Waiting {
            sent: now,
            deadline: Instant::now() + RESPONSE_TTL,
        };
        Some(())
    }

    pub(super) fn consume_request(&mut self, now: u64) -> Option<Instant> {
        let Attachment::Waiting { sent, deadline } = self.other else {
            return None;
        };
        self.other = Attachment::Disabled;
        (now.checked_sub(sent)? < RESPONSE_TTL.as_millis() as u64 && Instant::now() < deadline)
            .then_some(deadline)
    }

    pub(super) fn attach_other(&mut self, audio: Zeroizing<Sealed>, pcm_bytes: usize) {
        self.other = Attachment::Sealed { audio, pcm_bytes };
        self.views[OTHER] = Some(View::new());
    }

    fn pair_measurement(&self, row: &Segment) -> Option<&PairMeasurement> {
        let Attachment::Measured(measurement) = &self.other else {
            return None;
        };
        self.both_measured(paired::samples(row)?)
            .then_some(measurement)
    }

    pub(super) fn card(&self, cipher: &Cipher, row: &Segment, detail: super::Detail) -> Value {
        let quality_reasons = detail != super::Detail::Basic;
        let mut card = json!({});
        for (view, (_, part, label)) in self.views.iter().zip(PROFILES) {
            let Some(view) = view else { continue };
            let text = view
                .text
                .as_ref()
                .filter(|_| view.check == Check::Done)
                .and_then(|t| cipher.open(row.index, row.room, part, t))
                .and_then(|v| std::str::from_utf8(&v).ok().map(str::to_owned));
            // Failure to open a sealed result affects only this projection.
            let check = if view.check == Check::Done && text.is_none() {
                Check::Failed(Failure::Storage)
            } else {
                view.check
            };
            card[label] = json!({"status":check.label(), "text":text, "guess":null});
            if let Check::Failed(cause) = check {
                cause.project(&mut card[label], "failure", "quality", quality_reasons);
            }
            if let Some(replay) = &view.replay {
                card[label]["replay"] = json!(replay);
                if let Some(levels) = &view.levels {
                    card[label]["levels"] = json!(levels);
                    if detail >= super::Detail::SignalBands
                        && let Some(bands) = levels.bands
                    {
                        card[label]["levels"]["bands"] = json!(bands);
                    }
                    if detail >= super::Detail::TrialVoice
                        && let Some(voice) = &view.voice
                    {
                        card[label]["trial_voice"] =
                            voice.card(detail >= super::Detail::VoiceBounds);
                    }
                }
            }
        }
        if let Some(measurement) = self.pair_measurement(row) {
            // PW1 always describes the full pair. Only the opt-in contrast
            // uses a common interior and sums the two overlapping phases.
            let (windows, timing) = measurement.parts();
            let other = &mut card[PROFILES[OTHER].2];
            other["paired_windows"] = json!(windows);
            if detail >= super::Detail::ChannelTiming {
                other["channel_timing"] = json!(timing);
            }
        }
        card
    }
}

// Only the stored attempt state and the presence of its measurements. This
// projection deliberately has no cipher, transcript or preview dependency.
#[derive(Clone, Copy, serde::Serialize)]
pub(super) struct Coverage {
    trial_state: &'static str,
    trial_signal: &'static str,
    trial_margin: &'static str,
}

const ABSENT: Coverage = Coverage {
    trial_state: "absent",
    trial_signal: "none",
    trial_margin: "unknown",
};

pub(super) fn acoustic_coverage(row: &Segment) -> Option<([Coverage; 4], bool)> {
    let Some(series) = row.signals.as_deref() else {
        return Some(([ABSENT; 4], false));
    };
    if (row.channels.is_none() && !row.incomplete())
        || (series.views[OTHER].is_some()
            && row.kind != super::Source::Published(UtteranceKind::Command))
    {
        return None;
    }
    let mut coverage = [ABSENT; 4];
    for (slot, view) in series.views.iter().enumerate() {
        if slot == OTHER && view.is_none() {
            continue;
        }
        let view = view.as_ref()?;
        let (trial_signal, trial_margin) = match (&view.replay, &view.levels, &view.voice) {
            (None, None, None) => ("none", "unknown"),
            _ if matches!(view.check, Check::Ready | Check::Running) => return None,
            (Some(_), None, None) => ("detector", "unknown"),
            (Some(_), Some(levels), voice) => (
                voice.as_ref().map_or("levels", Activity::trial_signal),
                levels.trial_margin(),
            ),
            _ => return None,
        };
        coverage[slot] = Coverage {
            trial_state: view.check.label(),
            trial_signal,
            trial_margin,
        };
    }
    Some((coverage, series.pair_measurement(row).is_some()))
}

// Read only the two categories per view. Never open audio, text, paired
// observations or the full signal card to prepare this page.
pub(super) fn phase_contrast(row: &Segment) -> [Option<[&'static str; 2]>; 4] {
    std::array::from_fn(|slot| {
        let view = row.signals.as_ref()?.views[slot].as_ref()?;
        view.contrast?.pair()
    })
}

/// The same neutral reference, including when the recording ends during
/// speech. No inference about the noise after that speech is possible.
pub(super) fn onset_contrast(row: &Segment) -> [Option<&'static str>; 4] {
    std::array::from_fn(|slot| {
        let view = row.signals.as_ref()?.views[slot].as_ref()?;
        Some(view.contrast?.onset())
    })
}

/// Valid only during one scheduling decision with the archive locked.
pub(super) struct SignalSlot {
    row: usize,
    slot: usize,
    waiting_ambient: bool,
    pub(super) first_retry: bool,
}

impl Archive {
    // Fault injection in the serial worker tests follows the actual slot,
    // never a presumed RPC order. These labels stay inside the test.
    #[cfg(test)]
    pub(in crate::pipeline::review) fn running_synthetic_trial(&self) -> (u64, &'static str) {
        let mut running = self.rows.iter().flat_map(|row| {
            row.signals
                .iter()
                .flat_map(|s| s.views.iter().zip(PROFILES))
                .filter_map(move |(view, (_, _, label))| {
                    (view.as_ref()?.check == Check::Running).then_some((row.index, label))
                })
        });
        let trial = running.next().expect("no running signal trial");
        assert!(running.next().is_none());
        trial
    }

    /// Only a row that finished its own two earlier passes may enter here.
    /// Let other clips proceed when the ML queue or live audio interrupts us.
    pub(super) fn signal_slot(&self, now: u64, expiry: Instant) -> Option<SignalSlot> {
        let clock = Instant::now();
        if expiry <= clock + ACTIVE_RPC {
            return None;
        }
        // Signal trials are visible only on private pages. Skip a row
        // already outside their margin on either clock. A different row
        // still has the ordinary RPC budget before the shared expiry.
        let margin = ACTIVE_RPC.max(super::PAGE_MARGIN);
        let until = now.checked_add(margin.as_millis() as u64)?;
        let deadline = clock + margin;
        // Keep the higher-level read/compare cadence. Within a signal
        // slot, favor requests (including incomplete captures) 3:1 over
        // conversations, with a separate original/variant rotation in
        // each class so either stream can stay busy without starvation.
        let prefer_ambient = self.order.foreground_signals >= 3;
        let prefer_original = self.order.original_signals < 3;
        let prefer_ambient_original = self.order.ambient_originals < 3;
        let mut waiting_ambient = false;
        let (row, slot, first_retry) = self
            .rows
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                if r.until <= until
                    || r.deadline <= deadline
                    || !matches!(r.check, Check::Done | Check::Failed(_))
                    || !matches!(r.comparison.check, Check::Done | Check::Failed(_))
                {
                    return None;
                }
                let views = &r.signals.as_ref()?.views;
                if views.iter().flatten().any(|v| v.check == Check::Running) {
                    return None;
                }
                let (slot, view) = views.iter().enumerate().find_map(|(slot, v)| {
                    let view = v.as_ref()?;
                    (view.check == Check::Ready).then_some((slot, view))
                })?;
                let ambient = r.session.is_some();
                waiting_ambient |= ambient;
                let original = if ambient {
                    prefer_ambient_original
                } else {
                    prefer_original
                };
                // Keep the room class and neutral/variant rotations intact.
                // One in eight foreground variant slots may advance a
                // comparison where the two tempo passes disagreed with
                // the ordinary detector. A preempted first try may compete
                // at the next reserved slot, never a second retry.
                let advance = self.order.variant_position == VARIANT_INTERVAL - 1
                    && slot != 0
                    && r.request()
                    && view.attempts <= 1
                    && views[0].as_ref().is_some_and(|v| v.check == Check::Done)
                    && r.comparison.tempo_disagreement(r.duration_ms);
                let key = (
                    ambient != prefer_ambient,
                    (slot == 0) != original,
                    !advance,
                    r.idle_position(view.attempts),
                );
                Some((key, i, slot, r.request() && view.attempts == 1))
            })
            .min_by_key(|x| x.0)
            .map(|(_, r, i, retry)| (r, i, retry))?;
        Some(SignalSlot {
            row,
            slot,
            waiting_ambient,
            first_retry,
        })
    }

    pub(super) fn next_signal(&mut self, now: u64, expiry: Instant) -> Option<Work> {
        let pick = self.signal_slot(now, expiry)?;
        self.take_signal(pick)
    }

    pub(super) fn take_signal(&mut self, pick: SignalSlot) -> Option<Work> {
        let SignalSlot {
            row: i,
            slot,
            waiting_ambient,
            ..
        } = pick;
        let row = &mut self.rows[i];
        // Charge a contested slot even if opening its single ciphertext
        // fails. No debt accumulates while only one class is ready.
        let ambient = row.session.is_some();
        self.order.foreground_signals =
            super::streak(self.order.foreground_signals, waiting_ambient && !ambient);
        if ambient {
            self.order.ambient_originals = super::streak(self.order.ambient_originals, slot == 0);
        } else if slot != 0 {
            // Charge failed opens and interruptions too. Unused turns expire.
            self.order.variant_position = (self.order.variant_position + 1) % VARIANT_INTERVAL;
        }
        row.resume_after = 0;
        let series = row.signals.as_mut()?;
        let view = series.views[slot].as_mut()?;
        view.check = Check::Failed(Failure::Storage);
        let mut pcm = if slot == OTHER {
            let Attachment::Sealed { audio, .. } = &series.other else {
                return None;
            };
            let Some(pcm) = self
                .cipher
                .open(row.index, row.room, Part::OtherAudio, audio)
                .and_then(|raw| signal_dsp::expand_s16(&raw))
            else {
                series.other.release(&mut self.used, &mut row.bytes, false);
                return None;
            };
            pcm
        } else {
            self.audio_format
                .open(&self.cipher, row.index, row.room, &row.audio)?
        };
        view.attempts += 1;
        view.check = Check::Running;
        if !ambient {
            self.order.original_signals = super::streak(self.order.original_signals, slot == 0);
        }
        Some(Work {
            id: row.index,
            purpose: Purpose::Signal(Ticket {
                id: row.index,
                slot,
                attempt: view.attempts,
                levels: None,
                pair: None,
            }),
            input: TranscribeRequest {
                pcm_f32le: std::mem::take(&mut *pcm),
                sample_rate: 16_000,
                language: "es".into(),
                mode: SttMode::SignalTrial.into(),
                include_trial_voice: true,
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
                    .and_then(|v| v.views[t.slot].as_ref())
                    .is_some_and(|view| t.current(id, view))
        })
    }

    pub(in crate::pipeline::review) fn finish_signal(
        &mut self,
        id: u64,
        t: Ticket,
        response: Result<&TranscribeResponse, Failure>,
    ) {
        self.finish_measured_signal(id, t, response, None);
    }

    pub(in crate::pipeline::review) fn finish_measured_signal(
        &mut self,
        id: u64,
        t: Ticket,
        response: Result<&TranscribeResponse, Failure>,
        power: Option<TrialPower>,
    ) {
        let Some(row) = self.rows.iter_mut().find(|r| r.index == id) else {
            return;
        };
        let samples = paired::samples(row);
        let Some(views) = row.signals.as_mut() else {
            return;
        };
        // A later slot cannot substitute its own interval for a missing
        // neutral contrast, including when the neutral attempt failed.
        let neutral = views.views[0]
            .as_ref()
            .filter(|v| v.contrast.is_some() && matches!(v.check, Check::Done | Check::Failed(_)))
            .and_then(View::anchor);
        let Some(view) = views.views[t.slot].as_mut() else {
            return;
        };
        if !t.current(id, view) {
            return;
        }
        if matches!(response, Err(Failure::Interrupted | Failure::Busy)) && t.attempt < MAX_ATTEMPTS
        {
            row.resume_after = self.count.saturating_add(1);
            view.check = Check::Ready;
            return;
        }
        // A valid acoustic measurement may outlive a rejected transcription.
        // Keep both independent, only for this accepted attempt and model.
        view.replay = response.ok().and_then(|r| replay(r, row.duration_ms));
        // Only a current, completed attempt with an authenticated source,
        // a valid detector replay and matching duration can expose levels.
        view.levels = t.levels.filter(|stats| {
            view.replay.is_some() && row.duration_ms.checked_mul(16) == Some(stats.samples)
        });
        view.voice = view.levels.as_ref().and_then(|levels| {
            let voice = response.ok()?.wake_replay.as_ref()?.trial_voice.as_ref()?;
            Activity::checked(voice, levels)
        });
        view.contrast = power.and_then(|p| p.reduce(t, view, neutral));
        if let Some(result) = view.check.accept(response.and_then(trial_text)) {
            view.text = self
                .cipher
                .seal(id, row.room, PROFILES[t.slot].1, result.text.as_bytes());
            view.check = if view.text.is_some() {
                Check::Done
            } else {
                Check::Failed(Failure::Storage)
            };
        }
        if t.slot == OTHER {
            let keep_text = view.text.is_some();
            let measured = t.pair.filter(|_| {
                matches!(views.other, Attachment::Sealed { .. })
                    && samples.is_some_and(|n| views.both_measured(n))
                    && row.deadline > Instant::now()
            });
            views
                .other
                .release(&mut self.used, &mut row.bytes, keep_text);
            if let Some(measurement) = measured {
                views.other = Attachment::Measured(measurement);
            }
        }
    }
}

#[test]
fn rw188_a_settled_sibling_cannot_vouch_for_another_trial() {
    let mut series = Series::new(Attachment::Disabled);
    for view in series.views.iter_mut().flatten() {
        view.check = Check::Done;
    }
    // Ordinary success has never required an optional replay.
    assert!(series.settled_trials());
    let valid = TranscribeResponse {
        model_id: MODEL.into(),
        wake_replay: Some(nexa_proto::v1::WakeReplay {
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.0),
            primary_frame: 1,
            probe_peak: Some(0.0),
            probe_frame: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let neutral = series.views[0].as_mut().expect("neutral");
    neutral.check = Check::Failed(Failure::Empty);
    neutral.replay = replay(&valid, 1600);
    assert!(series.settled_trials());
    for check in [
        Check::Ready,
        Check::Running,
        Check::Failed(Failure::AllFilters),
    ] {
        series.views[3].as_mut().expect("hp100").check = check;
        assert!(!series.settled_trials());
    }
    series.views[3].as_mut().expect("hp100").replay = replay(&valid, 1600);
    assert!(series.settled_trials());
    for cause in [Failure::Storage, Failure::Quality] {
        series.views[3].as_mut().expect("hp100").check = Check::Failed(cause);
        assert!(!series.settled_trials());
    }
}
