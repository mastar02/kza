//! Cross-room acoustic wake arbitration so one spoken command executes in one room.
//!
//! Every microphone remains bound 1:1 to its configured room. When multiple rooms
//! detect the same spoken wake word, each room starts capturing immediately with
//! zero added latency. Compare sustained speech above each room's noise floor
//! when all contenders have it. Keep peak RMS for incomplete evidence and
//! restricted recovery after an explicit endpoint rejection.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::dsp::{FRAME_SAMPLES, frame_duration};

mod delivery;
#[cfg(feature = "voice-lab")]
mod prefix_guard_lab;
#[cfg(feature = "voice-lab")]
mod prefix_watch;
#[cfg(feature = "voice-lab")]
mod room_veto_lab;
#[cfg(feature = "voice-lab")]
mod secondary_lab;
#[cfg(feature = "voice-lab")]
mod synthetic_rank;

const OVERLAP_WINDOW: Duration = Duration::from_millis(1_500);
const RETENTION_WINDOW: Duration = Duration::from_secs(15);
// Never wait on the normal path. A completed second microphone can only
// outlive the other endpoint for a bounded time, without stopping capture.
const RESERVE_WINDOW: Duration = Duration::from_millis(2_500);
// At most four rooms over four complete turnovers, including both
// members of replaced pairs. Lose confidence on overflow, not a veto.
const REPLACEMENT_LIMIT: usize = 16;
// Close a passive guarded witness after 800 ms of silence once speech was
// confirmed, or discard silent pulses after 2.56 s without sustained speech.
const GUARDED_END_SILENCE_FRAMES: u8 = 10;
const GUARDED_NO_SPEECH_FRAMES: u8 = 32;

/// Trigger and endpoint have two clocks. Only decision time can age an
/// election. Arrival at the PCM queue provides an additional duplicate veto.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameTime {
    epoch: u64,
    decided: Instant,
    arrived: Instant,
    prefix: Option<(Instant, Instant)>,
    measured: bool,
    prefix_cut: bool,
}

impl FrameTime {
    pub(crate) fn new(decided: Instant, arrived: Instant) -> Self {
        Self {
            epoch: 0,
            decided,
            arrived: arrived.min(decided),
            prefix: None,
            measured: arrived <= decided,
            prefix_cut: false,
        }
    }

    /// The read completion fallback can veto a duplicate but cannot
    /// establish that two independent captures were separated.
    pub(crate) fn captured(decided: Instant, arrival: Option<Instant>, fallback: Instant) -> Self {
        let mut frame = Self::new(decided, arrival.unwrap_or(fallback));
        frame.measured &= arrival.is_some();
        frame
    }

    pub(crate) fn in_epoch(mut self, epoch: u64) -> Self {
        self.epoch = epoch;
        self
    }

    /// A local veto is never additional acoustic evidence.
    pub(crate) fn with_prefix_cut(mut self, cut: bool) -> Self {
        self.prefix_cut |= cut;
        self
    }

    /// A prefix cannot shift the trigger clock or increase the live rank.
    pub(crate) fn with_preroll(mut self, voice: Option<(Instant, Instant)>) -> Self {
        self.prefix = voice.filter(|&(a, b)| a <= b && b <= self.arrived);
        self.measured &= self.prefix == voice;
        self
    }
}

impl From<Instant> for FrameTime {
    fn from(at: Instant) -> Self {
        Self::captured(at, None, at)
    }
}

#[derive(Debug, Clone, Copy)]
struct CaptureWindow {
    prefix: Option<(Instant, Instant)>,
    trigger: Instant,
    last: Instant,
}

impl CaptureWindow {
    fn overlaps(self, other: Self) -> bool {
        let earlier = self.trigger.min(other.trigger);
        let later = self.trigger.max(other.trigger);
        later.duration_since(earlier) <= OVERLAP_WINDOW || self.intersects(other)
    }

    fn intersects(self, other: Self) -> bool {
        // A detector may cross on silence after the entire order was
        // spoken. Keep the actual voiced prefix separate from the trigger.
        // A pause (or a blocked verifier) does not turn the intervening
        // time into microphone evidence against an unrelated utterance.
        let intervals = |c: Self| std::iter::once((c.trigger, c.last)).chain(c.prefix);
        intervals(self).any(|(a, b)| intervals(other).any(|(x, y)| a <= y && x <= b))
    }
}

/// Each decision excludes exactly one room. The two highest levels from
/// distinct rooms therefore suffice, including when merging open elections.
/// Keep both through a retrigger: its own old level can still veto a later
/// capture in another room, but can never veto the retrigger itself.
#[derive(Debug, Clone, Default)]
struct RoomMaxima {
    first: Option<(f32, String)>,
    second: Option<(f32, String)>,
}

impl RoomMaxima {
    fn record(&mut self, room: &str, level: f32) {
        if let Some((best, owner)) = &mut self.first
            && owner == room
        {
            *best = best.max(level);
            return;
        }
        if self.second.as_ref().is_none_or(|(v, _)| level > *v) {
            self.second = Some((level, room.to_owned()));
            if self.first.as_ref().is_none_or(|(v, _)| level > *v) {
                std::mem::swap(&mut self.first, &mut self.second);
            }
        }
    }

    fn inherit(&mut self, prior: &Self) {
        for (level, room) in prior.first.iter().chain(&prior.second) {
            self.record(room, *level);
        }
    }

    fn strongest_except(&self, room: &str) -> Option<&(f32, String)> {
        self.first
            .iter()
            .chain(&self.second)
            .find(|(_, r)| r != room)
    }
}

/// An unmeasured frame cannot prove separation from a silent veto or
/// establish observed overlap. Keep the two latest clocks, never audio.
#[derive(Debug, Clone, Copy)]
struct MeasuredRun {
    decided: Instant,
    arrived: Instant,
    // Commands cap at 5 s (63 frames). A counter failure must only
    // disable the exception, never establish a shorter time interval.
    frames: u8,
    quiet: bool,
    no_lead: bool,
}

impl MeasuredRun {
    fn observe(mut self, time: FrameTime, quiet: bool) -> Option<Self> {
        let ordered = if self.frames == 0 {
            time.arrived == self.arrived && time.decided == self.decided
        } else {
            time.arrived > self.arrived && time.decided > self.decided
        };
        if !time.measured || time.prefix.is_some() || !ordered {
            return None;
        }
        self.frames = self.frames.checked_add(1)?;
        self.decided = time.decided;
        self.arrived = time.arrived;
        self.quiet &= quiet;
        Some(self)
    }

    fn ends_at(self, end: FrameTime) -> bool {
        // The silent-veto exception still requires a clean trigger.
        self.no_lead
            && self.frames > 1
            && end.measured
            && end.prefix.is_none()
            && self.arrived == end.arrived
            && self.decided == end.decided
    }
}

/// Never discard a veto in transit: the next reader might be draining
/// earlier PCM. Only the strongest fully silent rejection may age out
/// for one decision. Keep the maximum of *all* other peaks, including
/// same-room retriggers and peaks below the two distinct room maxima.
#[derive(Debug, Default, Clone, Copy)]
struct SilentVeto {
    strongest: Option<(f32, Instant)>,
    other: f32,
    // A withdrawn microphone can have a smaller raw peak but a much
    // stronger voice relative to its own noise floor. This is a veto
    // only. It must never count as evidence of the speaker's room.
    retired_voice: f32,
}

impl SilentVeto {
    fn record(&mut self, level: f32, until: Option<Instant>) {
        if let Some(until) = until {
            match self.strongest {
                None => {
                    self.strongest = Some((level, until));
                    return;
                }
                Some((best, prior)) if level == best => {
                    self.strongest = Some((level, prior.max(until)));
                    return;
                }
                Some((best, _)) if level > best => {
                    self.other = self.other.max(best);
                    self.strongest = Some((level, until));
                    return;
                }
                _ => {}
            }
        }
        self.other = self.other.max(level);
    }

    fn inherit(&mut self, prior: Self) {
        self.other = self.other.max(prior.other);
        self.retired_voice = self.retired_voice.max(prior.retired_voice);
        if let Some((peak, until)) = prior.strongest {
            self.record(peak, Some(until));
        }
    }
}

/// A rejected direct peer can still veto an ordinary selection. Its voice
/// is never evidence for localization and is not inherited by a new claim.
#[derive(Debug, Clone)]
struct RejectedVoice {
    room: String,
    level: f32,
    wins_tie: bool,
    #[cfg(feature = "voice-lab")]
    slot_winner: Option<String>,
    nearby: bool,
    intersected: bool,
    earlier_cap: bool,
}

impl RejectedVoice {
    fn veto(&self, current: &Claim) -> Option<&str> {
        if (current.peers != 1 && !self.intersected) || current.sustained_voice <= 0. {
            return None;
        }
        if self.level != current.sustained_voice {
            return (self.level > current.sustained_voice).then_some(self.room.as_str());
        }
        // A synthetic barrier can still invalidate the matching PCM after
        // the other endpoint has gone away. Real rooms use ordinary order.
        #[cfg(feature = "voice-lab")]
        if current.identical_input() {
            return self.slot_winner.as_deref();
        }
        self.wins_tie.then_some(self.room.as_str())
    }
}

/// The two open frames can enter the ordinary rank. Complete triples
/// before the trigger may only contradict an otherwise clear attribution.
pub(crate) struct VoiceLead {
    pub(crate) open: [f32; 2],
    pub(crate) earlier: f32,
}

impl From<[f32; 2]> for VoiceLead {
    fn from(open: [f32; 2]) -> Self {
        Self { open, earlier: 0. }
    }
}

#[derive(Debug, Clone)]
struct Claim {
    #[cfg(feature = "voice-lab")]
    trial: Option<Box<synthetic_rank::Entry>>,
    id: u64,
    epoch: u64,
    room_id: String,
    started_at: Instant,
    completed_at: Option<Instant>,
    capture: CaptureWindow,
    // Direct evidence can veto a contemporary rival. A received veto
    // belongs to this candidate only and must not travel via a third one.
    prefix_cut: bool,
    rival_cut: bool,
    // Earliest direct contact still reachable by our delayed reader.
    // Only the end of our own capture can advance after a peer leaves.
    rival_cut_at: Option<Instant>,
    // Keep a witnessed winner even if it ages out during a stalled endpoint.
    captured_by: Option<String>,
    replaced: Option<Vec<OriginVoice>>,
    // A new room may replace the reserve before this blocker retires.
    // Keep only its original deadline, never a right to release the hold.
    blocker_until: Option<Instant>,
    transfers: delivery::Witnesses,
    peak_rms: f32,
    last_voice: [f32; 2],
    sustained_voice: f32,
    earlier_voice: f32,
    yielded_earlier: f32,
    // A delayed reader can reach an earlier peer's prefix after it yields.
    // None means the bound was exceeded. Never transfer these to a new claim.
    pending_earlier: Option<Vec<(Instant, f32)>>,
    source_scale: f32,
    wake_score: f32,
    won: bool,
    peers: u8,
    // Only direct observations count as evidence for localization.
    voiced_yields: u8,
    // Diagnostic counts only. Never inherited or used for ranking, veto
    // or admission, even when a previously missing room returns.
    unvoiced_yields: u8,
    observed_rejections: u8,
    yielded_voices: RoomMaxima,
    rejected_peaks: RoomMaxima,
    rejected_voice: Option<RejectedVoice>,
    silent_veto: SilentVeto,
    measured: Option<MeasuredRun>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SourceEvidence {
    pub alone: bool,
    pub ambiguous: bool,
}

enum PrefixVeto {
    Voiced,
    Overflow,
}

// Only counts and voice/tie flags leave the election for diagnostics.
// No microphone identifiers, acoustic scores or raw levels in this trace.
struct SourceTrace {
    #[cfg(feature = "voice-lab")]
    lab_veto: bool,
    peers: usize,
    voiced: usize,
    unvoiced: usize,
    rejected: usize,
    winner_voiced: bool,
    tied: bool,
    unfinished_lead: bool,
    prefix_veto: Option<PrefixVeto>,
    replaced_voice: bool,
    guarded_voice: bool,
    unstable_floor: bool,
}

impl SourceTrace {
    fn emit(self, source: SourceEvidence) {
        let accounted = self.voiced + self.unvoiced + self.rejected;
        let cause = if source.alone {
            "solo"
        } else if !source.ambiguous {
            "clear_lead"
        } else if self.replaced_voice {
            "replaced_voice"
        } else if self.guarded_voice {
            "guarded_voice"
        } else if self.unstable_floor {
            "unstable_floor"
        } else if !self.winner_voiced {
            "winner_unvoiced"
        } else if accounted != self.peers {
            // Lost, cancelled and inherited peers need not be distinguishable.
            "peer_unaccounted"
        } else if self.rejected != 0 {
            "peer_rejected"
        } else if self.unvoiced != 0 {
            "peer_unvoiced"
        } else if self.unfinished_lead {
            "unfinished_lead"
        } else if let Some(cause) = self.prefix_veto {
            match cause {
                PrefixVeto::Voiced => "voiced_prefix",
                PrefixVeto::Overflow => "prefix_overflow",
            }
        } else if self.tied {
            "voice_tie"
        } else {
            "narrow_lead"
        };
        #[cfg(feature = "voice-lab")]
        let cause = if self.lab_veto {
            "lab_room_veto"
        } else {
            cause
        };
        // A retrigger can raise the number of competing claims beyond
        // three. Four is an overflow bucket, not a fourth peer location.
        macro_rules! report {
            ($level:expr) => {
                tracing::event!(
                    $level,
                    cause,
                    peers = self.peers.min(4),
                    voiced_peers = self.voiced.min(4),
                    unvoiced_peers = self.unvoiced.min(4),
                    rejected_peers = self.rejected.min(4),
                    unaccounted_peers = self.peers.saturating_sub(accounted).min(4),
                    "wake source evidence"
                )
            };
        }
        if source.ambiguous {
            report!(tracing::Level::INFO);
        } else {
            report!(tracing::Level::DEBUG);
        }
    }
}

impl Claim {
    fn note_rival_cut(&mut self, other: &Self) {
        if !other.prefix_cut
            || other.won
            || self.epoch != other.epoch
            || self.room_id == other.room_id
        {
            return;
        }
        self.note_cut_window(other.capture, self.capture.overlaps(other.capture));
    }

    fn note_cut_window(&mut self, other: CaptureWindow, contact: bool) {
        if contact {
            self.rival_cut = true;
        } else if other.trigger > self.capture.last {
            // A detached prefix before our trigger cannot bridge the
            // unobserved time from that prefix to the other trigger.
            let contact = other
                .prefix
                .map(|(first, _)| first)
                .filter(|&first| first > self.capture.last)
                .unwrap_or(other.trigger);
            self.rival_cut_at = Some(self.rival_cut_at.map_or(contact, |p| p.min(contact)));
        }
    }

    fn cut_from(&self, other: &Self) -> bool {
        other.prefix_cut
            && !other.won
            && self.epoch == other.epoch
            && self.room_id != other.room_id
            && self.capture.overlaps(other.capture)
    }

    // Losing the open lead because a clause was omitted must not give an
    // isolated peak precedence over a measured voice. This only
    // chooses which vetoed audio to retain, never which room to authorize.
    fn measured_over_cut(&self, other: &Self) -> bool {
        self.sustained_voice > 0. && other.sustained_voice == 0. && self.cut_from(other)
    }

    fn note_earlier(&mut self, other: &Self) {
        if other.epoch == self.epoch {
            self.note_prefix(OriginVoice {
                span: other.capture,
                level: other.earlier_voice,
                direct_only: false,
            });
        }
    }

    fn note_prefix(&mut self, other: OriginVoice) {
        let level = other.level;
        if level <= self.yielded_earlier {
            return;
        }
        if other.overlaps(self.capture) {
            self.yielded_earlier = level;
            return;
        }
        // Both prefixes and the peer's final span are fixed. Only our
        // trigger-to-last interval can still grow. A prefix wholly before
        // our trigger cannot bridge the gap to the peer's trigger.
        if other.span.trigger > self.capture.last
            && let Some(pending) = &mut self.pending_earlier
        {
            let first = other
                .span
                .prefix
                .map(|(start, _)| start)
                .filter(|&start| start > self.capture.last)
                .unwrap_or(other.span.trigger);
            // Same ceiling as replaced voices, independent storage. Keep
            // each date and level together even if microphones retire out
            // of order. Overflow only removes confidence in this claim.
            if pending.len() == REPLACEMENT_LIMIT {
                self.pending_earlier = None;
            } else {
                pending.push((first, level));
            }
        }
    }

    // Release the deferred dates before we clone a closed claim, make a
    // reserve or keep a winner for deduplication.
    fn close_earlier(&mut self) {
        if let Some(pending) = &mut self.pending_earlier {
            for (first, level) in std::mem::take(pending) {
                if first <= self.capture.last {
                    self.yielded_earlier = self.yielded_earlier.max(level);
                }
            }
        }
    }

    fn source_voice(&self) -> f32 {
        self.sustained_voice * self.source_scale
    }

    fn tiebreak(&self, other: &Self, _sustained: bool) -> std::cmp::Ordering {
        self.wake_score.total_cmp(&other.wake_score).then_with(|| {
            #[cfg(feature = "voice-lab")]
            if _sustained && let Some(order) = self.same_frame_rank(other) {
                return order;
            }
            other.id.cmp(&self.id)
        })
    }

    /// Selecting one recording does not imply knowing which room to control.
    /// Compare every competing microphone, including those that yielded
    /// earlier. A dropout, unvoiced peak or missing evidence cannot make
    /// a close call appear unambiguous.
    fn source<'a>(&self, active: impl Iterator<Item = &'a Self>) -> (SourceEvidence, SourceTrace) {
        let mut voices = usize::from(self.voiced_yields);
        let mut unvoiced = usize::from(self.unvoiced_yields);
        let mut strongest = self
            .yielded_voices
            .strongest_except(&self.room_id)
            .map_or(0., |(v, _)| *v);
        for other in active {
            if other.sustained_voice > 0. {
                voices += 1;
                strongest = strongest.max(other.sustained_voice);
            } else {
                unvoiced += 1;
            }
        }
        let alone = self.peers == 0;
        let ambiguous = !alone
            && (voices != usize::from(self.peers)
                || !Group::clear_lead(self.sustained_voice, strongest));
        #[cfg(feature = "voice-lab")]
        let (alone, ambiguous) = if self.requires_uncertainty() {
            (false, true)
        } else {
            (alone, ambiguous)
        };
        let trace = SourceTrace {
            #[cfg(feature = "voice-lab")]
            lab_veto: false,
            peers: usize::from(self.peers),
            voiced: voices,
            unvoiced,
            rejected: usize::from(self.observed_rejections),
            winner_voiced: self.sustained_voice > 0.,
            tied: self.sustained_voice == strongest,
            unfinished_lead: false,
            prefix_veto: None,
            replaced_voice: false,
            guarded_voice: false,
            unstable_floor: !alone
                && !ambiguous
                && !Group::clear_lead(self.source_voice(), strongest),
        };
        (SourceEvidence { alone, ambiguous }, trace)
    }

    /// Only restrict localization *after* the winner is final. In particular
    /// this cannot satisfy the ambiguity precondition in disjoint_silence.
    /// An unfinished peer can already have two voiced frames whose lower
    /// level would remove the lead if the next frame sustained it. Until
    /// then the pair cannot rank audio, win a reserve or grant a room.
    fn publication_source<'a>(
        &self,
        active: impl Iterator<Item = &'a Self> + Clone,
    ) -> (SourceEvidence, SourceTrace) {
        let (mut source, mut trace) = self.source(active.clone());
        // Keep the ordinary election and the earlier disjoint-silence veto
        // independent of the recent floor. Only a publication can lose its
        // localization here. Never attenuate a peer to manufacture a lead.
        source.ambiguous |= trace.unstable_floor;
        let contested = !source.alone;
        if contested
            && !source.ambiguous
            && active.clone().any(|other| {
                let [first, last] = other.last_voice;
                let pending = first.min(last);
                other.completed_at.is_none()
                    && pending > other.sustained_voice
                    && !Group::clear_lead(self.source_voice(), pending)
            })
        {
            source.ambiguous = true;
            trace.unfinished_lead = true;
        }
        // The reserve lost its right to publish, not its measured voice.
        // Recheck the final span: a queued trigger may have preceded it.
        // Do this only after selection. This observation can never rank a
        // room, release a reserve or provide a missing peer for localization.
        let Some(replaced) = &self.replaced else {
            trace.replaced_voice = !source.ambiguous;
            return (
                SourceEvidence {
                    alone: false,
                    ambiguous: true,
                },
                trace,
            );
        };
        for voice in replaced {
            if voice.overlaps(self.capture) {
                source.alone = false;
                if !Group::clear_lead(self.source_voice(), voice.level) {
                    trace.replaced_voice = !source.ambiguous;
                    source.ambiguous = true;
                    break;
                }
            }
        }
        // Check this last so it cannot mask a pre-existing reason.
        // A peer may fire just after the strongest syllable. Require the
        // same advantage when both include complete pre-trigger triples.
        // Only direct contenders count. Never use these levels for ranking,
        // for a reserve or to undo any existing veto.
        // A replaced microphone can be the only direct competitor.
        if !source.alone && !source.ambiguous {
            let earlier = active
                .filter(|other| other.epoch == self.epoch && self.capture.overlaps(other.capture))
                .map(|other| other.earlier_voice)
                .fold(self.yielded_earlier, f32::max);
            let own = self.sustained_voice.max(self.earlier_voice) * self.source_scale;
            let contradicted = earlier > 0. && !Group::clear_lead(own, earlier);
            source.ambiguous = self.pending_earlier.is_none() || contradicted;
            if source.ambiguous {
                trace.prefix_veto = Some(if contradicted {
                    PrefixVeto::Voiced
                } else {
                    PrefixVeto::Overflow
                });
            }
        }
        (source, trace)
    }

    /// Peak energy is a fallback for missing speech evidence. It must not
    /// invert two measured voices because a third room has no such evidence.
    /// A prior yield remains relevant even when its blocker was rejected.
    fn voice_veto<'a>(&'a self, active: impl Iterator<Item = &'a Self>) -> Option<&'a str> {
        if self.peers < 2 {
            return None;
        }
        if let Some((level, room)) = self.yielded_voices.strongest_except(&self.room_id)
            && *level > self.sustained_voice
        {
            return Some(room);
        }
        // The direct winner cannot ignore a louder unmeasured contender.
        // A group reservation, when enabled for a test, is decided earlier.
        active
            .filter(|c| {
                self.sustained_voice > 0. && c.sustained_voice == 0. && c.peak_rms >= self.peak_rms
            })
            .max_by(|a, b| a.peak_rms.total_cmp(&b.peak_rms))
            .map(|c| c.room_id.as_str())
    }

    /// Queue stamps date the last sample. Require the whole next trigger
    /// frame beyond the capped run, even though only part of the final
    /// block may have been recorded. Count W0 separately from the cap.
    fn cap_precedes(&self, trigger: Instant) -> bool {
        let frame = frame_duration(FRAME_SAMPLES);
        let cap = crate::endpoint::MAX_CAPTURE;
        self.measured.is_some_and(|run| {
            run.no_lead
                && u128::from(run.frames) == 1 + cap.as_nanos().div_ceil(frame.as_nanos())
                && run.arrived.saturating_duration_since(self.capture.trigger) >= cap
                && trigger.saturating_duration_since(run.arrived) >= frame
        })
    }

    // Separation is directional. A missing stamp, voiced lead or incomplete
    // run in the later room cannot lift the existing two-room veto.
    fn separate_pair(&self, peer: &RejectedVoice, end: FrameTime) -> bool {
        self.peers == 1 && peer.earlier_cap && self.measured.is_some_and(|run| run.ends_at(end))
    }

    fn note_rejected_voice(&mut self, other: &Self) {
        // A queued final decision can run after an unrelated new trigger.
        // For a larger election require a direct intersection of observed
        // post-trigger intervals, even if the third room only joins later.
        let pair = self.peers == 1 && other.peers == 1;
        let intersected = self.measured.zip(other.measured).is_some_and(|(a, b)| {
            a.frames > 0
                && b.frames > 0
                && self.capture.trigger <= b.arrived
                && other.capture.trigger <= a.arrived
        });
        if !pair && !intersected {
            return;
        }
        let level = other.sustained_voice;
        let wins_tie = other.tiebreak(self, false).is_gt();
        #[cfg(feature = "voice-lab")]
        let slot_wins =
            self.identical_input() && other.retired_slot_order(self).unwrap_or(wins_tie);
        // Another rejection requires another peer, so a pair-only witness
        // has already expired. For equally strong direct voices keep a veto
        // in each applicable order. The two witnesses need not be the same.
        if let Some(prior) = &mut self.rejected_voice
            && prior.intersected
            && prior.level >= level
        {
            if prior.level == level {
                if !prior.wins_tie && wins_tie {
                    prior.room.clone_from(&other.room_id);
                    prior.wins_tie = true;
                }
                #[cfg(feature = "voice-lab")]
                if prior.slot_winner.is_none() && slot_wins {
                    prior.slot_winner = Some(other.room_id.clone());
                }
            }
            return;
        }
        let nearby = pair && close_starts(self, other);
        self.rejected_voice = Some(RejectedVoice {
            room: other.room_id.clone(),
            level,
            wins_tie,
            #[cfg(feature = "voice-lab")]
            slot_winner: slot_wins.then(|| other.room_id.clone()),
            nearby,
            intersected,
            earlier_cap: pair && !nearby && other.cap_precedes(self.capture.trigger),
        });
    }

    fn note_blocker(&mut self, other: &Self, silence: Option<FrameTime>) {
        self.rejected_peaks.record(&other.room_id, other.peak_rms);
        // A NoSpeech decision cannot certify missing VAD or incomplete
        // clocks. Require the actual terminal frame and the entire run.
        let until = other
            .measured
            .filter(|run| {
                run.quiet
                    && other.captured_by.is_none()
                    && silence.is_some_and(|end| run.ends_at(end))
            })
            .and_then(|run| {
                // Never infer separation from frame count alone. Queuing
                // or a stalled microphone can make the real close later.
                let span = frame_duration(usize::from(run.frames - 1) * FRAME_SAMPLES);
                let earliest = other.started_at.checked_add(OVERLAP_WINDOW.max(span))?;
                Some(earliest.max(run.decided))
            });
        self.silent_veto.record(other.peak_rms, until);
    }

    fn disjoint_silence<'a>(
        &self,
        peak: f32,
        end: FrameTime,
        mut active: impl Iterator<Item = &'a Self> + Clone,
    ) -> bool {
        let Some((silent, until)) = self.silent_veto.strongest else {
            return false;
        };
        // Arrival is no later than decision. Both clocks must clear
        // the old trigger window, nominal span and actual close, strictly.
        self.peers > 1
            && self.measured.is_some_and(|run| run.ends_at(end))
            && self.capture.trigger > until
            && peak == silent
            && self.peak_rms > self.silent_veto.other
            && self.sustained_voice > 0.
            && (self.silent_veto.retired_voice == 0.
                || Group::clear_lead(self.sustained_voice, self.silent_veto.retired_voice))
            // Never infer the local destination from a retired veto.
            && self.source(active.clone()).0.ambiguous
            && self
                .yielded_voices
                .strongest_except(&self.room_id)
                .is_none_or(|(level, _)| Group::clear_lead(self.sustained_voice, *level))
            && active.all(|c| Group::clear_lead(self.sustained_voice, c.sustained_voice))
    }
}

#[derive(Debug, Default)]
struct State {
    #[cfg(feature = "voice-lab")]
    prefix: Option<prefix_watch::Watch>,
    #[cfg(feature = "voice-lab")]
    scene: Option<room_veto_lab::Scene>,
    #[cfg(feature = "voice-lab")]
    secondary: Option<secondary_lab::Election>,
    #[cfg(feature = "voice-lab")]
    audit: Option<synthetic_rank::Audit>,
    #[cfg(feature = "voice-lab")]
    trial: Option<synthetic_rank::Trial>,
    #[cfg(feature = "voice-lab")]
    live_peak_rank: bool,
    next_id: u64,
    last_activity: Option<Instant>,
    claims: Vec<Claim>,
    deliveries: delivery::History,
    reserve: Option<Reserve>,
    replaced: Vec<ReplacedVoice>,
    overflow_until: Option<Instant>,
    guarded: Vec<GuardedVoice>,
    guarded_overflow_until: Option<Instant>,
    group: Option<Group>,
}

/// Three or four simultaneous microphones can all lose to one loud
/// non-speech transient. Track only evidence for restricted recovery.
/// A group is invalidated on any abort, new activation or ordinary win.
#[derive(Debug, Default)]
struct Group {
    // Completed peers other than the single held recording.
    completed: u8,
    strongest: f32,
    silent: bool,
}

impl Group {
    fn start(claims: &[Claim], peers: u8) -> Option<Self> {
        if !(2..=3).contains(&peers) {
            return None;
        }
        // All microphones must have overlapped one another from the start.
        // No replacement, repeated room or earlier unfinished election.
        for (index, claim) in claims.iter().enumerate().filter(|(_, c)| !c.won) {
            if claim.peers != peers
                || claims[..index].iter().any(|other| {
                    !other.won && (claim.room_id == other.room_id || !close_starts(claim, other))
                })
            {
                return None;
            }
        }
        Some(Self::default())
    }

    fn clear_lead(leader: f32, other: f32) -> bool {
        // Conservatively require at least twice the sustained speech power
        // relative to each room's own noise threshold. A tie cannot recover.
        other > 0. && leader >= std::f32::consts::SQRT_2 * other
    }

    fn can_hold(&self, current: &Claim, blocked: Option<u64>, claims: &[Claim]) -> bool {
        if self.silent != blocked.is_none()
            || current.sustained_voice == 0.
            || (self.completed > 0 && !Self::clear_lead(current.sustained_voice, self.strongest))
        {
            return false;
        }
        let mut others = self.completed;
        for c in claims
            .iter()
            .filter(|c| c.id != current.id && overlaps(current, c))
        {
            if c.won {
                return false;
            }
            if Some(c.id) == blocked {
                if c.sustained_voice != 0. {
                    return false;
                }
            } else if Self::clear_lead(current.sustained_voice, c.sustained_voice) {
                others += 1;
            } else {
                return false;
            }
        }
        others + 1 == current.peers
    }

    fn ready(&self, candidate: &Claim) -> bool {
        self.silent
            && self.completed + 1 == candidate.peers
            && Self::clear_lead(candidate.sustained_voice, self.strongest)
    }

    /// An unvoiced impact can be louder than the normalized leader yet
    /// quieter in absolute units than a third microphone with more gain.
    /// Compare the voiced rooms together before choosing the single blocker.
    fn preferred<'a>(&self, current: &Claim, state: &'a State) -> Option<&'a Claim> {
        if let Some(held) = &state.reserve {
            return (held.candidate.peers > 1 && held.blocked_by != Some(current.id))
                .then_some(&held.candidate);
        }
        if self.silent || current.sustained_voice == 0. {
            return None;
        }
        let active = state.claims.iter().filter(|c| !c.won);
        let impact = active.clone().find(|c| c.sustained_voice == 0.)?;
        let leader = active.max_by(|a, b| a.sustained_voice.total_cmp(&b.sustained_voice))?;
        if impact.peak_rms < leader.peak_rms
            || !self.can_hold(leader, Some(impact.id), &state.claims)
        {
            return None;
        }
        Some(if current.id == leader.id {
            impact
        } else {
            leader
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Exit {
    Aborted,
    Rejected,
    NoSpeech,
}

impl State {
    // One shared bound for both sides of the pair. Each record describes
    // one microphone only. Never copy inherited evidence or renew a lease.
    fn remember_voice(&mut self, claim: Claim, expires: Instant, now: Instant, direct_only: bool) {
        if now >= expires || claim.sustained_voice <= 0. {
            return;
        }
        if self.replaced.len() == REPLACEMENT_LIMIT {
            // A long capture can outlast older pairs since its last begin.
            self.replaced.retain(|r| now < r.expires);
            if self.replaced.len() == REPLACEMENT_LIMIT {
                self.overflow_until =
                    Some(self.overflow_until.map_or(expires, |at| at.max(expires)));
                return;
            }
        }
        self.replaced.push(ReplacedVoice {
            room: claim.room_id,
            epoch: claim.epoch,
            expires,
            // Only this microphone's own prefix, never its peers' levels.
            earlier: claim.earlier_voice,
            prefix_cut: claim.prefix_cut,
            voice: OriginVoice {
                span: claim.capture,
                level: claim.sustained_voice,
                direct_only,
            },
        });
    }

    /// A third room may begin after the first two claims left the list
    /// but before the next standby poll. Keep the evidence available to
    /// the fourth room too, even if the third room drops before it begins.
    fn supersede(&mut self, now: Instant) {
        self.replaced.retain(|r| now < r.expires);
        if let Some(r) = self.reserve.take() {
            self.remember_voice(r.candidate, r.expires, now, false);
        }
    }

    fn attach_replaced(&self, claim: &mut Claim) {
        if self
            .overflow_until
            .is_some_and(|until| claim.started_at < until)
        {
            return; // None preserves the existing overflow veto.
        }
        let mut voices = Vec::new();
        for prior in &self.replaced {
            let voice = prior.voice;
            if prior.epoch == claim.epoch
                && prior.room != claim.room_id
                && (claim.capture.trigger <= voice.span.last || voice.overlaps(claim.capture))
            {
                voices.push(voice);
                // A retired microphone cannot rank or veto a later phrase
                // merely because it triggered nearby. Its own clipped start
                // still matters on direct contact, even after queue drain.
                if prior.prefix_cut {
                    claim.note_cut_window(voice.span, claim.capture.intersects(voice.span));
                }
                // Nearby triggers still count for the original standby rule.
                // An extra prefix veto needs actual contact, possibly only
                // visible after the new reader drains its queued frames.
                if prior.earlier > voice.level {
                    claim.note_prefix(OriginVoice {
                        level: prior.earlier,
                        direct_only: true,
                        ..voice
                    });
                }
            }
        }
        claim.replaced = Some(voices);
    }

    fn cancel_group(&mut self) {
        self.group = None;
        if self.reserve.as_ref().is_some_and(|r| r.candidate.peers > 1) {
            self.reserve = None;
        }
    }

    fn note_activity(&mut self, now: Instant) {
        self.last_activity = Some(self.last_activity.map_or(now, |t| t.max(now)));
    }

    fn prune_guarded(&mut self, now: Instant) {
        self.guarded.retain(|witness| {
            now < witness.expires
                && (!witness.closed || witness.sustained_voice > 0.)
                && witness
                    .voiced_at
                    .is_none_or(|at| now.saturating_duration_since(at) <= RETENTION_WINDOW)
        });
    }

    fn competing_guarded_for_proof(
        &self,
        room: Option<&str>,
        capture: Option<(u64, CaptureWindow)>,
        started: Instant,
    ) -> bool {
        self.guarded_overflow_until
            .is_some_and(|until| started < until)
            || self.guarded.iter().any(|g| {
                g.sustained_voice > 0.
                    && room != Some(g.room.as_str())
                    && match capture {
                        Some((epoch, span)) => g.epoch == epoch && g.span.overlaps(span),
                        None => g.voiced_at.is_some_and(|at| at >= started),
                    }
            })
    }

    fn restrict_by_guarded(
        &mut self,
        current: &Claim,
        now: Instant,
        mut source: SourceEvidence,
        trace: &mut SourceTrace,
    ) -> SourceEvidence {
        self.prune_guarded(now);
        if self
            .guarded_overflow_until
            .is_some_and(|until| current.started_at < until)
        {
            trace.guarded_voice = !source.ambiguous;
            return SourceEvidence {
                alone: false,
                ambiguous: true,
            };
        }
        for witness in &self.guarded {
            if witness.epoch == current.epoch
                && witness.room != current.room_id
                && witness.sustained_voice > 0.
                && witness.span.overlaps(current.capture)
            {
                source.alone = false;
                if !Group::clear_lead(current.source_voice(), witness.sustained_voice) {
                    trace.guarded_voice = !source.ambiguous;
                    source.ambiguous = true;
                    break;
                }
            }
        }
        source
    }
}

/// Passive voice witness for a room whose wake crossed threshold while blocked
/// by AmbientGuard. Never stores audio, never opens capture, never enters ranking.
#[derive(Debug, Clone)]
struct GuardedVoice {
    room: String,
    epoch: u64,
    span: CaptureWindow,
    last_frame_arrived: Instant,
    voiced_at: Option<Instant>,
    expires: Instant,
    quiet_frames: u8,
    closed: bool,
    last_voice: [f32; 2],
    sustained_voice: f32,
}

// No audio, delivery handle or trial state. The original deadline limits
// new observations. A snapshot already taken survives through the endpoint.
#[derive(Debug)]
struct ReplacedVoice {
    room: String,
    epoch: u64,
    expires: Instant,
    earlier: f32,
    prefix_cut: bool,
    voice: OriginVoice,
}

#[derive(Debug, Clone, Copy)]
struct OriginVoice {
    span: CaptureWindow,
    level: f32,
    direct_only: bool,
}

impl OriginVoice {
    fn overlaps(self, capture: CaptureWindow) -> bool {
        // A lost pair cannot veto a separate phrase merely because its
        // trigger was nearby. Preserve the existing standby rule otherwise.
        if self.direct_only {
            self.span.intersects(capture)
        } else {
            self.span.overlaps(capture)
        }
    }
}

// There is only one reserve across the entire arbiter. No samples are shared.
// The recording stays with its original room, epoch and processing loop.
#[derive(Debug)]
struct Reserve {
    candidate: Claim,
    blocked_by: Option<u64>,
    expires: Instant,
}

#[derive(Debug)]
pub(crate) struct PendingWake {
    arbiter: WakeArbiter,
    id: u64,
    preferred: String,
}

/// Shared multi-room wake arbiter owned by `nexa-audiod` across all rooms.
#[derive(Debug, Clone, Default)]
pub struct WakeArbiter {
    state: Arc<Mutex<State>>,
    simulate_group: bool,
}

/// Outcome of arbitration when a room's post-wake endpoint finishes as `Complete`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArbitrationOutcome {
    Won,
    Yielded { winner_room: String },
    Expired,
}

/// RAII handle for an active room wake claim; automatically cancels if dropped early.
#[derive(Debug)]
pub struct WakeClaim {
    arbiter: WakeArbiter,
    id: u64,
    settled: bool,
    in_flight: Option<Box<delivery::InFlight>>,
}

/// Evidence for a secondary detector. Never a contender or a reserve.
/// Only the final handoff can veto a second delivery of the same capture.
#[derive(Debug)]
pub(crate) struct QuietProof {
    #[cfg(feature = "voice-lab")]
    prefix_token: Option<u64>,
    #[cfg(feature = "voice-lab")]
    entry: Option<u64>,
    arbiter: WakeArbiter,
    room: Option<String>,
    generation: u64,
    started: Instant,
    capture: Option<(u64, CaptureWindow)>,
}

impl QuietProof {
    pub(crate) fn current(&self) -> bool {
        self.arbiter.state.lock().is_ok_and(|s| {
            s.next_id == self.generation
                && !s.competing_guarded_for_proof(self.room.as_deref(), self.capture, self.started)
        })
    }

    pub(crate) fn through(&self) -> Instant {
        self.started + OVERLAP_WINDOW
    }
}

impl WakeArbiter {
    /// Synthetic comparison only. Rank unvoiced groups by live peaks while
    /// retaining the full final level for all vetoes and publication.
    #[cfg(feature = "voice-lab")]
    #[must_use]
    pub fn synthetic_live_peak() -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                live_peak_rank: true,
                ..State::default()
            })),
            simulate_group: false,
        }
    }

    /// A lab can compare larger elections without changing the owner's
    /// two-room recovery policy, even in builds with all features enabled.
    #[cfg(any(test, feature = "voice-lab"))]
    #[must_use]
    pub fn synthetic_group() -> Self {
        Self {
            simulate_group: true,
            ..Self::default()
        }
    }

    /// A primary that appeared and was withdrawn still counts. No data
    /// from any other microphone is returned to the caller.
    #[cfg(any(test, feature = "voice-lab"))]
    pub(crate) fn quiet_proof(&self, now: Instant, prefix: Duration) -> Option<QuietProof> {
        self.quiet_proof_for(None, now, prefix)
    }

    /// Room-scoped variant so a room's own guarded primary never vetoes its
    /// own secondary multi-rate rescue.
    pub(crate) fn quiet_proof_for(
        &self,
        room_id: Option<&str>,
        now: Instant,
        prefix: Duration,
    ) -> Option<QuietProof> {
        let mut state = self.state.lock().ok()?;
        state.prune_guarded(now);
        let recent = |t| now.saturating_duration_since(t) <= OVERLAP_WINDOW.max(prefix);
        if state.reserve.is_some()
            || state.last_activity.is_some_and(recent)
            || state
                .guarded_overflow_until
                .is_some_and(|until| now < until)
            || state.guarded.iter().any(|g| {
                g.sustained_voice > 0.
                    && room_id != Some(g.room.as_str())
                    && g.voiced_at.is_some_and(recent)
            })
            || state.claims.iter().any(|c| match c.completed_at {
                None => now.saturating_duration_since(c.started_at) <= RETENTION_WINDOW,
                Some(t) => recent(t),
            })
        {
            return None;
        }
        Some(QuietProof {
            #[cfg(feature = "voice-lab")]
            prefix_token: match &state.prefix {
                Some(watch) => Some(watch.ledger.token()?),
                None => None,
            },
            #[cfg(feature = "voice-lab")]
            entry: None,
            arbiter: self.clone(),
            room: room_id.map(str::to_owned),
            generation: state.next_id,
            started: now,
            capture: None,
        })
    }

    /// Record a wake blocked by AmbientGuard purely as a passive localization witness.
    /// Does not touch `last_activity`, `next_id`, `claims`, `reserve` or `group`, so
    /// silent cooldown pulses never block `quiet_proof` or claim room authority.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn note_guarded_wake(
        &self,
        room_id: &str,
        time: impl Into<FrameTime>,
        rms: f32,
        vad: f32,
        threshold: f32,
        lead: [f32; 2],
        earlier: f32,
    ) {
        let FrameTime {
            epoch,
            decided: now,
            arrived,
            prefix,
            ..
        } = time.into();
        let voice = if (0.5..=1.).contains(&vad) && threshold > 0. && rms >= threshold {
            sanitize(rms / threshold)
        } else {
            0.
        };
        let lead = lead.map(sanitize);
        let earlier = sanitize(earlier);
        let initial_sustained = lead[0].min(lead[1]).min(voice).max(earlier);
        let has_voice = voice > 0. || initial_sustained > 0.;
        let prefix = if lead != [0.; 2] || earlier > 0. {
            prefix
        } else {
            None
        };
        let span = CaptureWindow {
            prefix,
            trigger: arrived,
            last: arrived,
        };
        let voiced_at = has_voice.then_some(now);
        let expires = if initial_sustained > 0. {
            now + RETENTION_WINDOW
        } else {
            now + crate::endpoint::MAX_CAPTURE
        };
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.prune_guarded(now);
        let contiguous = state.guarded.iter().position(|g| {
            !g.closed
                && g.room == room_id
                && g.epoch == epoch
                && arrived >= g.last_frame_arrived
                && arrived.saturating_duration_since(g.last_frame_arrived)
                    <= frame_duration(FRAME_SAMPLES * 2)
                && g.span.overlaps(span)
        });
        if let Some(index) = contiguous {
            let existing = &mut state.guarded[index];
            if let Some((ps, pe)) = span.prefix {
                existing.span.prefix = Some(match existing.span.prefix {
                    Some((es, ee)) => (es.min(ps), ee.max(pe)),
                    None => (ps, pe),
                });
            }
            if has_voice {
                existing.span.last = existing.span.last.max(arrived);
                existing.voiced_at = Some(existing.voiced_at.map_or(now, |t| t.max(now)));
            }
            existing.last_frame_arrived = arrived;
            existing.quiet_frames = if voice > 0. {
                0
            } else {
                existing.quiet_frames.saturating_add(1)
            };
            let [a, b] = existing.last_voice;
            existing.sustained_voice = existing
                .sustained_voice
                .max(initial_sustained)
                .max(a.min(b).min(voice));
            existing.last_voice = [if lead[1] > 0. { lead[1] } else { b }, voice];
            let next_expiry = if existing.sustained_voice > 0. {
                now + RETENTION_WINDOW
            } else {
                now + crate::endpoint::MAX_CAPTURE
            };
            existing.expires = existing.expires.max(next_expiry);
            return;
        }
        // Close any non-contiguous open entry for this room/epoch and drop
        // silent closed entries so repeated silent pulses cannot exhaust slots.
        for g in &mut state.guarded {
            if !g.closed && g.room == room_id && g.epoch == epoch {
                g.closed = true;
                g.last_voice = [0.; 2];
            }
        }
        state
            .guarded
            .retain(|g| !g.closed || g.sustained_voice > 0.);
        if state.guarded.len() == REPLACEMENT_LIMIT {
            let until = now + RETENTION_WINDOW;
            state.guarded_overflow_until = Some(
                state
                    .guarded_overflow_until
                    .map_or(until, |at| at.max(until)),
            );
            return;
        }
        state.guarded.push(GuardedVoice {
            room: room_id.to_owned(),
            epoch,
            span,
            last_frame_arrived: arrived,
            voiced_at,
            expires,
            quiet_frames: u8::from(voice == 0.),
            closed: false,
            last_voice: [lead[1], voice],
            sustained_voice: initial_sustained,
        });
    }

    /// Continue tracking sustained voice on a guarded wake witness without touching
    /// `last_activity`, `next_id`, `claims`, `reserve` or `group`. Returns `false`
    /// once the passive witness closes.
    pub(crate) fn observe_guarded_frame(
        &self,
        room_id: &str,
        time: FrameTime,
        rms: f32,
        vad: f32,
        threshold: f32,
    ) -> bool {
        let voice = if (0.5..=1.).contains(&vad) && threshold > 0. && rms >= threshold {
            sanitize(rms / threshold)
        } else {
            0.
        };
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(index) = state
            .guarded
            .iter()
            .rposition(|g| !g.closed && g.room == room_id && g.epoch == time.epoch)
        else {
            return false;
        };
        let gap_or_expired = {
            let g = &state.guarded[index];
            time.decided >= g.expires
                || time.arrived < g.last_frame_arrived
                || time.arrived.saturating_duration_since(g.span.trigger)
                    > crate::endpoint::MAX_CAPTURE
                || time.arrived.saturating_duration_since(g.last_frame_arrived)
                    > frame_duration(FRAME_SAMPLES * 2)
        };
        if gap_or_expired {
            let g = &mut state.guarded[index];
            g.closed = true;
            g.last_voice = [0.; 2];
            state
                .guarded
                .retain(|w| !w.closed || w.sustained_voice > 0.);
            return false;
        }
        let g = &mut state.guarded[index];
        let [a, b] = g.last_voice;
        g.last_frame_arrived = time.arrived;
        if voice > 0. {
            g.span.last = g.span.last.max(time.arrived);
            g.voiced_at = Some(g.voiced_at.map_or(time.decided, |t| t.max(time.decided)));
            g.quiet_frames = 0;
            g.sustained_voice = g.sustained_voice.max(a.min(b).min(voice));
            if g.sustained_voice > 0. {
                g.expires = g.expires.max(time.decided + RETENTION_WINDOW);
            }
            g.last_voice = [b, voice];
            true
        } else {
            g.quiet_frames = g.quiet_frames.saturating_add(1);
            g.last_voice = [b, 0.];
            let done = if g.sustained_voice > 0. {
                g.quiet_frames >= GUARDED_END_SILENCE_FRAMES
            } else {
                g.quiet_frames >= GUARDED_NO_SPEECH_FRAMES
            };
            if done {
                g.closed = true;
                g.last_voice = [0.; 2];
                state
                    .guarded
                    .retain(|w| !w.closed || w.sustained_voice > 0.);
                false
            } else {
                true
            }
        }
    }

    /// End any open guarded witness run for `(room_id, epoch)` without erasing
    /// sustained voice already confirmed before the break.
    pub(crate) fn break_guarded_run(&self, room_id: &str, epoch: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for g in &mut state.guarded {
            if !g.closed && g.room == room_id && g.epoch == epoch {
                g.closed = true;
                g.last_voice = [0.; 2];
            }
        }
        state
            .guarded
            .retain(|w| !w.closed || w.sustained_voice > 0.);
    }

    /// Register a newly detected acoustic wake for `room_id`.
    #[must_use]
    pub fn begin(
        &self,
        room_id: &str,
        now: Instant,
        wake_score: f32,
        initial_rms: f32,
    ) -> WakeClaim {
        self.begin_with_lead(room_id, now, wake_score, initial_rms, [0.; 2])
    }

    /// Up to two voiced frames immediately before this trigger can complete
    /// a three-frame window. A pre-trigger peak alone cannot enter the rank.
    pub(crate) fn begin_with_lead(
        &self,
        room_id: &str,
        time: impl Into<FrameTime>,
        wake_score: f32,
        initial_rms: f32,
        lead: [f32; 2],
    ) -> WakeClaim {
        self.begin_with_floor(room_id, time, wake_score, initial_rms, lead, 1.)
    }

    pub(crate) fn begin_with_floor(
        &self,
        room_id: &str,
        time: impl Into<FrameTime>,
        wake_score: f32,
        initial_rms: f32,
        lead: impl Into<VoiceLead>,
        source_scale: f32,
    ) -> WakeClaim {
        let lead = lead.into();
        let FrameTime {
            epoch,
            decided: now,
            arrived,
            prefix,
            measured,
            prefix_cut,
        } = time.into();
        let capture = CaptureWindow {
            prefix,
            trigger: arrived,
            last: arrived,
        };
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        prune(&mut state.claims, now);
        // A newer activation, in any room, always supersedes a deferred one.
        state.supersede(now);
        state.next_id = state.next_id.wrapping_add(1).max(1);
        state.note_activity(now);
        let id = state.next_id;
        // A late trigger may see only one live peer of a larger election:
        // another endpoint could already have yielded or been withdrawn.
        // Inherit the size and voice veto, never evidence *for* localization.
        // Keep the count of actual live peers separate for the lab group.
        let mut live = 0u8;
        let mut peers = 0u8;
        let mut yielded_voices = RoomMaxima::default();
        let mut rejected_peaks = RoomMaxima::default();
        let mut silent_veto = SilentVeto::default();
        for claim in state.claims.iter_mut().filter(|claim| !claim.won) {
            claim.peers = claim.peers.saturating_add(1);
            live = live.saturating_add(1);
            peers = peers.max(claim.peers);
            yielded_voices.inherit(&claim.yielded_voices);
            rejected_peaks.inherit(&claim.rejected_peaks);
            silent_veto.inherit(claim.silent_veto);
        }
        #[cfg(feature = "voice-lab")]
        let trial = state.new_entry(room_id, now);
        let captured_by = recorded_winner(&state.claims, room_id, capture).map(str::to_owned);
        let transfers = state.deliveries.snapshot(room_id, epoch, now, capture);
        let in_flight = transfers.pending(capture);
        let mut claim = Claim {
            #[cfg(feature = "voice-lab")]
            trial,
            peers,
            voiced_yields: 0,
            unvoiced_yields: 0,
            observed_rejections: 0,
            yielded_voices,
            rejected_peaks,
            rejected_voice: None,
            silent_veto,
            measured: measured.then_some(MeasuredRun {
                decided: now,
                arrived,
                frames: 0,
                quiet: true,
                no_lead: prefix.is_none() && lead.open == [0.; 2],
            }),
            id,
            epoch,
            room_id: room_id.to_owned(),
            started_at: now,
            completed_at: None,
            capture,
            prefix_cut,
            rival_cut: false,
            rival_cut_at: None,
            captured_by,
            replaced: None,
            blocker_until: None,
            transfers,
            peak_rms: sanitize(initial_rms),
            last_voice: lead.open.map(sanitize),
            sustained_voice: 0.,
            earlier_voice: sanitize(lead.earlier),
            yielded_earlier: 0.,
            pending_earlier: Some(Vec::new()),
            source_scale: sanitize(source_scale).min(1.),
            wake_score: sanitize(wake_score),
            won: false,
        };
        state.attach_replaced(&mut claim);
        state.claims.push(claim);
        #[cfg(feature = "voice-lab")]
        state.record_rank("begin", id, None);
        if self.simulate_group {
            state.group = Group::start(&state.claims, live);
        }
        WakeClaim {
            arbiter: self.clone(),
            id,
            settled: false,
            in_flight,
        }
    }

    fn update_peak(&self, id: u64, rms: f32, voice: f32, quiet: bool, time: Option<FrameTime>) {
        let rms = sanitize(rms);
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(claim) = state.claims.iter_mut().find(|claim| claim.id == id) {
            claim.peak_rms = claim.peak_rms.max(rms);
            // Withdrawal never calls finish. Its last observed frame can
            // be much earlier than the decision to discard the microphone.
            if let Some(stamp) = time
                && stamp.epoch == claim.epoch
            {
                claim.capture.last = claim.capture.last.max(stamp.arrived);
            }
            claim.measured = claim
                .measured
                .and_then(|run| run.observe(time?, quiet && rms > 0.));
            // A knock can span two adjacent 80 ms frames. Require 240 ms
            // of speech and count only the level held across all three.
            let [a, b] = claim.last_voice;
            claim.sustained_voice = claim.sustained_voice.max(a.min(b).min(voice));
            claim.last_voice = [b, voice];
        }
    }

    fn withdraw(&self, id: u64, exit: Exit, silence: Option<FrameTime>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(index) = state.claims.iter().position(|claim| claim.id == id) else {
            return;
        };
        #[cfg(feature = "voice-lab")]
        state.record_rank(
            match exit {
                Exit::Aborted => "abort",
                Exit::Rejected => "rejected",
                Exit::NoSpeech => "no_speech",
            },
            id,
            None,
        );
        let withdrawn = state.claims.remove(index);
        #[cfg(feature = "voice-lab")]
        state.retire_entry(&withdrawn, exit);
        let now = Instant::now();
        state.note_activity(now);
        let invalid_endpoint = exit != Exit::Aborted;
        let silence = silence.filter(|_| exit == Exit::NoSpeech);
        if let Some(group) = &mut state.group {
            if !group.silent && exit == Exit::NoSpeech && withdrawn.sustained_voice == 0. {
                group.silent = true;
            } else {
                state.cancel_group();
            }
        }
        if !withdrawn.won {
            for candidate in &mut state.claims {
                if candidate.won || candidate.room_id == withdrawn.room_id {
                    continue;
                }
                candidate.note_rival_cut(&withdrawn);
                // A late endpoint or a device loss can race another
                // microphone's completion. Preserve the same voice veto
                // even outside the narrower trigger window for peaks.
                if withdrawn.sustained_voice > 0. && overlaps(candidate, &withdrawn) {
                    let veto = &mut candidate.silent_veto;
                    veto.retired_voice = veto.retired_voice.max(withdrawn.sustained_voice);
                    if invalid_endpoint {
                        candidate.note_rejected_voice(&withdrawn);
                    }
                }
                if invalid_endpoint && close_starts(candidate, &withdrawn) {
                    candidate.observed_rejections = candidate.observed_rejections.saturating_add(1);
                    candidate.note_blocker(&withdrawn, silence);
                }
            }
        }
        // While the reserve was frozen a delayed reader may have reached
        // its first frame. Never release the hold on newly disputed audio.
        if let Some(reserve) = &mut state.reserve {
            reserve.candidate.rival_cut |= reserve.candidate.cut_from(&withdrawn);
        }
        if let Some(reserve) = &mut state.reserve
            && reserve.blocked_by == Some(id)
        {
            if !withdrawn.won && invalid_endpoint {
                // Only an explicit NoSpeech/IncompleteAtMax can release it.
                reserve.blocked_by = None;
            } else if let Some(r) = state.reserve.take() {
                // A transport failure retires the recording immediately.
                state.remember_voice(r.candidate, r.expires, now, true);
            }
        }
        if !withdrawn.won
            && let Some(until) = withdrawn.blocker_until
        {
            state.remember_voice(withdrawn, until, now, true);
        }
    }

    fn finish(
        &self,
        id: u64,
        final_rms: f32,
        time: FrameTime,
        standby: bool,
    ) -> (
        ArbitrationOutcome,
        Option<PendingWake>,
        SourceEvidence,
        bool,
    ) {
        let FrameTime {
            decided: now,
            arrived,
            ..
        } = time;
        let final_rms = sanitize(final_rms);
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        prune(&mut state.claims, now);
        let Some(index) = state.claims.iter().position(|claim| claim.id == id) else {
            return (
                ArbitrationOutcome::Expired,
                None,
                SourceEvidence::default(),
                false,
            );
        };
        #[cfg(feature = "voice-lab")]
        state.record_rank("finish", id, Some(final_rms));
        #[cfg(feature = "voice-lab")]
        let live_peak = state.claims[index].peak_rms;
        state.claims[index].peak_rms = state.claims[index].peak_rms.max(final_rms);
        state.note_activity(now);
        state.claims[index].completed_at = Some(now);
        state.claims[index].prefix_cut |= time.prefix_cut;
        state.claims[index].capture.last = arrived.max(state.claims[index].capture.trigger);
        state.claims[index].close_earlier();
        let current = state.claims[index].clone();

        if state
            .reserve
            .as_ref()
            .is_some_and(|r| r.candidate.peers > 1 && r.blocked_by == Some(id))
        {
            // The suspected transient completed an actual endpoint.
            state.cancel_group();
        }
        let contenders = state
            .claims
            .iter()
            .filter(|other| other.id != current.id && other.room_id != current.room_id)
            .filter(|other| overlaps(&current, other));
        // The decision clock orders ranks. Only the original queue and
        // direct voice spans can witness a competing prefix veto.
        let rival_cut = current.rival_cut
            || current
                .rival_cut_at
                .is_some_and(|edge| current.capture.last >= edge)
            || state.claims.iter().any(|c| current.cut_from(c));
        let contested_cut = rival_cut || (current.prefix_cut && current.peers != 0);
        // Keep the ordinary two-room fallback. With three or more microphones,
        // one without sustained voice can veto the measured leader but
        // cannot change the ranking between two measured voices.
        let sustained = if current.peers > 1 {
            current.sustained_voice > 0. || contenders.clone().any(|c| c.sustained_voice > 0.)
        } else if contenders
            .clone()
            .any(|c| current.measured_over_cut(c) || c.measured_over_cut(&current))
        {
            true
        } else {
            current.sustained_voice > 0. && contenders.clone().all(|c| c.sustained_voice > 0.)
        };
        let level = |claim: &Claim| {
            if sustained {
                claim.sustained_voice
            } else {
                #[cfg(feature = "voice-lab")]
                if state.live_peak_rank && current.peers > 1 && claim.id == current.id {
                    return live_peak;
                }
                claim.peak_rms
            }
        };
        let rank = |a: &Claim, b: &Claim| {
            a.won
                .cmp(&b.won)
                .then_with(|| level(a).total_cmp(&level(b)))
                .then_with(|| a.tiebreak(b, sustained))
        };
        let better = state
            .group
            .as_ref()
            .and_then(|g| g.preferred(&current, &state))
            .or_else(|| {
                contenders
                    .clone()
                    .max_by(|a, b| rank(a, b))
                    .filter(|best| rank(best, &current).is_gt())
            })
            .cloned();

        // Resolve both endpoint orderings under the same lock. A rejected
        // equal peak is ambiguous, so err on the side of requiring a room.
        let vetoes = &current.rejected_peaks;
        #[cfg(feature = "voice-lab")]
        let vetoes = current.frame_vetoes().unwrap_or(vetoes);
        // The late room may have triggered first in the PCM but processed
        // last. Its end frame then establishes overlap not visible at begin.
        // Never re-rank a prior winner or grant a reserve on this evidence.
        let already_won = current
            .captured_by
            .as_deref()
            .or_else(|| recorded_winner(&state.claims, &current.room_id, current.capture))
            .or_else(|| current.transfers.winner(current.capture));
        let duplicate = already_won.is_some();
        let (preferred, blocked_by, eligible) = if let Some(room) = already_won {
            (room.to_owned(), None, false)
        } else if let Some(other) = better {
            let eligible = !other.won
                && other.peers == 1
                && close_starts(&current, &other)
                && state.claims.iter().all(|claim| {
                    claim.id == id || claim.id == other.id || !overlaps(&current, claim)
                });
            (other.room_id, Some(other.id), eligible)
        } else if let Some(room) = current.voice_veto(contenders.clone()) {
            (room.to_owned(), None, false)
        } else if let Some(peer) = &current.rejected_voice
            && !current.separate_pair(peer, time)
            && let Some(room) = peer.veto(&current)
        {
            // The final voice can still overtake a withdrawn leader. Only
            // a pair can use this rejection for restricted recovery.
            (room.to_owned(), None, peer.nearby)
        } else if let Some((peak, room)) = vetoes.strongest_except(&current.room_id)
            && *peak >= current.peak_rms
            && !current.disjoint_silence(*peak, time, contenders.clone())
        {
            (room.clone(), None, true)
        } else {
            let (source, mut trace) = current.publication_source(contenders);
            let source = state.restrict_by_guarded(&current, now, source, &mut trace);
            #[cfg(feature = "voice-lab")]
            let restricted = state.scene.as_ref().map_or(source, |s| {
                s.restrict(&current.room_id, current.capture.trigger, source)
            });
            #[cfg(feature = "voice-lab")]
            let (source, trace) = (
                restricted,
                SourceTrace {
                    lab_veto: source != restricted,
                    ..trace
                },
            );
            state.reserve = None;
            state.group = None;
            state.claims[index].won = true;
            // A weaker or withdrawn microphone still counts as a peer.
            // Decide with the same lock as the winner, before pruning claims.
            drop(state);
            let source = if contested_cut {
                SourceEvidence {
                    alone: false,
                    ambiguous: true,
                }
            } else {
                source
            };
            trace.emit(source);
            return (ArbitrationOutcome::Won, None, source, rival_cut);
        };
        // The two-room rule is unchanged. A larger group can reserve just
        // one recording, and only behind a single non-voiced peak.
        let can_wait = standby
            && !duplicate
            && !current.prefix_cut
            && !rival_cut
            && state.reserve.is_none()
            && ((eligible && current.peers == 1)
                || state
                    .group
                    .as_ref()
                    .is_some_and(|group| group.can_hold(&current, blocked_by, &state.claims)));
        if !can_wait && let Some(group) = &mut state.group {
            if current.sustained_voice > 0. {
                group.completed += 1;
                group.strongest = group.strongest.max(current.sustained_voice);
            } else {
                state.cancel_group();
            }
        }
        let expiry = can_wait
            .then(|| (now + RESERVE_WINDOW).min(current.started_at + Duration::from_secs(8)));
        state.claims.remove(index);
        if let Some(reserve) = &mut state.reserve {
            reserve.candidate.rival_cut |= reserve.candidate.cut_from(&current);
        }
        for peer in state.claims.iter_mut().filter(|c| !c.won) {
            peer.note_rival_cut(&current);
        }
        for peer in state
            .claims
            .iter_mut()
            .filter(|c| !c.won && c.room_id != current.room_id && overlaps(&current, c))
        {
            if current.peers == 1 && Some(peer.id) == blocked_by && expiry.is_some() {
                peer.blocker_until = expiry;
            }
            if current.sustained_voice > 0. {
                #[cfg(feature = "voice-lab")]
                peer.note_tie(&current);
                peer.note_earlier(&current);
                peer.voiced_yields = peer.voiced_yields.saturating_add(1);
                peer.yielded_voices
                    .record(&current.room_id, current.sustained_voice);
            } else {
                peer.unvoiced_yields = peer.unvoiced_yields.saturating_add(1);
                if current.peers > 1 && peer.peers > 1 {
                    // Keep the same peak veto when the unmeasured endpoint
                    // completed first. This is never proof of NoSpeech.
                    #[cfg(feature = "voice-lab")]
                    peer.note_live_peak(&current, live_peak);
                    peer.note_blocker(&current, None);
                }
            }
        }
        let pending = expiry.map(|expires| {
            state.reserve = Some(Reserve {
                expires,
                candidate: current,
                blocked_by,
            });
            PendingWake {
                arbiter: self.clone(),
                id,
                preferred: preferred.clone(),
            }
        });
        (
            ArbitrationOutcome::Yielded {
                winner_room: preferred,
            },
            pending,
            SourceEvidence::default(),
            false,
        )
    }
}

impl WakeClaim {
    /// Track running voice energy while this room's endpoint is still listening.
    pub fn observe_rms(&self, rms: f32) {
        self.arbiter.update_peak(self.id, rms, 0., false, None);
    }

    #[cfg(test)]
    pub(crate) fn observe_frame(&self, rms: f32, vad: f32, threshold: f32) {
        self.observe_frame_at(rms, vad, threshold, None);
    }

    /// Use the same VAD and noise threshold as the room endpoint. Never
    /// scale the microphone samples or the wake score sent to the caller.
    pub(crate) fn observe_frame_at(
        &self,
        rms: f32,
        vad: f32,
        threshold: f32,
        time: Option<FrameTime>,
    ) {
        let voice = if (0.5..=1.).contains(&vad) && threshold > 0. && rms >= threshold {
            sanitize(rms / threshold)
        } else {
            0.
        };
        self.arbiter
            .update_peak(self.id, rms, voice, (0.0..0.2).contains(&vad), time);
    }

    /// Resolve whether this room won the multi-room wake arbitration.
    #[must_use]
    pub fn finish(mut self, final_rms: f32, now: Instant) -> ArbitrationOutcome {
        self.settled = true;
        self.arbiter.finish(self.id, final_rms, now.into(), false).0
    }

    /// Only a synchronous publication already in progress when we began
    /// can still fail. Do not hold the arbiter while resolving that case.
    pub(crate) async fn settle_delivery(&mut self, end: FrameTime) {
        if let Some(transfer) = self.in_flight.take() {
            transfer.settle(end.arrived).await;
        }
    }

    /// Decide once under the same lock. The last bit vetoes an otherwise
    /// complete local clip without transferring the other room's samples.
    pub(crate) fn finish_recording(
        mut self,
        final_rms: f32,
        time: impl Into<FrameTime>,
        standby: bool,
    ) -> (
        ArbitrationOutcome,
        Option<PendingWake>,
        SourceEvidence,
        bool,
    ) {
        self.settled = true;
        self.arbiter
            .finish(self.id, final_rms, time.into(), standby)
    }

    #[cfg(test)]
    pub(crate) fn finish_capture(
        self,
        final_rms: f32,
        time: impl Into<FrameTime>,
        standby: bool,
    ) -> (ArbitrationOutcome, Option<PendingWake>, SourceEvidence) {
        let (result, pending, source, _) = self.finish_recording(final_rms, time, standby);
        (result, pending, source)
    }

    #[cfg(test)]
    pub(crate) fn finish_or_wait(
        self,
        final_rms: f32,
        now: Instant,
    ) -> (ArbitrationOutcome, Option<PendingWake>, bool) {
        let (decision, reserve, evidence) = self.finish_capture(final_rms, now, true);
        (decision, reserve, evidence.alone)
    }

    pub(crate) fn reject_endpoint(mut self) {
        self.settled = true;
        self.arbiter.withdraw(self.id, Exit::Rejected, None);
    }

    #[cfg(test)]
    pub(crate) fn reject_silence(self) {
        self.reject_silence_at(None);
    }

    pub(crate) fn reject_silence_at(mut self, time: Option<FrameTime>) {
        self.settled = true;
        self.arbiter.withdraw(self.id, Exit::NoSpeech, time);
    }
}

impl PendingWake {
    pub(crate) fn poll(&self, now: Instant, superseded: bool) -> Option<ArbitrationOutcome> {
        let mut state = self
            .arbiter
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let yielded = || {
            Some(ArbitrationOutcome::Yielded {
                winner_room: self.preferred.clone(),
            })
        };
        let Some(reserve) = state.reserve.as_ref().filter(|r| r.candidate.id == self.id) else {
            return yielded();
        };
        if superseded || now >= reserve.expires || reserve.candidate.rival_cut {
            state.reserve = None;
            return yielded();
        }
        if reserve.blocked_by.is_some() {
            return None;
        }
        if reserve.candidate.peers > 1 {
            let Some(group) = &state.group else {
                state.reserve = None;
                return yielded();
            };
            // Active peers may still acquire stronger voice evidence.
            if !group.ready(&reserve.candidate) {
                if group.completed + 1 < reserve.candidate.peers {
                    return None;
                }
                state.reserve = None;
                return yielded();
            }
        }
        // Selection and retirement are atomic. A late detection observes
        // the same winning claim as it would on the immediate path.
        let mut winner = reserve.candidate.clone();
        winner.completed_at = Some(now);
        winner.won = true;
        state.reserve = None;
        state.group = None;
        let peers = winner.peers.min(4);
        state.claims.push(winner);
        drop(state);
        tracing::debug!(cause = "restricted_recovery", peers, "wake source evidence");
        Some(ArbitrationOutcome::Won)
    }
}

impl Drop for PendingWake {
    fn drop(&mut self) {
        let mut state = self
            .arbiter
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state
            .reserve
            .as_ref()
            .is_some_and(|r| r.candidate.id == self.id)
        {
            state.reserve = None;
        }
    }
}

impl Drop for WakeClaim {
    fn drop(&mut self) {
        if !self.settled {
            self.arbiter.withdraw(self.id, Exit::Aborted, None);
        }
    }
}

fn sanitize(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

fn recorded_winner<'a>(claims: &'a [Claim], room: &str, capture: CaptureWindow) -> Option<&'a str> {
    claims
        .iter()
        .find(|other| other.won && other.room_id != room && capture.overlaps(other.capture))
        .map(|other| other.room_id.as_str())
}

fn close_starts(current: &Claim, other: &Claim) -> bool {
    let start_diff = current
        .started_at
        .checked_duration_since(other.started_at)
        .or_else(|| other.started_at.checked_duration_since(current.started_at))
        .unwrap_or(Duration::ZERO);
    start_diff <= OVERLAP_WINDOW
}

fn overlaps(current: &Claim, other: &Claim) -> bool {
    // A delayed wake and a long endpoint can put both ends outside the
    // trigger window. Compare the recording intervals, not the distance
    // between their ends. Completion order must not change the result.
    close_starts(current, other)
        || (other
            .completed_at
            .is_none_or(|end| current.started_at <= end)
            && current
                .completed_at
                .is_none_or(|end| other.started_at <= end))
}

fn prune(claims: &mut Vec<Claim>, now: Instant) {
    claims.retain(|claim| match claim.completed_at {
        None => now.saturating_duration_since(claim.started_at) <= RETENTION_WINDOW,
        Some(done) => now.saturating_duration_since(done) <= RETENTION_WINDOW,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    mod ar426;
    mod arrival;
    mod closing_frame;
    mod floor_history;
    mod localization;
    mod range_matrix;
    mod replaced_voice;
    mod retrigger;
    #[cfg(feature = "voice-lab")]
    mod stable_rank;
    mod trigger_phase;
    mod withdrawn_prefix;

    #[test]
    fn secondary_proof_never_blocks_or_outlives_a_primary_or_its_reserve() {
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let token = arb.quiet_proof(t, Duration::ZERO).unwrap();
        assert!(token.current());
        let main = arb.begin("hall", t, 0.41, 0.01);
        assert!(arb.quiet_proof(t, Duration::ZERO).is_none());
        assert!(!token.current());
        assert_eq!(main.finish_or_wait(0.01, t).0, ArbitrationOutcome::Won);
        assert!(
            arb.quiet_proof(t + OVERLAP_WINDOW, Duration::ZERO)
                .is_none()
        );
        let later = t + OVERLAP_WINDOW + Duration::from_millis(1);
        let quiet = arb.quiet_proof(later, Duration::ZERO).unwrap();
        drop(arb.begin("hall", later, 0.42, 0.01));
        assert!(!quiet.current());
        assert!(arb.quiet_proof(later, Duration::ZERO).is_none());
        let arb = WakeArbiter::default();
        let (main, hold) = competing_pair(&arb, t);
        main.reject_endpoint();
        assert!(
            arb.quiet_proof(t + Duration::from_secs(2), Duration::ZERO)
                .is_none()
        );
        assert_eq!(
            hold.poll(t + Duration::from_secs(2), false),
            Some(ArbitrationOutcome::Won)
        );
    }

    #[test]
    fn secondary_proof_covers_the_whole_live_prefix_including_buffered_audio() {
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let main = arb.begin("hall", t, 0.69, 0.03);
        let end = t + Duration::from_millis(200);
        assert_eq!(main.finish(0.04, end), ArbitrationOutcome::Won);
        let prefix = Duration::from_millis(1920);
        assert!(
            arb.quiet_proof(t + Duration::from_millis(1800), prefix)
                .is_none()
        );
        assert!(arb.quiet_proof(end + prefix, prefix).is_none());
        assert!(
            arb.quiet_proof(end + prefix + Duration::from_millis(1), prefix)
                .is_some()
        );
        assert!(
            arb.quiet_proof(
                end + Duration::from_millis(2400),
                Duration::from_millis(2450)
            )
            .is_none()
        );
    }

    #[test]
    fn louder_overlapping_room_wins_even_when_quieter_room_finishes_first() {
        let arbiter = WakeArbiter::default();
        let t0 = Instant::now();
        let escritorio = arbiter.begin("escritorio", t0, 0.83, 0.01);
        escritorio.observe_rms(0.164);

        let hall = arbiter.begin("hall", t0 + Duration::from_millis(400), 0.57, 0.004);
        hall.observe_rms(0.0067);

        // Hall finishes first, but escritorio is actively recording 24x louder speech.
        assert_eq!(
            hall.finish(0.0049, t0 + Duration::from_millis(1_800)),
            ArbitrationOutcome::Yielded {
                winner_room: "escritorio".into()
            }
        );
        assert_eq!(
            escritorio.finish(0.0484, t0 + Duration::from_millis(2_400)),
            ArbitrationOutcome::Won
        );
    }

    #[test]
    fn a_win_is_not_proof_that_only_one_room_woke() {
        for peer in ["none", "cancelled", "rejected", "yielded", "listening"] {
            let arb = WakeArbiter::default();
            let t = Instant::now();
            let primary = arb.begin("living", t, 0.70, 0.06);
            let mut other = None;
            if peer != "none" {
                let secondary = arb.begin("hall", t, 0.60, 0.01);
                match peer {
                    "cancelled" => drop(secondary),
                    "rejected" => secondary.reject_endpoint(),
                    "yielded" => assert!(matches!(
                        secondary.finish(0.01, t),
                        ArbitrationOutcome::Yielded { .. }
                    )),
                    _ => other = Some(secondary),
                }
            }
            let (outcome, pending, alone) = primary.finish_or_wait(0.06, t);
            assert_eq!(outcome, ArbitrationOutcome::Won);
            assert!(pending.is_none());
            assert_eq!(alone, peer == "none", "{peer}");
            drop(other);
        }
    }

    #[test]
    fn cancelled_louder_room_does_not_block_valid_room() {
        let arbiter = WakeArbiter::default();
        let t0 = Instant::now();
        let noisy_false_wake = arbiter.begin("living", t0, 0.90, 0.25);
        let escritorio = arbiter.begin("escritorio", t0 + Duration::from_millis(100), 0.70, 0.05);
        drop(noisy_false_wake); // Pipeline cancellation, not an endpoint decision.
        assert_eq!(
            escritorio.finish(0.05, t0 + Duration::from_millis(1_500)),
            ArbitrationOutcome::Won
        );
    }

    #[test]
    fn earlier_peer_rejection_never_lets_a_weaker_capture_assume_its_room() {
        let t = Instant::now();
        for rms in [0.03, 0.04, 0.05] {
            let arbiter = WakeArbiter::default();
            let rejected = arbiter.begin("hall", t, 0.81, 0.04);
            let complete = arbiter.begin("living", t, 0.72, rms);
            rejected.reject_endpoint();
            let (decision, pending, alone) = complete.finish_or_wait(rms, t);
            assert!(!alone);
            if rms > 0.04 {
                assert_eq!(decision, ArbitrationOutcome::Won);
                assert!(pending.is_none());
            } else {
                assert!(matches!(decision, ArbitrationOutcome::Yielded { .. }));
                assert_eq!(
                    pending.and_then(|p| p.poll(t, false)),
                    Some(ArbitrationOutcome::Won)
                );
            }
        }
    }

    #[test]
    fn overlapping_endpoints_choose_one_room_even_when_both_edges_are_far_apart() {
        // A delayed trigger can be >1.5 s behind the first trigger, and
        // the two endpoints can also finish >1.5 s apart. The recordings
        // still intersect. Neither endpoint nor gain order should matter.
        for offset_ms in [0, 1_499, 1_500, 1_501, 1_600] {
            for first_louder in [true, false] {
                for first_done in [true, false] {
                    let arb = WakeArbiter::default();
                    let t = Instant::now();
                    let levels = if first_louder {
                        [0.4, 0.04]
                    } else {
                        [0.04, 0.4]
                    };
                    let a = arb.begin("hall", t, 0.71, levels[0]);
                    let b = arb.begin(
                        "living",
                        t + Duration::from_millis(offset_ms),
                        0.72,
                        levels[1],
                    );
                    let (early, late) = if first_done { (a, b) } else { (b, a) };
                    let (early_out, reserve, alone) =
                        early.finish_or_wait(0.03, t + Duration::from_millis(2_800));
                    assert!(!alone);
                    let end = t + Duration::from_millis(4_640);
                    let (late_out, next, alone) = late.finish_or_wait(0.03, end);
                    assert!(next.is_none() && !alone);
                    let winner = if first_louder { "hall" } else { "living" };
                    let lost = ArbitrationOutcome::Yielded {
                        winner_room: winner.into(),
                    };
                    if let Some(hold) = reserve {
                        assert_eq!(hold.poll(end, false), Some(lost.clone()));
                    }
                    let won = ArbitrationOutcome::Won;
                    let expected = if first_done == first_louder {
                        (won, lost)
                    } else {
                        (lost, won)
                    };
                    assert_eq!(
                        (early_out, late_out),
                        expected,
                        "offset={offset_ms} ms, first_louder={first_louder}, first_done={first_done}"
                    );
                }
            }
        }
    }

    #[test]
    fn separate_speakers_with_partial_overlap_are_indistinguishable_from_a_late_second_mic() {
        // There is no speaker identity or transcript at this stage. Even
        // with dissimilar levels, scores and onsets a 100 ms intersection
        // deliberately publishes at most one command and offers no rescue.
        for later_is_louder in [true, false] {
            let t = Instant::now();
            let arb = WakeArbiter::default();
            let first = arb.begin("living", t, 0.93, 0.25);
            let later = arb.begin("hall", t + Duration::from_secs(5), 0.56, 0.08);
            for _ in 0..4 {
                first.observe_frame(0.06, 0.9, 0.003);
                later.observe_frame(if later_is_louder { 0.11 } else { 0.02 }, 0.95, 0.003);
            }
            let (a, hold_a, alone_a) = first.finish_or_wait(0.04, t + Duration::from_millis(5100));
            let (b, hold_b, alone_b) = later.finish_or_wait(0.03, t + Duration::from_secs(8));
            assert!(hold_a.is_none() && hold_b.is_none() && !alone_a && !alone_b);
            assert_eq!(a == ArbitrationOutcome::Won, !later_is_louder);
            assert_eq!(b == ArbitrationOutcome::Won, later_is_louder);
        }
    }

    #[test]
    fn a_new_command_is_not_suppressed_just_because_it_finishes_quickly() {
        let t = Instant::now();
        let arb = WakeArbiter::default();
        let first = arb.begin("living", t, 0.79, 0.20);
        let done = t + Duration::from_millis(2_800);
        assert_eq!(first.finish(0.08, done), ArbitrationOutcome::Won);
        // There is a gap between the captures and their starts are outside
        // the common-trigger window. A short second command is independent.
        let second = arb.begin("hall", done + Duration::from_millis(400), 0.71, 0.04);
        let (outcome, reserve, alone) =
            second.finish_or_wait(0.02, done + Duration::from_millis(1_440));
        assert_eq!(outcome, ArbitrationOutcome::Won);
        assert!(alone && reserve.is_none());
    }

    #[test]
    fn non_overlapping_commands_in_different_rooms_both_win() {
        let arbiter = WakeArbiter::default();
        let t0 = Instant::now();
        let first = arbiter.begin("escritorio", t0, 0.80, 0.10);
        assert_eq!(
            first.finish(0.10, t0 + Duration::from_secs(1)),
            ArbitrationOutcome::Won
        );

        let second = arbiter.begin("cocina", t0 + Duration::from_secs(4), 0.75, 0.04);
        assert_eq!(
            second.finish(0.04, t0 + Duration::from_secs(5)),
            ArbitrationOutcome::Won
        );
    }

    fn competing_pair(arb: &WakeArbiter, t: Instant) -> (WakeClaim, PendingWake) {
        let louder = arb.begin("hall", t, 0.75, 0.13);
        let other = arb.begin("escritorio", t + Duration::from_millis(160), 0.8, 0.07);
        let (decision, hold, _) = other.finish_or_wait(0.05, t + Duration::from_millis(1800));
        assert_eq!(
            decision,
            ArbitrationOutcome::Yielded {
                winner_room: "hall".into()
            }
        );
        let Some(hold) = hold else {
            panic!("complete contender discarded too early")
        };
        (louder, hold)
    }

    #[test]
    fn late_peer_rejection_releases_exactly_one_complete_candidate() {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let (louder, hold) = competing_pair(&arb, t);
        let at = t + Duration::from_millis(2500);
        assert_eq!(hold.poll(at, false), None);
        louder.reject_endpoint();
        assert_eq!(hold.poll(at, false), Some(ArbitrationOutcome::Won));
        assert!(matches!(
            hold.poll(at, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        let late = arb.begin("cocina", at, 1., 1.);
        assert_eq!(
            late.finish(0.9, at + Duration::from_millis(500)),
            ArbitrationOutcome::Yielded {
                winner_room: "escritorio".into()
            }
        );
    }

    #[test]
    fn reserve_never_survives_cancellation_success_replacement_or_timeout() {
        for event in [
            "device",
            "completed",
            "same",
            "other",
            "deadline",
            "speaking",
            "standby_cancelled",
        ] {
            let arb = WakeArbiter::default();
            let t = Instant::now();
            let (louder, hold) = competing_pair(&arb, t);
            let mut at = t + Duration::from_millis(2700);
            match event {
                "device" => drop(louder),
                "completed" => assert_eq!(louder.finish(0.04, at), ArbitrationOutcome::Won),
                "standby_cancelled" => {
                    drop(hold);
                    louder.reject_endpoint();
                    assert!(
                        arb.state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .reserve
                            .is_none()
                    );
                    continue;
                }
                _ => {
                    louder.reject_endpoint();
                    match event {
                        "deadline" => at = t + Duration::from_millis(4300),
                        "same" => drop(arb.begin("escritorio", at, 0.95, 0.17)),
                        "other" => drop(arb.begin("living", at, 0.95, 0.17)),
                        _ => {}
                    }
                }
            }
            assert!(
                matches!(
                    hold.poll(at, event == "speaking"),
                    Some(ArbitrationOutcome::Yielded { .. })
                ),
                "{event}"
            );
            assert!(
                matches!(
                    hold.poll(at, false),
                    Some(ArbitrationOutcome::Yielded { .. })
                ),
                "{event}"
            );
        }
    }

    #[test]
    fn an_old_hold_cannot_retire_a_new_one_or_win_after_pruning() {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let (one, old) = competing_pair(&arb, t);
        one.reject_endpoint();
        let (two, new) = competing_pair(&arb, t + Duration::from_secs(4));
        drop(old);
        two.reject_endpoint();
        assert_eq!(
            new.poll(t + Duration::from_secs(6), false),
            Some(ArbitrationOutcome::Won)
        );
        let stale = arb.begin("cocina", t + Duration::from_secs(7), 0.8, 0.15);
        assert_eq!(
            stale.finish(0.8, t + Duration::from_secs(24)),
            ArbitrationOutcome::Expired
        );
    }

    #[test]
    fn no_reserve_for_distant_activations_or_unverified_three_way_interference() {
        for crowd in [false, true] {
            let arb = WakeArbiter::default();
            let t = Instant::now();
            let a = arb.begin("hall", t, 0.9, 0.1);
            let b = arb.begin(
                "living",
                t + Duration::from_millis(if crowd { 100 } else { 1501 }),
                0.8,
                0.04,
            );
            if crowd {
                arb.begin("cocina", t + Duration::from_millis(200), 0.8, 0.02)
                    .reject_endpoint()
            }
            let (out, hold, _) = b.finish_or_wait(0.04, t + Duration::from_secs(3));
            assert!(matches!(out, ArbitrationOutcome::Yielded { .. }));
            assert!(hold.is_none());
            a.reject_endpoint();
        }
    }

    #[test]
    fn late_trigger_keeps_the_stressed_syllable_only_across_continuous_speech() {
        for voice in [0.1, 0.9] {
            let t = Instant::now();
            let arb = WakeArbiter::default();
            let first = arb.begin("hall", t, 0.9, 0.04);
            for _ in 0..3 {
                first.observe_frame(0.04, 0.9, 0.01);
            }
            let local = arb.begin_with_lead(
                "living",
                t + Duration::from_millis(240),
                0.6,
                0.07,
                [7., 6.],
            );
            local.observe_frame(0.07, voice, 0.01);
            for _ in 0..3 {
                local.observe_frame(0.02, 0.9, 0.01);
            }
            let end = t + Duration::from_secs(2);
            assert_eq!(
                first.finish(0.02, end) == ArbitrationOutcome::Won,
                voice < 0.5
            );
            assert_eq!(
                local.finish(0.02, end) == ArbitrationOutcome::Won,
                voice >= 0.5
            );
        }
    }

    #[test]
    fn four_room_voice_ranking_ignores_gain_and_a_two_frame_impact() {
        let rooms = ["escritorio", "hall", "living", "cocina"];
        // Different envelopes from the two-room integration fixture. Try
        // each source, including the quietest microphone, in all orders.
        for source in 0..4 {
            for order in completion_orders() {
                let t = Instant::now();
                let arb = WakeArbiter::default();
                let claims: [_; 4] = std::array::from_fn(|i| {
                    let level = [0.003, 0.009, 0.0018, 0.005][i];
                    let voice = if i == source { 11. } else { 4. };
                    let claim = arb.begin(rooms[i], t, 0.55 + i as f32 * 0.1, level * voice);
                    for (idx, envelope) in [0.43, 0.67, 0.97, 0.88, 0.72, 0.31, 0.52]
                        .into_iter()
                        .enumerate()
                    {
                        let rms = if i != source && (2..4).contains(&idx) {
                            0.33
                        } else {
                            envelope * voice * level
                        };
                        claim.observe_frame(rms, 0.9, level);
                    }
                    Some(claim)
                });
                assert_only_winner(claims, order, source, t);
            }
        }
    }

    fn assert_only_winner(
        mut claims: [Option<WakeClaim>; 4],
        order: [usize; 4],
        source: usize,
        t: Instant,
    ) {
        for (n, i) in order.into_iter().enumerate() {
            let Some(claim) = claims[i].take() else {
                panic!("invalid order")
            };
            let (out, hold, alone) =
                claim.finish_or_wait(0.01, t + Duration::from_millis(1_040 + 240 * n as u64));
            assert!(!alone && hold.is_none());
            assert_eq!(
                out == ArbitrationOutcome::Won,
                i == source,
                "{order:?} source={source}"
            );
        }
    }

    fn completion_orders() -> Vec<[usize; 4]> {
        let mut orders = Vec::new();
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let mut order = [a, b, c, d];
                        order.sort();
                        if order == [0, 1, 2, 3] {
                            orders.push([a, b, c, d]);
                        }
                    }
                }
            }
        }
        assert_eq!(orders.len(), 24);
        orders
    }

    fn voiced(arb: &WakeArbiter, room: &str, at: Instant, level: f32) -> WakeClaim {
        let claim = arb.begin(room, at, 0.74, level);
        for _ in 0..3 {
            claim.observe_frame(level, 0.88, 0.01);
        }
        claim
    }

    #[test]
    fn best_audio_only_localizes_a_competition_with_a_clear_voice_lead() {
        let at = Instant::now();
        for finish_first in [false, true] {
            for standby in [false, true] {
                for (level, expected) in [(0.08, true), (0.061, true), (0.04, false)] {
                    let arb = WakeArbiter::default();
                    let leader = voiced(&arb, "hall", at, 0.08);
                    let mut peer = Some(voiced(&arb, "living", at, level));
                    if finish_first {
                        let earlier = peer.take().unwrap().finish_capture(level, at, standby);
                        assert!(matches!(earlier.0, ArbitrationOutcome::Yielded { .. }));
                    }
                    let (winner, _, source) = leader.finish_capture(0.08, at, standby);
                    assert_eq!(winner, ArbitrationOutcome::Won);
                    assert!(!source.alone);
                    assert_eq!(
                        source.ambiguous, expected,
                        "{level} {finish_first} {standby}"
                    );
                    if let Some(last) = peer {
                        assert!(matches!(
                            last.finish(level, at),
                            ArbitrationOutcome::Yielded { .. }
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn each_competing_room_must_be_accounted_for_including_losses_and_withdrawals() {
        let at = Instant::now();
        for mode in ["solo", "clear", "drop", "quiet", "close", "unvoiced"] {
            let arb = WakeArbiter::default();
            let leader = voiced(&arb, "hall", at, 0.08);
            if mode != "solo" {
                let weak = voiced(&arb, "living", at, 0.02);
                let level = if mode == "close" { 0.07 } else { 0.02 };
                let peer = if mode == "unvoiced" {
                    arb.begin("cocina", at, 0.95, level)
                } else {
                    voiced(&arb, "cocina", at, level)
                };
                match mode {
                    "drop" => drop(peer),
                    "quiet" => peer.reject_silence(),
                    _ => assert!(matches!(
                        peer.finish(level, at),
                        ArbitrationOutcome::Yielded { .. }
                    )),
                }
                assert!(matches!(
                    weak.finish(0.02, at),
                    ArbitrationOutcome::Yielded { .. }
                ));
            }
            let (winner, _, source) = leader.finish_capture(0.08, at, true);
            assert_eq!(winner, ArbitrationOutcome::Won, "{mode}");
            assert_eq!(source.alone, mode == "solo");
            assert_eq!(
                source.ambiguous,
                !matches!(mode, "solo" | "clear"),
                "{mode}"
            );
        }
    }

    #[test]
    fn late_arrival_cannot_erase_a_third_room_from_an_open_election() {
        let at = Instant::now();
        let after = at + Duration::from_millis(640);
        for lab in [false, true] {
            for withdrawn in ["drop", "reject", "yield"] {
                for blocked in [false, true] {
                    let arb = if lab {
                        WakeArbiter::synthetic_group()
                    } else {
                        WakeArbiter::default()
                    };
                    let early = voiced(&arb, "cocina", at, 0.01);
                    let bridge = voiced(&arb, "hall", at, 0.03);
                    match withdrawn {
                        "drop" => drop(early),
                        "reject" => early.reject_endpoint(),
                        _ => assert!(matches!(
                            early.finish(0.01, at),
                            ArbitrationOutcome::Yielded { .. }
                        )),
                    }
                    let late = voiced(&arb, "living", after, 0.08);
                    if blocked {
                        bridge.observe_rms(0.25);
                        bridge.reject_silence();
                        let (outcome, pending, _) = late.finish_capture(0.08, after, true);
                        assert!(matches!(outcome, ArbitrationOutcome::Yielded { .. }));
                        assert!(
                            pending.is_none(),
                            "late three-room rescue {lab} {withdrawn}"
                        );
                    } else {
                        let (outcome, pending, source) = late.finish_capture(0.08, after, true);
                        assert_eq!(outcome, ArbitrationOutcome::Won);
                        assert!(
                            pending.is_none() && source.ambiguous && !source.alone,
                            "late inferred destination {lab} {withdrawn}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_delayed_wake_cannot_overrule_the_strongest_voice_already_held() {
        let at = Instant::now();
        let after = at + Duration::from_millis(800);
        let arb = WakeArbiter::default();
        let early = voiced(&arb, "cocina", at, 0.10);
        let bridge = arb.begin("hall", at, 0.8, 0.21);
        let (_, held, _) = early.finish_capture(0.10, at, true);
        let held = held.expect("two-room reservation");
        for _ in 0..3 {
            bridge.observe_frame(0.02, 0.8, 0.01);
        }
        let late = voiced(&arb, "living", after, 0.08);
        assert!(matches!(
            late.finish(0.08, after),
            ArbitrationOutcome::Yielded { .. }
        ));
        assert!(matches!(
            bridge.finish(0.02, after),
            ArbitrationOutcome::Yielded { .. }
        ));
        assert!(!matches!(
            held.poll(after, false),
            Some(ArbitrationOutcome::Won)
        ));
    }

    #[test]
    fn a_late_third_room_cannot_bypass_a_rejected_peak() {
        let at = Instant::now();
        let after = at + Duration::from_millis(800);
        for before in [true, false] {
            let arb = WakeArbiter::default();
            let mut peak = Some(arb.begin("cocina", at, 0.75, 0.27));
            let bridge = voiced(&arb, "hall", at, 0.025);
            if before {
                peak.take().unwrap().reject_silence();
            }
            let late = voiced(&arb, "living", after, 0.08);
            if let Some(peak) = peak {
                peak.reject_silence();
            }
            for c in [late, bridge] {
                let (decision, hold, _) = c.finish_capture(0.01, after, true);
                assert!(matches!(decision, ArbitrationOutcome::Yielded { .. }));
                assert!(hold.is_none());
            }
        }
    }

    #[test]
    fn a_retrigger_never_yields_to_its_own_past_voice() {
        let at = Instant::now();
        let after = at + Duration::from_millis(1300);
        let arb = WakeArbiter::default();
        let early = voiced(&arb, "cocina", at, 0.10);
        let bridge = arb.begin("hall", at, 0.8, 0.21);
        assert!(matches!(
            early.finish(0.10, at),
            ArbitrationOutcome::Yielded { .. }
        ));
        for _ in 0..3 {
            bridge.observe_frame(0.02, 0.8, 0.01);
        }
        let late = voiced(&arb, "cocina", after, 0.08);
        let (decision, hold, source) = late.finish_capture(0.08, after, true);
        assert_eq!(decision, ArbitrationOutcome::Won);
        assert!(source.ambiguous && hold.is_none());
        assert!(matches!(
            bridge.finish(0.02, after),
            ArbitrationOutcome::Yielded { .. }
        ));
    }

    #[test]
    fn a_completed_unvoiced_peer_cannot_displace_the_best_measured_voice() {
        // B's raw peak beats A, but A's normalized speech is stronger.
        // A quiet or loud C can finish a valid endpoint without sustaining
        // three consecutive VAD frames. It must not become a phantom winner.
        for silent_peak in [0.05, 0.11, 0.40] {
            for order in [
                [0, 1, 2],
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ] {
                let t = Instant::now();
                let arb = WakeArbiter::default();
                let a = voiced(&arb, "hall", t, 0.10);
                let b = arb.begin("living", t, 0.96, 0.30);
                for _ in 0..3 {
                    b.observe_frame(0.30, 0.90, 0.05);
                }
                let c = arb.begin("cocina", t, 0.88, silent_peak);
                let mut claims = [Some(a), Some(b), Some(c)];
                let mut winners = Vec::new();
                for i in order {
                    let (out, hold, source) =
                        claims[i].take().unwrap().finish_capture(0.0, t, true);
                    assert!(hold.is_none() && !source.alone);
                    if out == ArbitrationOutcome::Won {
                        winners.push(i);
                        assert!(source.ambiguous);
                    }
                }
                let expected = if silent_peak < 0.10 { vec![0] } else { vec![] };
                assert_eq!(winners, expected, "{order:?} peak {silent_peak}");
            }
        }
    }

    #[test]
    fn rejected_peak_cannot_promote_a_weaker_voice_by_endpoint_order() {
        // A third microphone has more analog gain but just half the sustained
        // signal relative to its room's noise. Neither speaker can be rescued
        // after a 3-room election blocked by an unvoiced peak.
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let t = Instant::now();
            let arb = WakeArbiter::default();
            let impact = arb.begin("hall", t, 0.95, 0.20);
            let leader = voiced(&arb, "cocina", t, 0.10);
            let other = arb.begin("living", t, 0.92, 0.25);
            for _ in 0..3 {
                other.observe_frame(0.25, 0.9, 0.05);
            }
            let mut claims = [Some(impact), Some(leader), Some(other)];
            for i in order {
                let c = claims[i].take().unwrap();
                if i == 0 {
                    c.reject_endpoint();
                } else {
                    let (result, reserve, _) = c.finish_capture(0.01, t, true);
                    assert!(
                        matches!(result, ArbitrationOutcome::Yielded { .. }),
                        "{order:?} at {i}"
                    );
                    assert!(reserve.is_none());
                }
            }
        }
    }

    #[test]
    fn deployment_never_rescues_a_three_room_election_even_with_a_clear_leader() {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let leader = voiced(&arb, "hall", t, 0.08);
        let impact = arb.begin("living", t, 0.92, 0.25);
        let peer = voiced(&arb, "cocina", t, 0.02);
        impact.reject_silence();
        for claim in [peer, leader] {
            assert!(matches!(
                claim.finish_or_wait(0.02, t),
                (ArbitrationOutcome::Yielded { .. }, None, false)
            ));
        }
    }

    #[test]
    fn group_releases_only_the_voice_leader_after_all_other_decisions_in_every_order() {
        for order in completion_orders() {
            for count in [3, 4] {
                let t = Instant::now();
                let arb = WakeArbiter::synthetic_group();
                let mut claims = [
                    Some(voiced(&arb, "escritorio", t, 0.09)),
                    Some(arb.begin("living", t, 0.92, 0.35)),
                    Some(voiced(&arb, "hall", t, 0.04)),
                    (count == 4).then(|| voiced(&arb, "cocina", t, 0.023)),
                ];
                let mut held: Option<PendingWake> = None;
                let mut left = count;
                for i in order {
                    let Some(c) = claims[i].take() else { continue };
                    left -= 1;
                    if i == 1 {
                        c.reject_silence();
                    } else {
                        let (out, candidate, alone) = c.finish_or_wait(0.02, t);
                        assert!(matches!(out, ArbitrationOutcome::Yielded { .. }) && !alone);
                        assert_eq!(candidate.is_some(), i == 0, "{order:?}");
                        if candidate.is_some() {
                            held = candidate;
                        }
                    }
                    if let Some(r) = &held {
                        assert_eq!(
                            r.poll(t, false),
                            (left == 0).then_some(ArbitrationOutcome::Won)
                        );
                    }
                }
                let late = arb.begin("hall", t, 1., 1.);
                assert!(matches!(
                    late.finish_or_wait(1., t),
                    (ArbitrationOutcome::Yielded { .. }, None, false)
                ));
            }
        }
    }

    #[test]
    fn group_never_loses_its_normalized_leader_to_absolute_gain_while_waiting() {
        for begin in completion_orders() {
            for order in completion_orders() {
                for impact in [0.04, 0.06] {
                    let t = Instant::now();
                    let arb = WakeArbiter::synthetic_group();
                    let mut claims: [Option<WakeClaim>; 3] = [None, None, None];
                    for n in begin.into_iter().filter(|&v| v < 3) {
                        let level = [0.03, 0.05, impact][n];
                        let room = ["hall", "cocina", "living"][n];
                        let c = arb.begin(room, t, 0.9, level);
                        if n != 2 {
                            for _ in 0..3 {
                                c.observe_frame(level, 0.9, [0.0075, 0.025][n]);
                            }
                        }
                        claims[n] = Some(c);
                    }
                    let mut held = None;
                    for n in order.into_iter().filter(|&v| v < 3) {
                        let c = claims[n].take().unwrap();
                        if n == 2 {
                            c.reject_silence();
                        } else {
                            let (out, deferred, _) = c.finish_or_wait(0.01, t);
                            assert!(
                                matches!(out, ArbitrationOutcome::Yielded { .. }),
                                "{begin:?} {order:?} {impact}"
                            );
                            assert_eq!(deferred.is_some(), n == 0, "{begin:?} {order:?} {impact}");
                            if deferred.is_some() {
                                held = deferred;
                            }
                        }
                    }
                    assert_eq!(held.unwrap().poll(t, false), Some(ArbitrationOutcome::Won));
                }
            }
        }
    }

    #[test]
    fn loss_of_a_third_microphone_immediately_cancels_while_the_blocker_is_active() {
        let t = Instant::now();
        let arb = WakeArbiter::synthetic_group();
        let leader = voiced(&arb, "hall", t, 0.08);
        let blocker = arb.begin("living", t, 0.95, 0.25);
        let other = voiced(&arb, "escritorio", t, 0.025);
        let held = leader.finish_or_wait(0.03, t).1.unwrap();
        drop(other);
        assert!(matches!(
            held.poll(t, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        blocker.reject_silence();
    }

    #[test]
    fn unproved_group_cannot_open_the_two_room_fallback() {
        for event in [
            "gap",
            "near_tie",
            "two_silent",
            "incomplete",
            "repeat_room",
            "unvoiced",
            "distant",
        ] {
            let t = Instant::now();
            let arb = WakeArbiter::synthetic_group();
            let leader = voiced(&arb, "hall", t, 0.08);
            let blocker = arb.begin("living", t, 0.94, 0.25);
            let other = voiced(
                &arb,
                if event == "repeat_room" {
                    "hall"
                } else {
                    "cocina"
                },
                if event == "distant" {
                    t + Duration::from_millis(1501)
                } else {
                    t
                },
                match event {
                    "near_tie" => 0.07,
                    "unvoiced" | "two_silent" => 0.,
                    _ => 0.03,
                },
            );
            match event {
                "gap" => drop(other),
                "incomplete" => other.reject_endpoint(),
                "two_silent" => other.reject_silence(),
                _ => {
                    let _ = other.finish_or_wait(0., t);
                }
            }
            blocker.reject_silence();
            let (result, pending, alone) = leader.finish_or_wait(0., t);
            assert!(
                matches!(result, ArbitrationOutcome::Yielded { .. }),
                "{event}"
            );
            assert!(!alone && pending.is_none(), "{event}");
        }
    }

    #[test]
    fn late_voice_or_an_interrupted_group_never_releases_the_held_clip() {
        for event in [
            "gap",
            "muted",
            "incomplete",
            "stronger",
            "tie",
            "superseded",
            "timeout",
            "new",
        ] {
            let t = Instant::now();
            let arb = WakeArbiter::synthetic_group();
            let leader = voiced(&arb, "hall", t, 0.08);
            let blocker = arb.begin("living", t, 0.95, 0.25);
            let other = voiced(&arb, "escritorio", t, 0.025);
            let held = leader.finish_or_wait(0.03, t).1.unwrap();
            if event == "new" {
                drop(arb.begin("cocina", t, 0.7, 0.05));
            }
            if matches!(event, "stronger" | "tie") {
                for _ in 0..3 {
                    other.observe_frame(if event == "tie" { 0.08 } else { 0.12 }, 0.9, 0.01);
                }
            }
            if event == "gap" {
                drop(other);
            } else {
                let _ = other.finish_or_wait(0.02, t);
            }
            match event {
                "incomplete" => blocker.reject_endpoint(),
                "muted" => drop(blocker),
                _ => blocker.reject_silence(),
            }
            let now = if event == "timeout" {
                t + RESERVE_WINDOW
            } else {
                t
            };
            assert!(
                matches!(
                    held.poll(now, event == "superseded"),
                    Some(ArbitrationOutcome::Yielded { .. })
                ),
                "{event}"
            );
        }
    }

    #[test]
    fn all_orders_of_four_completed_rooms_publish_only_one() {
        let rooms = ["escritorio", "hall", "living", "cocina"];
        for order in completion_orders() {
            let t = Instant::now();
            let arb = WakeArbiter::default();
            let claims =
                rooms.map(|s| Some(arb.begin(s, t, 0.88, if s == "living" { 0.4 } else { 0.02 })));
            assert_only_winner(claims, order, 2, t);
        }
    }

    #[tokio::test]
    async fn guarded_witness_respects_same_room_proof_and_invalidates_other_room_proof() {
        let base = Instant::now() - Duration::from_secs(2);
        let arb = WakeArbiter::default();
        // Same-room voiced witness must never block that room's own multi-rate proof.
        arb.note_guarded_wake(
            "escritorio",
            FrameTime::new(base, base).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [6., 6.],
            0.,
        );
        let own = arb
            .quiet_proof_for(
                Some("escritorio"),
                base + Duration::from_millis(80),
                Duration::ZERO,
            )
            .expect("same-room guarded witness must allow own quiet_proof");
        assert!(own.current());
        assert!(
            arb.quiet_proof_for(
                Some("hall"),
                base + Duration::from_millis(80),
                Duration::ZERO
            )
            .is_none()
        );
        // Silent guarded pulse in another room must not block quiet_proof.
        let arb_silent = WakeArbiter::default();
        let proof_ok = arb_silent
            .quiet_proof_for(Some("escritorio"), base, Duration::ZERO)
            .unwrap()
            .with_capture(FrameTime::new(base, base).in_epoch(1));
        arb_silent.note_guarded_wake(
            "living",
            FrameTime::new(
                base + Duration::from_millis(80),
                base + Duration::from_millis(80),
            )
            .in_epoch(1),
            0.002,
            0.05,
            0.0036,
            [0., 0.],
            0.,
        );
        assert!(proof_ok.current());
        // Voiced guarded witness appearing *after* proof issuance invalidates both current() and send_if_current().
        let arb_late = WakeArbiter::default();
        let proof_late = arb_late
            .quiet_proof_for(Some("escritorio"), base, Duration::ZERO)
            .unwrap()
            .with_capture(FrameTime::new(base, base).in_epoch(1));
        assert!(proof_late.current());
        arb_late.note_guarded_wake(
            "living",
            FrameTime::new(
                base + Duration::from_millis(80),
                base + Duration::from_millis(80),
            )
            .in_epoch(1),
            0.06,
            0.95,
            0.01,
            [6., 6.],
            0.,
        );
        assert!(!proof_late.current());
        assert!(
            proof_late
                .send_if_current("escritorio", 1, || Ok::<_, ()>(()))
                .is_none()
        );
    }

    #[test]
    fn guarded_witness_does_not_stretch_over_silence_and_survives_for_late_overlapping_winner() {
        let t = Instant::now();
        let arb = WakeArbiter::default();
        // Short voiced witness at t..t+80ms followed by silence must NOT affect a later command at t+2.0s.
        arb.note_guarded_wake(
            "living",
            FrameTime::new(t, t).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [6., 6.],
            0.,
        );
        for i in 1..=10 {
            let at = t + Duration::from_millis(i * 80);
            let open = arb.observe_guarded_frame(
                "living",
                FrameTime::new(at, at).in_epoch(1),
                0.002,
                0.05,
                0.01,
            );
            assert_eq!(open, i < 10);
        }
        let later = t + Duration::from_secs(2);
        let claim = arb.begin_with_floor(
            "hall",
            FrameTime::new(later, later).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        for _ in 0..3 {
            claim.observe_frame(0.024, 0.95, 0.01);
        }
        let (outcome, _, source, _) =
            claim.finish_recording(0.024, FrameTime::new(later, later).in_epoch(1), true);
        assert_eq!(outcome, ArbitrationOutcome::Won);
        assert_eq!(
            source,
            SourceEvidence {
                alone: true,
                ambiguous: false
            }
        );

        // Voice extending to t+2.5s must still restrict an overlapping winner finishing at t+7.5s.
        let arb2 = WakeArbiter::default();
        arb2.note_guarded_wake(
            "living",
            FrameTime::new(t, t).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [0., 0.],
            0.,
        );
        for i in 1..=31 {
            let at = t + Duration::from_millis(i * 80);
            assert!(arb2.observe_guarded_frame(
                "living",
                FrameTime::new(at, at).in_epoch(1),
                0.06,
                0.95,
                0.01
            ));
        }
        let start = t + Duration::from_millis(2_400);
        let late_end = t + Duration::from_millis(7_500);
        let winner = arb2.begin_with_floor(
            "hall",
            FrameTime::new(start, start).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        for _ in 0..3 {
            winner.observe_frame(0.024, 0.95, 0.01);
        }
        let (outcome, _, source, _) =
            winner.finish_recording(0.024, FrameTime::new(late_end, late_end).in_epoch(1), true);
        assert_eq!(outcome, ArbitrationOutcome::Won);
        assert_eq!(
            source,
            SourceEvidence {
                alone: false,
                ambiguous: true
            }
        );

        // After RETENTION_WINDOW past the last voice, witness is pruned.
        let expired =
            t + Duration::from_millis(2_480) + RETENTION_WINDOW + Duration::from_millis(1);
        let after = arb2.begin_with_floor(
            "hall",
            FrameTime::new(expired, expired).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        let (_, _, source, _) =
            after.finish_recording(0.024, FrameTime::new(expired, expired).in_epoch(1), true);
        assert_eq!(
            source,
            SourceEvidence {
                alone: true,
                ambiguous: false
            }
        );
    }

    #[test]
    fn guarded_witness_enforces_epoch_gap_break_and_overflow_bounds() {
        let t = Instant::now();
        // Epoch isolation.
        let arb_epoch = WakeArbiter::default();
        arb_epoch.note_guarded_wake(
            "living",
            FrameTime::new(t, t).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [6., 6.],
            0.,
        );
        let c = arb_epoch.begin_with_floor(
            "hall",
            FrameTime::new(t, t).in_epoch(2),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        let (_, _, src, _) = c.finish_recording(0.024, FrameTime::new(t, t).in_epoch(2), true);
        assert_eq!(
            src,
            SourceEvidence {
                alone: true,
                ambiguous: false
            }
        );

        // Gap > 160ms closes open witness before forming a fake triple.
        let arb_gap = WakeArbiter::default();
        arb_gap.note_guarded_wake(
            "living",
            FrameTime::new(t, t).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [0., 6.],
            0.,
        );
        let after_gap = t + Duration::from_millis(240);
        assert!(!arb_gap.observe_guarded_frame(
            "living",
            FrameTime::new(after_gap, after_gap).in_epoch(1),
            0.06,
            0.95,
            0.01
        ));
        let c = arb_gap.begin_with_floor(
            "hall",
            FrameTime::new(t, t).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        let (_, _, src, _) = c.finish_recording(
            0.024,
            FrameTime::new(after_gap, after_gap).in_epoch(1),
            true,
        );
        assert_eq!(
            src,
            SourceEvidence {
                alone: true,
                ambiguous: false
            }
        );

        // break_guarded_run prevents bridging a capture gap into a fake triple.
        let arb_break = WakeArbiter::default();
        arb_break.note_guarded_wake(
            "living",
            FrameTime::new(t, t).in_epoch(1),
            0.06,
            0.95,
            0.01,
            [0., 6.],
            0.,
        );
        arb_break.break_guarded_run("living", 1);
        assert!(
            !arb_break.observe_guarded_frame(
                "living",
                FrameTime::new(t + Duration::from_millis(80), t + Duration::from_millis(80))
                    .in_epoch(1),
                0.06,
                0.95,
                0.01
            )
        );
        let c = arb_break.begin_with_floor(
            "hall",
            FrameTime::new(t, t).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        let (_, _, src, _) = c.finish_recording(0.024, FrameTime::new(t, t).in_epoch(1), true);
        assert_eq!(
            src,
            SourceEvidence {
                alone: true,
                ambiguous: false
            }
        );

        // Repeated silent pulses never exhaust REPLACEMENT_LIMIT or trigger overflow.
        let arb_sil = WakeArbiter::default();
        for i in 0..24u64 {
            let at = t + Duration::from_millis(i * 400);
            arb_sil.note_guarded_wake(
                "living",
                FrameTime::new(at, at).in_epoch(1),
                0.002,
                0.05,
                0.01,
                [0., 0.],
                0.,
            );
        }
        assert!(
            arb_sil
                .state
                .lock()
                .unwrap()
                .guarded_overflow_until
                .is_none()
        );

        // 17th voiced witness overflows fail-closed and recovers once expired.
        let arb_ov = WakeArbiter::default();
        for i in 0..=REPLACEMENT_LIMIT {
            arb_ov.note_guarded_wake(
                &format!("r{i}"),
                FrameTime::new(t, t).in_epoch(1),
                0.06,
                0.95,
                0.01,
                [6., 6.],
                0.,
            );
        }
        assert!(
            arb_ov
                .quiet_proof_for(Some("other"), t, Duration::ZERO)
                .is_none()
        );
        let c = arb_ov.begin_with_floor(
            "other",
            FrameTime::new(t, t).in_epoch(1),
            0.72,
            0.024,
            [0., 0.],
            1.,
        );
        let (_, _, src, _) = c.finish_recording(0.024, FrameTime::new(t, t).in_epoch(1), true);
        assert_eq!(
            src,
            SourceEvidence {
                alone: false,
                ambiguous: true
            }
        );
        let after_exp = t + RETENTION_WINDOW + Duration::from_millis(1);
        assert!(
            arb_ov
                .quiet_proof_for(Some("other"), after_exp, Duration::ZERO)
                .is_some()
        );
    }
}
