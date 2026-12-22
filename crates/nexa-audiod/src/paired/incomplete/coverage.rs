//! Optional operational counts on a private grant. There is no path from
//! these values to a recording, a detector decision or a public snapshot.
use super::super::{Hub, Witness};
use super::{AmbientStamp, Arc, Duration, Mutex, Permit, Registration, Weak, watch};
use crate::channel_comparison::{Floor, Frame, Totals};
use crate::grpc::AmbientDemand;
use crate::runtime::{AmbientStep, PrimaryStep, reset::LiveWindow};
use nexa_proto::v1::{CaptureControlStatus, PrivateWakeCoverage};

mod ambient;
mod floor;
mod peer;
mod starts;

#[cfg(test)]
mod private_probe_veto;
#[cfg(test)]
mod tests;

#[derive(Clone)]
pub(in crate::paired) struct Scope {
    listener: Witness,
    state: watch::Receiver<CaptureControlStatus>,
}

impl Scope {
    pub(in crate::paired) fn new(
        listener: Witness,
        state: watch::Receiver<CaptureControlStatus>,
    ) -> Self {
        Self { listener, state }
    }

    pub(super) fn witnesses(&self, state: &watch::Receiver<CaptureControlStatus>) -> bool {
        self.state.same_channel(state) && self.listener.live()
    }

    fn live(&self, epoch: u64) -> bool {
        let running = {
            let state = self.state.borrow();
            !state.ingress_sealed && crate::capture_seal::running_epoch(&state) == Some(epoch)
        };
        running && self.state.has_changed().is_ok() && self.listener.live()
    }
}

impl Permit {
    fn comparator_active(&self) -> bool {
        // A capture-state writer can delay live(). Check both clocks, the
        // room and grant ownership after the last potentially blocking read.
        self.grant
            .capture_epoch
            .is_some_and(|epoch| self.scope.as_ref().is_some_and(|scope| scope.live(epoch)))
            && !self.tx.is_closed()
            && self.valid()
    }

    fn requested(&self, demand: &mut watch::Receiver<AmbientDemand>, generation: u64) -> bool {
        // Never hold one watch while reading another. A subscription update
        // during the second check censors just this observation.
        let current = demand.borrow_and_update().generation();
        current == Some(generation)
            && self.comparator_active()
            && matches!(demand.has_changed(), Ok(false))
    }
}

// Neither inference nor the diagnostic RPC may contend with an incomplete
// clip, a grant renewal or the paired-channel try_lock during publication.
// One independent weak link per physical source. A busy link can lose a
// measurement only. Revocation of the underlying permit is unconditional.
#[derive(Clone, Default)]
pub(super) struct Tap(Arc<Mutex<Weak<Permit>>>);

impl Tap {
    pub(super) fn refresh(&self, grant: &Arc<Permit>) {
        if let Ok(mut link) = self.0.try_lock() {
            *link = Arc::downgrade(grant);
        }
    }

    pub(super) fn read(&self) -> Option<Weak<Permit>> {
        Some(self.0.try_lock().ok()?.clone())
    }
}

#[derive(Default)]
pub(in crate::paired) struct Directory([Mutex<Tap>; super::ROOMS.len()]);

impl Directory {
    fn entry(&self, room: &str) -> Option<&Mutex<Tap>> {
        self.0.get(super::ROOMS.iter().position(|id| *id == room)?)
    }

    pub(in crate::paired) fn replace(&self, room: &str, reader: &super::Reader) {
        // Once per physical registration. The getter clones the link and
        // releases this guard before checking any grant or status.
        if let Some(entry) = self.entry(room)
            && let Ok(mut link) = entry.lock()
        {
            *link = reader.1.clone();
        }
    }

    fn read(&self, room: &str) -> Option<Arc<Permit>> {
        let tap = self.entry(room)?.try_lock().ok()?.clone();
        tap.read()?.upgrade()
    }
}

const WARM: u8 = 32;
const QUIET: u8 = 12;
const BLOCK: u64 = 750;
const HORIZON: Duration = Duration::from_secs(6 * 60 * 60);

#[derive(Default)]
pub(super) struct Meter {
    start: Option<(u64, AmbientStamp)>,
    last: Option<Position>,
    warm: u8,
    totals: PrivateWakeCoverage,
    closed: Option<PrivateWakeCoverage>,
    group: u8,
    left_missing: bool,
    quiet: u8,
    starts: starts::Meter,
    ambient: ambient::Tracker,
    floor: floor::Meter,
    reset: Option<Arc<std::sync::OnceLock<peer::CompletedReset>>>,
}

#[derive(Clone, Copy)]
pub(crate) struct Position {
    pub(crate) span: u64,
    pub(crate) number: u64,
    pub(crate) bound: AmbientStamp,
}

impl Meter {
    fn current(&self, generation: u64, now: AmbientStamp) -> bool {
        self.start.is_some_and(|(active, start)| {
            generation == active
                && now
                    .at
                    .checked_duration_since(start.at)
                    .is_some_and(|elapsed| elapsed < HORIZON)
                && now
                    .unix_ms
                    .checked_sub(start.unix_ms)
                    .is_some_and(|ms| u128::from(ms) < HORIZON.as_millis())
        })
    }

    fn contiguous(&self, p: Position) -> bool {
        self.last.is_some_and(|last| {
            last.span == p.span
                && last.number.checked_add(1) == Some(p.number)
                && p.bound.accepts(last.bound)
        })
    }

    fn ready(&self, generation: u64, p: Position) -> bool {
        self.current(generation, p.bound) && self.contiguous(p) && self.warm == WARM
    }

    fn close(&mut self, right_missing: bool) {
        let partial = self.left_missing || right_missing;
        self.left_missing = false;
        let t = &mut self.totals;
        let observed = match (std::mem::take(&mut self.group), partial) {
            (1, false) => &mut t.primary_alone,
            (2, false) => &mut t.probe_alone,
            (3, false) => &mut t.together,
            (1, true) => &mut t.censored_primary,
            (2, true) => &mut t.censored_probe,
            (3, true) => &mut t.censored_both,
            _ => return,
        };
        *observed = observed.saturating_add(1);
    }

    #[cfg(test)]
    pub(super) fn advance(&mut self, generation: u64, p: Position, pair: Option<(bool, bool)>) {
        self.observe(generation, p, pair, PrimaryStep::Idle, false);
    }

    #[cfg(test)]
    fn observe(
        &mut self,
        generation: u64,
        p: Position,
        pair: Option<(bool, bool)>,
        step: PrimaryStep,
        low: bool,
    ) {
        self.measure(generation, p, pair, step, low, None);
    }

    #[cfg(test)]
    fn measure(
        &mut self,
        generation: u64,
        p: Position,
        pair: Option<(bool, bool)>,
        step: PrimaryStep,
        low: bool,
        floor: Option<(Floor, Option<Frame>)>,
    ) -> Option<(floor::Band, Totals)> {
        self.measure_route(generation, p, pair, (step, low, None), floor)
    }

    fn measure_route(
        &mut self,
        generation: u64,
        p: Position,
        pair: Option<(bool, bool)>,
        (step, low, previous): (PrimaryStep, bool, Option<AmbientStep>),
        floor: Option<(Floor, Option<Frame>)>,
    ) -> Option<(floor::Band, Totals)> {
        if !self.current(generation, p.bound) {
            *self = Self {
                start: Some((generation, p.bound)),
                ..Self::default()
            };
        }
        // A new generation or horizon above discards the old ticket first.
        // Only the owner collecting this frame can advance the current block.
        self.collect_reset();
        if !self.contiguous(p) {
            self.floor.gap();
            self.ambient.gap();
            self.warm = 0;
            self.quiet = 0;
            self.close(true);
            self.starts.interrupt();
        }
        self.last = Some(p);
        if self.warm < WARM {
            self.warm += 1;
            return None;
        }
        let Some((primary, probe)) = pair else {
            self.floor.gap();
            self.ambient.gap();
            self.close(true);
            self.starts.interrupt();
            self.quiet = 0;
            self.warm = 0;
            return None;
        };
        let t = &mut self.totals;
        let add = |n: &mut u64, matched| *n = n.saturating_add(u64::from(matched));
        add(&mut t.measured_frames, true);
        add(&mut t.primary_frames, primary);
        add(&mut t.probe_frames, probe);
        add(&mut t.both_frames, primary && probe);
        self.starts.observe(primary, step, low);
        self.ambient.observe(previous);
        let interval = self.floor.interval(floor);
        let bits = u8::from(primary) | (u8::from(probe) << 1);
        if bits != 0 {
            if self.group == 0 {
                self.left_missing = self.quiet < QUIET;
            }
            self.group |= bits;
            self.quiet = 0;
        } else if self.quiet < QUIET {
            self.quiet += 1;
            if self.quiet == QUIET {
                self.close(false);
            }
        }
        if self.totals.measured_frames.is_multiple_of(BLOCK) {
            self.closed = Some(PrivateWakeCoverage {
                starts: Some(self.starts.totals),
                ambient: Some(self.ambient.totals),
                channel_floor: Some(self.floor.totals),
                ..self.totals
            });
        }
        interval
    }
}

/// Unforgeable outside the capture pipeline. A head can only be called
/// inside a warmed, still-live permit and returns one bit, never a score.
pub struct PrivateProbe {
    grant: Weak<Permit>,
    demand: watch::Receiver<AmbientDemand>,
    generation: u64,
    position: Position,
    ready: bool,
    previous_ambient: Option<AmbientStep>,
}

impl std::fmt::Debug for PrivateProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PrivateProbe(..)")
    }
}

impl PrivateProbe {
    pub(crate) fn after_ambient(mut self, previous: Option<AmbientStep>) -> Self {
        self.previous_ambient = previous;
        self
    }

    fn permit(&self) -> Option<Arc<Permit>> {
        let p = self.grant.upgrade()?;
        (p.requested(&mut self.demand.clone(), self.generation)
            && AmbientStamp::now().accepts(self.position.bound))
        .then_some(p)
    }

    pub(crate) fn active(&self) -> bool {
        self.ready && self.permit().is_some()
    }

    #[cfg(test)]
    pub(crate) fn finish(self, stamp: Option<AmbientStamp>, primary: f32, probe: Option<bool>) {
        self.finish_frame(stamp, primary, probe, PrimaryStep::Idle, false, None);
    }

    #[cfg(test)]
    pub(crate) fn finish_frame(
        self,
        stamp: Option<AmbientStamp>,
        primary: f32,
        probe: Option<bool>,
        step: PrimaryStep,
        low: bool,
        floor: Option<(Floor, Frame, &Registration)>,
    ) {
        self.finish_observation(
            stamp,
            primary,
            probe,
            step,
            low,
            floor.map(|(a, b, c)| (a, b, c, None)),
        );
    }

    pub(crate) fn finish_observation(
        self,
        stamp: Option<AmbientStamp>,
        primary: f32,
        probe: Option<bool>,
        step: PrimaryStep,
        low: bool,
        floor: Option<(Floor, Frame, &Registration, Option<LiveWindow<'_>>)>,
    ) {
        let Some(actual) = stamp else { return };
        let expected = self.position.bound;
        if actual.at != expected.at
            || actual.unix_ms != expected.unix_ms
            || !(0.0..=1.0).contains(&primary)
        {
            return;
        }
        let Some(grant) = self.permit() else { return };
        let Ok(mut meter) = grant.coverage.try_lock() else {
            return;
        };
        let pair = probe.filter(|_| self.ready).map(|p| (primary >= 0.40, p));
        let observation = floor
            .map(|(level, frame, source, _)| (level, source.hub.peer.is_some().then_some(frame)));
        let interval = meter.measure_route(
            self.generation,
            self.position,
            pair,
            (step, low, self.previous_ambient),
            observation,
        );
        // Resolve before releasing the meter. A later capture or the end
        // of this block must not shift the evidence used for a slow peer.
        let live = interval.and_then(|(band, _)| meter.floor.live_in(band));
        drop(meter);
        if let (Some((band, totals)), Some((_, _, source, window))) = (interval, floor) {
            source.try_peer(self, band, totals, live, window);
        }
    }
}

impl Registration {
    pub(crate) fn probe(
        &self,
        p: Position,
        epoch: u64,
        generation: u64,
        demand: &watch::Receiver<AmbientDemand>,
    ) -> Option<PrivateProbe> {
        let grant = self.incomplete.1.read()?;
        let permit = grant.upgrade()?;
        let mut demand = demand.clone();
        if permit.grant.capture_epoch != Some(epoch)
            || p.bound.at <= permit.opened.at
            || p.bound.source_bound_ms <= permit.opened.unix_ms.max(permit.grant.since_unix_ms)
            || p.bound.source_bound_ms > p.bound.unix_ms
            || !p.bound.same_clock(permit.opened)
            || !permit.requested(&mut demand, generation)
        {
            return None;
        }
        let ready = permit.coverage.try_lock().ok()?.ready(generation, p);
        Some(PrivateProbe {
            grant,
            previous_ambient: None,
            position: p,
            ready,
            demand,
            generation,
        })
    }
}

impl Hub {
    pub(crate) fn coverage(
        &self,
        room: &str,
        epoch: u64,
        generation: u64,
    ) -> Option<PrivateWakeCoverage> {
        let permit = self.diagnostics.read(room)?;
        if permit.grant.capture_epoch != Some(epoch) || !permit.comparator_active() {
            return None;
        }
        let now = AmbientStamp::now();
        let meter = permit.coverage.try_lock().ok()?;
        if !meter.current(generation, now) || !now.accepts(meter.last?.bound) {
            return None;
        }
        meter.closed
    }
}

pub(super) fn new_meter(previous: Option<&super::Owner>) -> Arc<Mutex<Meter>> {
    previous.map(|p| p.0.coverage.clone()).unwrap_or_default()
}
