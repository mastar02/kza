//! Real HF20 grant, ring, nonblocking slot, checks and final acceptance.
//! Inject the same low-band selector as HF20 for the cost experiment. The
//! arbitrary grid amplitudes are not observations of band membership.
use super::*;
use tokio::sync::Barrier;
use tokio::task::JoinSet;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Condition {
    Identity,
    Levels,
    NoPeer,
    // Producer clock displacements [monotonic, wall] after the given frame.
    Backdate { after: usize, ms: [u64; 2] },
    Short,
    // Date all 25 synthetic frames 500 ms back within the live grant.
    // The worker is already late at entry, not interrupted mid-model.
    Expired,
    ClosedDuringWake,
}

#[derive(Clone, Copy)]
pub(super) enum Readers<'a> {
    Serial(&'a [Wake]),
    Scoped {
        readers: &'a [Wake],
        vad_checks: usize,
    },
}

#[derive(Default)]
pub(super) struct Load {
    active: AtomicUsize,
    pub peak: AtomicUsize,
}

#[derive(Default)]
pub(super) struct Trace {
    pub vad: Vec<Duration>,
    pub oww: Vec<Duration>,
    pub scoped: Vec<parallel::Timing>,
    pub stopped: bool,
    pub mismatch: bool,
    // Diagnostic controls only: attached frames and first mark still current at join.
    pub seals: Option<(usize, bool)>,
    pub voice: [Option<bool>; 2],
    pub wake: [Option<bool>; 2],
}

pub(super) struct Trial {
    pub prep: Duration,
    pub elapsed: Duration,
    pub worker: bool,
    pub observed: bool,
    pub trace: Trace,
    pub peer: bool,
    pub pair: bool,
    pub index: usize,
}

impl Trial {
    // Results from inside a callback are tentative. Even two successful
    // callbacks cannot stand in for the real worker's final permit check.
    pub fn complete(&self, extra: bool) -> bool {
        self.worker
            && self.observed
            && self.peer
            && self.pair
            && self.trace.vad.len() == 2
            && self.trace.voice.iter().all(Option::is_some)
            && self.trace.oww.len() == usize::from(extra) * 2
            && !self.trace.stopped
            && !self.trace.mismatch
            && (!extra || self.trace.wake.iter().all(Option::is_some))
    }
}

pub(super) fn observer(
    study: &Study,
    indices: [usize; 2],
    extra: Option<Wake>,
    scoped: bool,
    record: Arc<Mutex<Trace>>,
    load: Arc<Load>,
) -> Arc<PeerMeter> {
    let expected = indices.map(|i| {
        (
            digest(&SHA256, study.raw(i)),
            study.expected_voice(i),
            study.reference[i],
        )
    });
    let vad = study.vad.clone();
    Arc::new(move |pcm, valid| {
        let mut trace = record.try_lock().unwrap();
        if scoped && (trace.stopped || !valid()) {
            trace.stopped = true;
            return None;
        }
        let index = if scoped {
            trace.scoped.len()
        } else {
            trace.vad.len()
        };
        assert!(index < expected.len(), "unexpected third callback");
        let (pin, voice, wake) = &expected[index];
        assert!(digest(&SHA256, pcm).as_ref() == pin.as_ref());
        let busy = load.active.fetch_add(1, SeqCst) + 1;
        load.peak.fetch_max(busy, SeqCst);
        if scoped {
            assert!(busy <= 4, "too many scoped observers");
            let read = parallel::measure(pcm, valid, vad.as_ref(), extra.as_ref().unwrap());
            load.active.fetch_sub(1, SeqCst);
            let Some(read) = read else {
                trace.stopped = true;
                return None;
            };
            trace.vad.extend(read.timing.vad);
            trace.oww.extend(read.timing.wake);
            trace.scoped.push(read.timing);
            // Retain timing for attempts, never tentative evidence after
            // revocation between the scope's check and observer return.
            if read.stopped || !valid() {
                trace.stopped = true;
                return None;
            }
            trace.voice[index] = read.voice;
            trace.mismatch |= read.voice.is_some_and(|bit| bit != *voice);
            trace.mismatch |= read.scores.as_ref().is_some_and(|v| v != wake);
            trace.wake[index] = read.scores.as_ref().map(crossed);
            return read.voice;
        }
        let begin = Instant::now();
        let decision = vad(pcm, valid);
        trace.vad.push(begin.elapsed());
        trace.mismatch |= decision.is_some_and(|bit| bit != *voice);
        trace.voice[index] = decision;
        // Charge OWW here, before dropping this side's existing plaintext.
        // This can delay even peer credit. Measure losses against Silero alone.
        if let Some(lock) = extra.as_ref().filter(|_| decision.is_some() && valid()) {
            let begin = Instant::now();
            let result = cold(lock.try_lock().unwrap().as_mut(), pcm, valid);
            trace.oww.push(begin.elapsed());
            trace.mismatch |= result.as_ref().is_some_and(|v| v != wake);
            trace.wake[index] = result.as_ref().map(crossed);
        }
        load.active.fetch_sub(1, SeqCst);
        trace.stopped |= !valid();
        decision
    })
}

struct Room {
    input: InputFrames,
    indices: [usize; 2], // callback order, peer then active
    side: usize,
    record: Arc<Mutex<Trace>>,
}

impl Room {
    async fn measure(self, study: Arc<Study>, barrier: Arc<Barrier>, case: Condition) -> Trial {
        let Self {
            mut input,
            indices: [peer, index],
            side,
            record,
        } = self;
        let expired = case == Condition::Expired;
        let warm = prior(if expired { 500 } else { 0 });
        input.frames(32, false, warm);
        let demand = input.demand.subscribe();
        let mut history = ResetFixture::default();
        let mut mono = Zeroizing::new([0.; N]);
        let mut stereo = Zeroizing::new([[0i16; 2]; N]);
        let mut mark = None;
        let mut first = None;
        let mut sealed_frames = 0;
        for i in 0..FRAMES {
            for (j, pair) in stereo.iter_mut().enumerate() {
                let k = 2 * (i * N + j);
                for (slot, id) in [(side, index), (1 - side, peer)] {
                    pair[slot] = i16::from_le_bytes(study.raw(id)[k..k + 2].try_into().unwrap());
                }
                mono[j] = f32::from(pair[side]) / 32768.;
            }
            let ticket = input
                .tx
                .stereo_snapshot((case != Condition::NoPeer || i != 9).then_some(0));
            input
                .tx
                .try_push_compared(&*mono, stereo.as_flattened(), side, ticket)
                .unwrap();
            assert_eq!(input.rx.try_read(&mut *mono), N);
            let frame = input.rx.take_channels(Some(GENERATION)).unwrap();
            // Inspect only the diagnostic controls, outside the timed work.
            if matches!(case, Condition::NoPeer | Condition::Backdate { .. }) {
                let stamp = crate::channel_comparison::Totals::default()
                    .append(frame, N)
                    .unwrap()
                    .ring_mark();
                sealed_frames += usize::from(stamp.is_some());
                if i == 0 {
                    first = stamp;
                }
                if let Condition::Backdate { after, ms } = case
                    && i + 1 == after
                {
                    let [monotonic, wall] = ms.map(Duration::from_millis);
                    input.source.hub.sources.lock().unwrap()[&input.source.room]
                        .ring
                        .backdate_refresh_for_test(monotonic, wall);
                }
            }
            if i + 1 == FRAMES {
                barrier.wait().await;
            }
            let bound = if expired { warm } else { AmbientStamp::now() };
            let probe = input.probe(bound, &demand).unwrap();
            assert!(probe.active());
            let p = Position {
                number: input.number,
                span: 1,
                bound,
            };
            let peak = study.peaks[index][i];
            let window = if i == 0 && case == Condition::Short {
                None
            } else {
                history.push(p, frame.classify(peak, false), &mono)
            };
            assert_eq!(
                window.is_some(),
                i + 1 == FRAMES && case != Condition::Short
            );
            probe.finish_observation(
                Some(bound),
                0.,
                Some(false),
                PrimaryStep::Idle,
                true,
                Some((
                    frame.floor(true),
                    frame.with_private_activity(peak, false),
                    &input.source,
                    window,
                )),
            );
            mark = Some(bound.at);
        }
        let start = mark.unwrap();
        let prep = start.elapsed();
        let handle = input.source.peer_job.lock().unwrap().take();
        let worker = handle.is_some();
        if let Some(handle) = handle {
            handle.await.unwrap();
        }
        let elapsed = start.elapsed();
        let mut trace = std::mem::take(&mut *record.lock().unwrap());
        trace.seals = first.map(|stamp| {
            let sources = input.source.hub.sources.lock().unwrap();
            (
                sealed_frames,
                sources[&input.source.room].ring.matches(&stamp),
            )
        });
        // Finish a block without offering a second opportunity. A grant
        // that has already expired cannot make a final row observable.
        let mut peer = false;
        let mut pair = false;
        let at = prior(0);
        let block = (0..725)
            .all(|_| {
                let Some(probe) = input.probe(at, &demand) else {
                    return false;
                };
                probe.finish(Some(at), 0., Some(false));
                true
            })
            .then(|| input.source.hub.coverage(&input.source.room, 0, GENERATION))
            .flatten();
        let observed = block.is_some();
        if let Some(totals) = block {
            assert_eq!(totals.measured_frames, 750);
            let t = totals.channel_floor.unwrap();
            assert_eq!(t.paired_frames, 25);
            let e = t.early_voice.unwrap();
            assert_eq!(e.opportunities, 1);
            assert!(e.assessed <= 1);
            peer = e.assessed == 1;
            if peer {
                assert_eq!(trace.voice[0], Some(e.speech_like == 1));
            }
            let r = t.reset_pairs.unwrap().early.unwrap();
            for cell in [r.quiet.unwrap(), r.brief.unwrap(), r.sustained.unwrap()] {
                if cell.known == 1 {
                    assert!(peer && !pair);
                    pair = true;
                    assert_eq!(
                        trace.voice,
                        [Some(cell.peer_known == 1), Some(cell.active == 1)]
                    );
                    assert_eq!(cell.both, cell.active & cell.peer_known);
                } else {
                    assert_eq!(cell, PrivateResetCell::default());
                }
            }
        }
        Trial {
            prep,
            elapsed,
            worker,
            observed,
            trace,
            peer,
            pair,
            index,
        }
    }
}

pub(super) async fn batch<const R: usize>(
    study: &Arc<Study>,
    engines: Option<Readers<'_>>,
    offset: usize,
    case: Condition,
    load: &Arc<Load>,
) -> Vec<Trial> {
    batch_cases(study, engines, offset, [case; R], load).await
}

pub(super) async fn batch_cases<const R: usize>(
    study: &Arc<Study>,
    engines: Option<Readers<'_>>,
    offset: usize,
    cases: [Condition; R],
    load: &Arc<Load>,
) -> Vec<Trial> {
    assert!(matches!(R, 1 | 4));
    let levels = cases[0] == Condition::Levels;
    assert!(cases.iter().all(|c| (*c == Condition::Levels) == levels));
    let n = study.span(levels);
    assert!(offset < n && n >= R, "invalid batch extent");
    let scoped = matches!(engines, Some(Readers::Scoped { .. }));
    let engines = engines.map(|pass| match pass {
        Readers::Serial(readers) | Readers::Scoped { readers, .. } => readers,
    });
    if let Some(readers) = engines {
        assert!(readers.len() >= R, "missing reader");
        for i in 0..R {
            assert!(readers[..i].iter().all(|w| !Arc::ptr_eq(w, &readers[i])));
        }
    } else {
        assert!(!cases.contains(&Condition::ClosedDuringWake));
    }
    let inputs = InputFrames::install(std::array::from_fn::<_, R, _>(|i| (ROOMS[i], i as i16)));
    let mut rooms = Vec::new();
    for (i, mut input) in inputs.into_iter().enumerate() {
        let case = cases[i];
        let index = (offset + i * (n / R)) % n;
        let peer = if case == Condition::Levels {
            opposite(index)
        } else {
            index
        };
        let indices = [peer, index];
        let record = Arc::new(Mutex::default());
        let wake = engines.map(|v| {
            let engine = v[i].clone();
            if case == Condition::ClosedDuringWake {
                let close = CloseDuringWake {
                    engine,
                    room: input._room.clone(),
                    scoped,
                    frames: 0,
                };
                let reader: Wake = Arc::new(Mutex::new(Box::new(close)));
                reader
            } else {
                engine
            }
        });
        Arc::get_mut(&mut input.source).unwrap().hub.peer = Some(observer(
            study,
            indices,
            wake,
            scoped,
            record.clone(),
            load.clone(),
        ));
        rooms.push(Room {
            input,
            indices,
            side: i % 2,
            record,
        });
    }
    let _grant = rooms[0].input.open(7);
    let barrier = Arc::new(Barrier::new(R));
    let mut jobs = JoinSet::new();
    for (room, case) in rooms.into_iter().zip(cases) {
        jobs.spawn(room.measure(study.clone(), barrier.clone(), case));
    }
    let mut out = Vec::new();
    while let Some(trial) = jobs.join_next().await {
        out.push(trial.unwrap());
    }
    assert_eq!(out.len(), R);
    assert_eq!(load.active.load(SeqCst), 0);
    out.sort_by_key(|v| v.index);
    assert!(out.windows(2).all(|t| t[0].index < t[1].index));
    out
}

// Close the real room gate inside the active-channel callback after a full
// peer read and 16 active scores. The final score and any earlier crossing
// are tentative until validity is checked again.
struct CloseDuringWake {
    engine: Wake,
    room: watch::Sender<bool>,
    scoped: bool,
    frames: usize,
}

impl WakeEngine for CloseDuringWake {
    fn reset(&mut self) {
        self.engine.try_lock().unwrap().reset();
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        if self.scoped {
            assert!(self.frames < FRAMES + 16, "wake read after withdrawal");
        }
        self.frames += 1;
        let result = self.engine.try_lock().unwrap().wake_score(samples);
        if self.frames == FRAMES + 16 {
            self.room.send(true).unwrap();
        }
        result
    }
}

pub(super) async fn controls(study: &Arc<Study>, engines: &[Wake]) -> serde_json::Value {
    controls_with(study, Readers::Serial(engines)).await
}

pub(super) async fn controls_with(study: &Arc<Study>, engines: Readers<'_>) -> serde_json::Value {
    let scoped = matches!(engines, Readers::Scoped { .. });
    let mut rows = serde_json::Map::new();
    for (name, case, calls) in [
        ("no_peer", Condition::NoPeer, 0),
        ("short", Condition::Short, 1),
        ("expired_at_entry", Condition::Expired, 0),
        ("closed_during_wake", Condition::ClosedDuringWake, 2),
    ] {
        let row = batch::<1>(study, Some(engines), 0, case, &Arc::default())
            .await
            .pop()
            .unwrap();
        let closed = case == Condition::ClosedDuringWake;
        let expired = case == Condition::Expired;
        assert!(row.worker, "{name}: no worker");
        assert_eq!(row.observed, !closed, "{name}: block availability");
        assert!(!row.pair && !row.complete(true));
        assert_eq!(row.peer, case == Condition::Short);
        assert_eq!(row.trace.stopped, closed);
        assert!(!row.trace.mismatch);
        assert_eq!(row.elapsed >= LIMIT, expired);
        let mut expected_vad = calls;
        if scoped && closed {
            // The active OWW callback closes the real gate in frame 16.
            // It must abort inside cold, even if Silero already finished.
            let active = row.trace.scoped[1];
            assert!(!active.scores_returned);
            expected_vad -= usize::from(active.vad.is_none());
        }
        assert_eq!(row.trace.vad.len(), expected_vad);
        assert_eq!(row.trace.oww.len(), calls);
        // In HF123 the active voice and wake may finish in either order.
        // Revocation inside wake invalidates both tentative active results.
        assert_eq!(
            row.trace.voice.iter().flatten().count(),
            calls - usize::from(scoped && closed)
        );
        assert_eq!(row.trace.scoped.len(), if scoped { calls } else { 0 });
        assert_eq!(row.trace.wake[0].is_some(), calls > 0);
        assert!(row.trace.wake[1].is_none());
        rows.insert(
            name.into(),
            serde_json::json!({
                "worker":row.worker,"observed":row.observed,
                "peer_assessed":row.observed.then_some(row.peer),"reset_pair":row.observed.then_some(row.pair),
                "vad_calls":row.trace.vad.len(),"wake_calls":row.trace.oww.len(),
                "mismatch":row.trace.mismatch,"stopped_in_callback":row.trace.stopped,
                "elapsed_ge_500ms":row.elapsed>=LIMIT,
            }),
        );
    }
    serde_json::Value::Object(rows)
}
