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
    Short,
    Expired,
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
    pub stopped: bool,
    pub mismatch: bool,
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
        self.observed
            && self.pair
            && !self.trace.stopped
            && !self.trace.mismatch
            && (!extra || self.trace.wake.iter().all(Option::is_some))
    }
}

fn observer(
    study: &Study,
    indices: [usize; 2],
    extra: Option<Wake>,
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
        let index = trace.vad.len();
        let (pin, voice, wake) = &expected[index];
        assert!(digest(&SHA256, pcm).as_ref() == pin.as_ref());
        let busy = load.active.fetch_add(1, SeqCst) + 1;
        load.peak.fetch_max(busy, SeqCst);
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
        let trace = std::mem::take(&mut *record.lock().unwrap());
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
    engines: Option<&[Wake]>,
    offset: usize,
    case: Condition,
    load: &Arc<Load>,
) -> Vec<Trial> {
    assert!(matches!(R, 1 | 4));
    let n = if case == Condition::Levels {
        180
    } else {
        study.peaks.len()
    };
    let inputs = InputFrames::install(std::array::from_fn::<_, R, _>(|i| (ROOMS[i], i as i16)));
    let mut rooms = Vec::new();
    for (i, mut input) in inputs.into_iter().enumerate() {
        let index = (offset + i * (n / R)) % n;
        let peer = if case == Condition::Levels {
            opposite(index)
        } else {
            index
        };
        let indices = [peer, index];
        let record = Arc::new(Mutex::default());
        Arc::get_mut(&mut input.source).unwrap().hub.peer = Some(observer(
            study,
            indices,
            engines.map(|v| v[i].clone()),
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
    for room in rooms {
        jobs.spawn(room.measure(study.clone(), barrier.clone(), case));
    }
    let mut out = Vec::new();
    while let Some(trial) = jobs.join_next().await {
        out.push(trial.unwrap());
    }
    assert_eq!(out.len(), R);
    assert_eq!(load.active.load(SeqCst), 0);
    out.sort_by_key(|v| v.index);
    out
}
