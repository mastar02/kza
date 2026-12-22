//! RW80. Can completed, expiring conversations delay a fresh comparison
//! and its attached channel, even after live traffic has stopped?
//! Drive both clocks together. No expiry overrides, real speech or services.
mod ac182;
mod controls;
mod rw130;
mod rw188;
mod terminal;
use super::*;
use terminal::History;

const OLD: Clip = Clip {
    kind: TALK,
    room: 0,
    ms: 1600,
    due: 0,
};
const REQUEST: Clip = Clip {
    kind: DIRECT,
    room: 1,
    ms: 1920,
    due: 0,
};
const AMBIENT: Clip = Clip {
    kind: TALK,
    room: 2,
    ms: 2880,
    due: 0,
};
const HISTORY: usize = 6;
const SIGNAL: usize = 3;

// A clip-local Silero double. These are synthetic votes, independent of
// the live capture VAD. Each positive in this witness also passes the RMS
// floor. Only the original TrialVoice counters reach the consumer.
fn witness(gap: usize) -> (v1::TrialVoice, Option<(usize, usize, usize)>) {
    let mut votes = [false; 36];
    votes[6..12].fill(true);
    votes[12 + gap..14 + gap].fill(true);
    votes[32..].fill(true);
    let count = votes.iter().filter(|&&v| v).count() as u32;
    let longest = votes.split(|v| !*v).map(<[_]>::len).max().unwrap();
    let first = votes.iter().position(|v| *v).unwrap();
    let last = votes.iter().rposition(|v| *v).unwrap();
    // FT57-B pause. Both fixtures open on adjacent votes with six prior
    // frames, stay below the cap and never append silence at EOF.
    assert!(votes[first + 1] && first >= 6 && votes.len() < 80);
    let island = votes
        .windows(14)
        .position(|w| !w.contains(&true))
        .map(|i| (first - 6, i + 4, i + 14));
    (
        v1::TrialVoice {
            recipe: "silero80-v1".into(),
            frames: Some(votes.len() as u32),
            voiced: Some(count),
            strong: Some(count),
            longest: Some(longest as u32),
            bounds: Some(v1::TrialVoiceBounds {
                first: Some(first as u32 + 1),
                last: Some(last as u32 + 1),
                first_strong: Some(first as u32 + 1),
                last_strong: Some(last as u32 + 1),
            }),
        },
        island,
    )
}

#[test]
fn rw80_identical_trial_voice_bounds_do_not_locate_the_first_pause() {
    let (closed, first) = witness(14);
    let (open, second) = witness(13);
    assert_eq!((closed.voiced, closed.longest), (Some(12), Some(6)));
    assert_eq!(closed, open);
    assert_eq!(first, Some((0, 16, 26)));
    assert_eq!(second, None);
}

#[derive(Debug)]
struct Measured(Arc<Lane>, History);

#[tonic::async_trait]
impl MlClient for Measured {
    async fn transcribe(&self, req: TranscribeRequest) -> Result<TranscribeResponse, Status> {
        let mode = req.mode();
        let samples = req.pcm_f32le.len() / 4;
        let ambient = samples == AMBIENT.ms as usize * 16;
        let mut out = self.0.transcribe(req).await?;
        self.1.adjust(mode, samples, &mut out);
        if mode == SttMode::Review {
            controls::at_return();
        }
        if mode == SttMode::SignalTrial {
            let neutral = ambient
                && self
                    .0
                    .calls
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|c| c.stage == SIGNAL && c.row == 2)
                    .count()
                    == 1;
            out.wake_replay = Some(v1::WakeReplay {
                recipe: "oww-p12-v1".into(),
                primary_peak: Some(0.0),
                probe_peak: Some(0.0),
                primary_frame: 1,
                probe_frame: 1,
                trial_voice: neutral.then(|| witness(14).0),
                ..Default::default()
            });
        }
        if mode == SttMode::SignalTrial
            && OLD.matches(SIGNAL, samples)
            && let History::Trial(fault) = self.1
            && let Some(error) = fault.inject(&mut out)
        {
            return Err(error);
        }
        Ok(out)
    }

    async fn synthesize(
        &self,
        _: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        unreachable!()
    }
    async fn embed_speaker(
        &self,
        _: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        unreachable!()
    }
    async fn embed_text(
        &self,
        _: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        unreachable!()
    }
}

// A technical attempt that never reached primary recognition. Keep the same
// private archive path and authenticated peer reply, without a padding job.
fn attempt(brain: &Brain, session: &mut Session, index: usize) {
    attempt_with_levels(brain, session, index, [2048; REQUEST_FRAMES]);
}

const REQUEST_FRAMES: usize = REQUEST.ms as usize / 80;

// One nonzero S16 level below 32767 in magnitude per live frame.
// Derive both the authenticated
// channel totals and the submitted PCM from the same synthetic envelope.
fn attempt_with_levels(
    brain: &Brain,
    session: &mut Session,
    index: usize,
    live: [i16; REQUEST_FRAMES],
) {
    let now = brain.now();
    let n = REQUEST.ms as usize * 16;
    assert_eq!(n, live.len() * 1280);
    assert!(live.iter().all(|s| (1..32767).contains(&s.unsigned_abs())));
    let power = live
        .iter()
        .map(|s| u64::from(s.unsigned_abs()).pow(2))
        .sum::<u64>();
    let energy = vec![power * 1280, 1024 * 1024 * n as u64];
    let u = AudioUtterance {
        kind: UtteranceKind::Command.into(),
        utterance_id: utterance_id(index),
        room_id: ROOMS[REQUEST.room].into(),
        sample_rate: 16_000,
        audio_start_bound_unix_ms: now - REQUEST.ms,
        captured_at_unix_ms: now - REQUEST.ms + 80,
        pcm_f32le: (0..n)
            .flat_map(|i| (f32::from(live[i / 1280]) / 32768.0).to_le_bytes())
            .collect(),
        speech_ratio: 1.0,
        channels: Some(v1::ChannelComparison {
            live_channel: Some(0),
            voice_frames: (n / 1280) as u32,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        }),
        ..Default::default()
    };
    brain.review.attempt(&u, now);
    brain.review.activity();
    let fetch = session.next().now_or_never().unwrap().unwrap();
    assert_eq!(fetch.utterance_id, u.utterance_id);
    let pcm = Zeroizing::new((-1024i16).to_le_bytes().repeat(n));
    assert!(session.accept(
        seal(&fetch, pcm).unwrap(),
        &AmbientControlStatus::default(),
        now
    ));
}

fn page(brain: &Brain, room: usize) -> Value {
    let query = json!({
        "view":"private_review", "room_id":ROOMS[room], "before":0,
        "revision":brain.review.lock().generation, "quality_reasons":true,
        "channel_timing":true, "trial_voice":true, "turn_signals":true,
        "voice_bounds":true, "signal_bands":true, "acoustic_only":true,
    });
    let page = brain
        .review
        .transcript_page(&query.to_string(), brain.now())
        .unwrap();
    assert!(!page.contains("ensayo") && !page.contains("pcm_f32le"));
    serde_json::from_str::<Value>(&page).unwrap()["rows"].take()
}

// Count completed views on each new row and available channel pairs from
// the private page independently of the RPC counters.
fn coverage(brain: &Brain, done: bool) -> ([usize; 2], usize) {
    let mut measured = [0; 2];
    let mut pairs = 0;
    for (clip, index) in [(REQUEST, HISTORY + 1), (AMBIENT, HISTORY + 2)] {
        let rows = page(brain, clip.room);
        assert_eq!(rows.as_array().unwrap().len(), 1);
        let row = &rows[0];
        assert_eq!(row["index"], index);
        assert_eq!(row["kind"], clip.kind);
        assert_eq!(row["pair_available"], done && clip == REQUEST);
        let views = row["trial_coverage"].as_array().unwrap();
        assert_eq!(views.len(), 4);
        measured[index - HISTORY - 1] = views.iter().filter(|v| v["trial_state"] == "done").count();
        pairs += usize::from(row["pair_available"].as_bool().unwrap());
        for (i, view) in views.iter().enumerate() {
            let expected = if i == 1 && clip == AMBIENT {
                "absent"
            } else if done {
                "done"
            } else {
                "pending"
            };
            assert_eq!(view["trial_state"], expected);
        }
        if clip == AMBIENT {
            assert_eq!(
                views[0]["trial_signal"],
                if done { "sustained" } else { "none" }
            );
        }
    }
    (measured, pairs)
}

async fn observe(gap_ms: u64, pressure: bool) -> Result<bool, BrainError> {
    Ok(observe_history(History::Clean, gap_ms, pressure).await? == [2, 2, 7])
}

async fn observe_history(
    history: History,
    gap_ms: u64,
    pressure: bool,
) -> Result<[usize; 3], BrainError> {
    let lane = Arc::new(Lane {
        clips: vec![OLD, REQUEST, AMBIENT],
        cost: [215, 215, rw19::CPU_MS, rw19::SIGNAL_MS],
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), Arc::new(Measured(lane.clone(), history))).await?;
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let gap = Duration::from_millis(gap_ms);
    let first_due = start + Duration::from_secs(u64::from(vault::MAX_HOURS) * 3600 - 60)
        - Duration::from_millis(OLD.ms);
    let arrival = first_due - Duration::from_secs(10);
    let last_due = first_due + gap * (HISTORY - 1) as u32;
    // A status request would purge on the worker's behalf and mask a
    // missed deadline. Observe under the lock before querying any page.
    let work = || {
        let mut status = CommandReviewStatus::default();
        brain
            .review
            .lock()
            .window
            .as_ref()
            .unwrap()
            .summarize(&mut status);
        status.archive_work.unwrap()
    };
    let feed = async {
        for i in 0..HISTORY {
            sleep_until(start + gap * i as u32).await;
            admit(&brain, &mut session, &ReviewGrant::default(), i, OLD);
        }
        // Advance the long empty stretch only after all actual work and
        // the label timers have drained. Keep every expiry in real order.
        sleep_until(start + gap * HISTORY as u32 + Duration::from_secs(65)).await;
        let retained = work().retained.unwrap();
        assert_eq!(retained.rows, HISTORY as u32);
        assert_eq!(retained.any_pending, 0);
        history.check(&retained, HISTORY as u32, 0);
        history.verify_rejections(&brain);
        assert_eq!(lane.calls.lock().unwrap().len(), HISTORY * 5);
        advance(arrival - Instant::now()).await;
        assert_eq!(Instant::now(), arrival);
        let grant = session.renew(&clear, brain.now()).unwrap();
        attempt(&brain, &mut session, HISTORY);
        admit(&brain, &mut session, &grant, HISTORY + 1, AMBIENT);
        let budget = {
            let mut state = brain.review.lock();
            let window = state.window.as_mut().unwrap();
            assert_eq!(window.next_expiry(brain.now()), Some(first_due));
            let a = window.archive.as_mut().unwrap();
            a.cap_at_current_usage();
            a.synthetic_usage()
        };
        sleep_until(first_due - Duration::from_secs(1)).await;
        coverage(&brain, false);
        let initial = work().retained.unwrap();
        assert_eq!(
            (
                initial.recheck_pending,
                initial.comparison_pending,
                initial.trials_pending
            ),
            (0, 2, 2)
        );

        // The first expiry must purge without external help. In the clean
        // control, the original CPU call must still be in flight.
        sleep_until(first_due + Duration::from_millis(1)).await;
        let first = work().expired.unwrap();
        assert_eq!(first.rows, 1);
        history.check(&first, 1, 0);
        if history == History::Clean {
            let calls = lane.calls.lock().unwrap();
            let cpu = calls.last().unwrap();
            assert_eq!((cpu.stage, cpu.row, cpu.result), (CPU, 1, "running"));
            assert_eq!(cpu.start, arrival + Duration::from_secs(7));
        }
        sleep_until(first_due + Duration::from_secs(35)).await;
        let now = work();
        let old = now.expired.unwrap();
        let retained = now.retained.unwrap();
        // Record both outcomes completely before the acceptance assertion.
        // A partial or failed run can never pass as a completed pair.
        let fast = retained.any_pending == 0;
        let completed = if fast { 2 } else { 0 };
        assert_eq!(old.rows, 1 + 35_000 / gap_ms as u32);
        history.check(&old, old.rows, 0);
        assert_eq!(now.evicted.unwrap().rows, 0);
        assert_eq!(retained.rows + old.rows, HISTORY as u32 + 2);
        history.check(&retained, HISTORY as u32 - old.rows, completed);
        assert_eq!(retained.recheck_pending, 0);
        assert_eq!(
            (retained.comparison_pending, retained.trials_pending),
            (2 - completed, 2 - completed)
        );
        let (views, pairs) = coverage(&brain, fast);
        let before = {
            let calls = lane.calls.lock().unwrap();
            assert!(calls.iter().all(|c| c.result == "done"));
            let calls = &calls[HISTORY * 5..];
            [1, CPU, SIGNAL].map(|s| calls.iter().filter(|c| c.stage == s).count())
        };
        assert_eq!(before, if fast { [2, 2, 7] } else { [2, 0, 0] });
        assert_eq!(before[2], views.iter().sum::<usize>());
        if pressure {
            // Identical two-clip burst. Check the actual removals, not a
            // budget estimate. Neither entrant enters the worker before stop.
            for (i, ms) in [12_000, 4000].into_iter().enumerate() {
                admit(
                    &brain,
                    &mut session,
                    &grant,
                    HISTORY + 2 + i,
                    Clip {
                        ms,
                        room: [3, 0][i],
                        ..OLD
                    },
                );
            }
            let after = work();
            let out = after.evicted.unwrap();
            assert_eq!(after.expired.unwrap(), old);
            assert_eq!(after.retained.unwrap().rows, 2);
            assert_eq!(out.rows + old.rows, HISTORY as u32 + 2);
            history.check(&out, HISTORY as u32 - old.rows, completed);
            assert_eq!(
                (
                    out.recheck_pending,
                    out.comparison_pending,
                    out.trials_pending
                ),
                (0, 2 - completed, 2 - completed)
            );
            for room in [REQUEST.room, AMBIENT.room] {
                assert_eq!(page(&brain, room), json!([]));
            }
        } else {
            sleep_until(last_due + Duration::from_secs(24)).await;
            let after = work();
            let expired = after.expired.unwrap();
            assert_eq!(expired.rows, HISTORY as u32);
            history.check(&expired, HISTORY as u32, 0);
            assert_eq!(after.retained.unwrap().completed_with_trials, 2);
            coverage(&brain, true);
        }
        let first_cpu_ms = {
            let calls = lane.calls.lock().unwrap();
            let first = calls.iter().find(|c| c.row == 1 && c.stage == CPU);
            if fast {
                assert!(first.is_some_and(|c| c.start <= first_due));
            } else {
                assert_eq!(first.map(|c| c.start), (!pressure).then_some(last_due));
            }
            first.map(|c| (c.start - arrival).as_millis())
        };
        if fast && matches!(history, History::Trial(_)) {
            assert_eq!(first_cpu_ms, Some(7000));
        }
        eprintln!(
            "RW80 gap_ms={gap_ms} pressure={pressure} bytes={budget} at_45s={before:?} first_cpu_ms={first_cpu_ms:?} expired={} pending={} evicted_pending={} history={history:?} views_45s={views:?} pairs_45s={pairs}",
            old.rows,
            retained.any_pending,
            work().evicted.unwrap().any_pending
        );
        brain.shutdown();
        before
    };
    let worker = rw188::TRIAL.scope(brain.review.clone(), brain.run_command_review());
    let (complete, ()) = tokio::join!(biased; feed, worker);
    Ok(complete)
}

#[tokio::test(start_paused = true)]
async fn rw80_completed_rows_must_not_block_both_new_comparisons() -> Result<(), BrainError> {
    assert!(observe(18_001, false).await?);
    let outcomes = [observe(14_000, false).await?, observe(18_000, false).await?];
    assert_eq!(
        outcomes,
        [true, true],
        "CPU and all seven signal calls by 45 s"
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw80_actual_evictions_separate_a_wait_from_missing_diagnostics() -> Result<(), BrainError>
{
    assert!(observe(18_001, true).await?);
    assert!(observe(18_000, true).await?, "no pending work at eviction");
    Ok(())
}
