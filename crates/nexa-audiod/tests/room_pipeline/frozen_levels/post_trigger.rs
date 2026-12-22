//! HC460. With no retained VAD vote the clause age stops at the trigger.
//! Synthetic bursts test capture and parentage only, never words or actions.
use super::*;
use nexa_audiod::dsp::frame_rms;
use nexa_proto::v1::{CommandTailState, WaitForCommandTailRequest};
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing_subscriber::{Layer, layer::Context, prelude::*};

const W: usize = 60;
const START: usize = W - 15;
const F: usize = FRAME_SAMPLES;
type Service = AudioService<Ma1260, Simulation>;
type Review = <Service as AudioRpc>::SubscribeUtterancesStream;

fn scene(lag: usize, prior: Option<(usize, [usize; 4])>) -> Arc<Slot> {
    let prior = prior.map(|(gap, levels)| (W - gap - 4, levels));
    let first = W + lag;
    // Six voiced frames, eight to close, then the 24-frame tail. The
    // second burst can close a reply but is below the ambient minimum.
    let reply = first + 6 + 8 + 24;
    let mut pcm = Vec::new();
    let mut scores = Vec::new();
    for i in 0..reply + 9 + 8 {
        let burst = prior.and_then(|(start, levels)| levels.get(i.checked_sub(start)?).copied());
        let (level, vad) = if let Some(level) = burst {
            (level, 0.9)
        } else if (first..first + 6).contains(&i) || (reply..reply + 9).contains(&i) {
            (2048 + i, 0.9)
        } else {
            (32, 0.01)
        };
        let value = level as f32 / 32768.;
        pcm.extend(std::iter::repeat_n(value, F));
        scores.push([vad, value, if i == W { 0.9 } else { 0. }, 0.]);
    }
    Arc::new(Slot {
        index: 0,
        seal: String::new(),
        pcm: pcm.into(),
        scores,
    })
}

#[derive(Default, Debug, PartialEq)]
struct Initial {
    kept: Option<u64>,
    votes: Option<u64>,
    cut: Option<bool>,
    cause: Option<String>,
}

impl Visit for Initial {
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "preroll_frames" => self.kept = Some(value),
            "preroll_voiced_frames" => self.votes = Some(value),
            _ => (),
        }
    }
    fn record_bool(&mut self, field: &Field, value: bool) {
        if field.name() == "leading_speech_cut" {
            self.cut = Some(value);
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "initial_prefix_cause" {
            self.cause = Some(value.into());
        }
    }
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

struct Trigger(mpsc::UnboundedSender<Initial>);

impl<S: tracing::Subscriber> Layer<S> for Trigger {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        if meta.target() == "nexa_audiod::runtime"
            && meta.fields().field("initial_prefix_cause").is_some()
        {
            let mut initial = Initial::default();
            event.record(&mut initial);
            let _ = self.0.send(initial);
        }
    }
}

async fn subscribe(service: &Service) -> Review {
    service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest {
            include_ambient: true,
        }))
        .await
        .unwrap()
        .into_inner()
}

struct Staged<'a> {
    service: Arc<Service>,
    review: &'a mut Option<Review>,
    reviewed: &'a mut Vec<AudioUtterance>,
    trigger: &'a mut mpsc::UnboundedReceiver<Initial>,
    slot: Arc<Slot>,
    reply: usize,
    renew: bool,
    cut: bool,
}

impl CaptureSource for Staged<'_> {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut writer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let generation = writer.comparison_generation().unwrap();
        for (i, frame) in self.slot.pcm.as_chunks::<F>().0.iter().enumerate() {
            if i == W + 1 {
                // No post-trigger samples have reached either engine.
                assert_eq!(
                    self.trigger.recv().await.unwrap(),
                    Initial {
                        kept: Some(15),
                        votes: Some(0),
                        cut: Some(self.cut),
                        cause: Some(if self.cut { "clause" } else { "none" }.into()),
                    }
                );
                if self.renew {
                    // Dropping a generation would hide any queued Ambient.
                    let mut old = self.review.take().unwrap();
                    assert!(old.next().now_or_never().is_none(), "early review delivery");
                    drop(old);
                    *self.review = Some(subscribe(&self.service).await);
                    while writer
                        .comparison_generation()
                        .is_none_or(|g| g == generation)
                    {
                        // The generation is the barrier. Let the paused test
                        // clock reach its timeout even if the handoff fails.
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                }
            }
            if i == self.reply {
                // Both arms must actually close with the same quiet tail before
                // the second, untriggered burst. Eight quiet frames alone do
                // not prove this: the command tail observes 24 more.
                assert_eq!(
                    writer.comparison_generation().unwrap() != generation,
                    self.renew
                );
                let u = self.review.as_mut().unwrap().next().await.unwrap().unwrap();
                assert_eq!(u.kind(), UtteranceKind::Command);
                assert_eq!(u.leading_speech_cut, self.cut);
                assert_eq!(interval(&self.slot, &u), (START * F, (i - 24) * F));
                assert!(u.follow_up_of.is_empty());
                let tail = self
                    .service
                    .wait_for_command_tail(Request::new(WaitForCommandTailRequest {
                        room_id: u.room_id.clone(),
                        utterance_id: u.utterance_id.clone(),
                        capture_epoch: u.capture_epoch,
                    }))
                    .await
                    .unwrap()
                    .into_inner();
                assert_eq!(tail.state(), CommandTailState::Quiet);
                self.reviewed.push(u);
            }
            writer.push(frame).await.unwrap();
        }
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

async fn check(slot: Arc<Slot>, lag: usize, cut: bool, renew: bool) -> Vec<u8> {
    let end = W + lag + 6 + 8;
    let reply = end + 24;
    let (_, service) = services();
    let (tx, mut trigger) = mpsc::unbounded_channel();
    let mut review = Some(subscribe(&service).await);
    let mut reviewed = Vec::new();
    let source = Staged {
        review: &mut review,
        reviewed: &mut reviewed,
        service: service.clone(),
        trigger: &mut trigger,
        slot: slot.clone(),
        reply,
        renew,
        cut,
    };
    let expected = &slot.pcm[START * F..end * F];
    let mut inspected = Vec::new();
    // As in weak_prefix, keep callsite interest mixed. The subscriber
    // covers only this future on the current-thread replay runtime.
    let _off = tracing::Dispatch::new(
        tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
    );
    let reporter = tracing_subscriber::registry().with(Trigger(tx));
    let run = run_source(source, service.clone(), slot.clone(), true, |u| {
        inspected.push(u.clone())
    });
    let result = tokio::time::timeout(Duration::from_secs(6), run.with_subscriber(reporter))
        .await
        .unwrap();
    // Staged already consumed one PX2 and one reviewed command. After the
    // worker stops, drain the same review subscription including Ambient.
    assert!(trigger.try_recv().is_err(), "duplicate PX2");
    let mut review = review.unwrap();
    while let Some(event) = review.next().now_or_never() {
        reviewed.push(event.unwrap().unwrap());
    }
    let count = 1 + usize::from(!cut);
    assert_eq!(inspected.len(), count);
    assert_eq!(reviewed.len(), count, "unexpected review delivery");
    assert!(
        reviewed == inspected,
        "mono review and command streams differ"
    );
    let health = service
        .get_health(Request::new(Empty {}))
        .await
        .unwrap()
        .into_inner();
    assert!(health.detail.contains(&format!(
        "utterances_published={count}; utterances_dropped=0; utterances_lagged=0;"
    )));
    let command = inspected.remove(0);
    assert_eq!(command.sample_rate, 16_000);
    assert_eq!(command.rms.to_bits(), frame_rms(expected).to_bits());
    assert!(
        command
            .pcm_f32le
            .iter()
            .copied()
            .eq(expected.iter().flat_map(|v| v.to_le_bytes()))
    );
    assert_eq!(result["detected"], 1);
    assert_eq!(result["selected"], 1);
    assert_eq!(result["published"], 1);
    for field in ["dropped", "no_speech", "incomplete", "guard"] {
        assert_eq!(result[field], 0, "{field}");
    }
    assert_eq!(
        result["clips"],
        json!([{
            "start": START * F, "end": end * F, "matches": 1, "parent": null,
            "kind": UtteranceKind::Command as i32, "score": 0.9_f32, "rms": frame_rms(expected),
            "solo": true, "ambiguous": false, "leading_speech_cut": cut,
        }])
    );
    assert_eq!(result["followups"], usize::from(!cut));
    if cut {
        assert_eq!(result["replies"], json!([]));
    } else {
        let r = &result["replies"][0];
        assert_eq!(r["kind"], UtteranceKind::FollowUp as i32);
        assert_eq!(r["parent"], 0);
        assert_eq!(r["start"], (reply - 4) * F);
        assert_eq!(r["end"], (reply + 9) * F);
    }
    command.pcm_f32le
}

fn compare(renew: bool) {
    replay(async {
        tokio::time::pause();
        for lag in [1, 4, 8] {
            // [25,29) versus [24,28). Only their omitted positions differ.
            // Actual quiet gaps to the first voice are 31+lag and 32+lag.
            let a = scene(lag, Some((31, [1024; 4])));
            let b = scene(lag, Some((32, [1024; 4])));
            assert!(a.pcm[29 * F..] == b.pcm[29 * F..]);
            assert_eq!(a.scores[29..], b.scores[29..]);
            let marked = check(a, lag, true, renew).await;
            let clean = check(b, lag, false, renew).await;
            assert!(marked == clean, "lag={lag} renew={renew}");
        }
    });
}

#[test]
fn no_retained_vote_leaves_the_clause_boundary_at_the_trigger() {
    compare(false);
}

#[test]
fn renewing_review_before_the_first_vote_cannot_restore_parentage() {
    compare(true);
}

#[test]
fn four_omitted_votes_require_three_audible_frames_for_a_clause() {
    replay(async {
        tokio::time::pause();
        let lag = 4;
        let absent = scene(lag, None);
        let clean = check(absent.clone(), lag, false, false).await;
        // Repeat the original burst at gap 30, then straddle RMS .002.
        // The last two cases differ by one S16 unit in frame three only.
        for (levels, cut) in [
            ([1024; 4], true),
            ([66, 66, 65, 65], false),
            ([66, 66, 66, 65], true),
        ] {
            let prior = scene(lag, Some((30, levels)));
            assert!(prior.pcm[30 * F..] == absent.pcm[30 * F..]);
            assert_eq!(prior.scores[30..], absent.scores[30..]);
            assert!(check(prior, lag, cut, false).await == clean);
        }
    });
}
