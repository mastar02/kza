//! An indirect light read needs valid evidence twice. Capture age may
//! cross the deadline after recognition but before local dispatch.
use super::*;

const QUERY: &str = "Nexa, ¿me decís si quedó prendida la luz del escritorio?";

#[derive(Debug)]
struct AfterRecognition {
    script: Arc<Script>,
    checks: AtomicUsize,
    advanced: std::ops::Range<usize>,
}

impl Clock for AfterRecognition {
    fn now(&self) -> i64 {
        if self.script.reads.load(Ordering::Relaxed) == 0 {
            return self.script.now();
        }
        let step = self.checks.fetch_add(1, Ordering::Relaxed);
        self.script.now() + i64::from(self.advanced.contains(&step))
    }

    fn monotonic(&self) -> Duration {
        self.script.monotonic()
    }
}

#[tokio::test]
async fn voseo_light_query_rechecks_age_before_reading() -> Result<(), BrainError> {
    let edge = NOW - RECOVERY_MAX_AGE_MS;
    // With this input the post-STT wall-clock reads in dispatch are
    // 0: trusted, 1: review timestamp, 2: evidence at the local read.
    // A single-read pulse also simulates a clock correction. Neither age
    // check can borrow a fresher timestamp from the other. Keep the
    // adjacent steps as controls if dispatch gains another clock read.
    for (captured, advanced, expected) in [
        (edge + 1, 0..0, true),
        (edge + 2, 1..usize::MAX, true),
        (edge + 1, 1..usize::MAX, false),
        (edge + 1, 0..1, false),
        (edge + 1, 1..2, true),
        (edge + 1, 2..usize::MAX, false),
        (edge + 1, 3..usize::MAX, true),
        (edge, 0..0, false),
        (NOW + 1, 0..0, false),
        (0, 0..0, false),
    ] {
        let dir = tempfile::tempdir()?;
        let script = Arc::new(Script {
            text: QUERY,
            tail: Tail::Quiet,
            reads: AtomicUsize::new(0),
            checks: AtomicUsize::new(0),
        });
        let mut u = capture(QUERY, Context::Clear);
        u.captured_at_unix_ms = captured;
        u.audio_start_bound_unix_ms = captured.saturating_sub(2_000);
        let mut brain = fresh_brain(&dir, script.clone(), Context::Clear, false, &u).await?;
        let clock = Arc::new(AfterRecognition {
            script: script.clone(),
            checks: AtomicUsize::new(0),
            advanced: advanced.clone(),
        });
        if !advanced.is_empty() {
            Arc::get_mut(&mut brain).expect("isolated test brain").clock = clock.clone();
        }
        let generation = brain.active.followups.generation();
        let result = prepare(&brain, &script, &u, generation).await?;
        let reason = &result.payload["reason"];
        assert_eq!(
            result.admitted, expected,
            "{captured} {advanced:?} {reason}"
        );
        assert_eq!(script.checks.load(Ordering::Relaxed), 0);
        if !advanced.is_empty() {
            assert!(clock.checks.load(Ordering::Relaxed) > advanced.start);
        }
        if expected {
            assert_eq!(reason, "named_local_read");
            let (p, _) = result.prepared.expect("fresh local read");
            assert!(p.model_window.is_none());
            assert!(matches!(p.routed.route, Route::HomeState(
                nexa_nlu::grammar::HomeStateQuery::Light(room)) if room == ROOM));
        } else {
            assert_eq!(reason, "unverified_light_state");
            assert!(result.payload["transcript"].is_null());
            assert!(result.payload["normalized"].is_null());
            assert!(result.prepared.is_none());
        }
    }
    Ok(())
}

// Disconnect after the mock has read the request but before prepare_voice
// receives the transcript. Checking Preparation here rules out a pending
// response even if the end-to-end harness later cancels every worker.
#[derive(Debug)]
struct InterruptedRead {
    script: Arc<Script>,
    followups: Arc<crate::pipeline::followup::FollowUps>,
}

#[tonic::async_trait]
impl MlClient for InterruptedRead {
    async fn transcribe(&self, r: v1::TranscribeRequest) -> Result<TranscribeResponse, Status> {
        let answer = self.script.transcribe(r).await?;
        self.followups.disconnect();
        Ok(answer)
    }

    async fn synthesize(
        &self,
        r: v1::SynthesizeRequest,
    ) -> Result<StreamOf<Result<v1::TtsAudioChunk, Status>>, Status> {
        self.script.synthesize(r).await
    }

    async fn embed_speaker(
        &self,
        r: v1::EmbedSpeakerRequest,
    ) -> Result<v1::SpeakerEmbeddingResponse, Status> {
        self.script.embed_speaker(r).await
    }

    async fn embed_text(
        &self,
        r: v1::EmbedTextRequest,
    ) -> Result<v1::BatchEmbeddingResponse, Status> {
        self.script.embed_text(r).await
    }
}

#[tokio::test]
async fn voseo_read_lost_in_stt_never_prepares_a_response() -> Result<(), BrainError> {
    for private in [false, true] {
        let dir = tempfile::tempdir()?;
        let script = Arc::new(Script {
            text: QUERY,
            tail: Tail::Quiet,
            reads: AtomicUsize::new(0),
            checks: AtomicUsize::new(0),
        });
        let u = capture(QUERY, Context::Clear);
        let mut brain = fresh_brain(&dir, script.clone(), Context::Clear, private, &u).await?;
        let generation = brain.active.followups.generation();
        let interrupted = InterruptedRead {
            script: script.clone(),
            followups: brain.active.followups.clone(),
        };
        Arc::get_mut(&mut brain).expect("isolated test brain").ml = Arc::new(interrupted);
        let result = prepare(&brain, &script, &u, generation).await?;
        assert_ne!(brain.active.followups.generation(), generation);
        assert!(!result.admitted && result.prepared.is_none());
        assert_eq!(result.payload["reason"], "unverified_light_state");
        assert!(result.payload["transcript"].is_null());
        assert!(result.payload["normalized"].is_null());
        assert_eq!(script.checks.load(Ordering::Relaxed), 0);
    }
    Ok(())
}
