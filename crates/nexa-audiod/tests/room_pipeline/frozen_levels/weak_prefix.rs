//! CP375. Isolate one pre-roll VAD vote from the actual samples. The
//! synthetic bursts carry no words, speaker identity or evidence of intent.
//! Characterize a cut flag on published audio. No downstream action is tested.
use super::*;
use nexa_audiod::dsp::frame_rms;
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing_subscriber::{Layer, layer::Context, prelude::*};

const F: usize = FRAME_SAMPLES;
const WAKE: usize = 60;
const START: usize = WAKE - 15;
const END: usize = WAKE + 1 + 15;

// Local synthetic fixture only, never an input to the sealed bank reader.
fn scene(end: usize, prior: &[i16], first: usize, weak: Option<(usize, f32)>) -> Arc<Slot> {
    assert!(prior.len() <= end && end <= first && first < WAKE);
    if let Some((n, score)) = weak {
        assert!((end..first).contains(&n) && (0.0..=1.0).contains(&score));
    }
    let mut pcm = Vec::new();
    let mut scores = Vec::new();
    for n in 0..90 {
        let (level, vad) = if (end - prior.len()..end).contains(&n) {
            (prior[n - (end - prior.len())], 0.9)
        } else if (first..WAKE).contains(&n) {
            (1100 + n as i16, 0.9)
        } else {
            let vote = weak.filter(|&(i, _)| i == n).map_or(0.01, |(_, v)| v);
            (if n % 2 == 0 { 32 } else { -32 }, vote)
        };
        let value = f32::from(level) / 32768.;
        pcm.extend(std::iter::repeat_n(value, F));
        scores.push([vad, value.abs(), if n == WAKE { 0.9 } else { 0. }, 0.]);
    }
    Arc::new(Slot {
        index: 0,
        seal: String::new(),
        pcm: pcm.into(),
        scores,
    })
}

#[derive(Default, Debug, PartialEq)]
struct Trigger {
    kept: Option<u64>,
    votes: Option<u64>,
    cut: Option<bool>,
    cause: Option<&'static str>,
}

impl Visit for Trigger {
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
            self.cause = Some(match value {
                "none" => "none",
                "connected" => "connected",
                "clause" => "clause",
                _ => "unexpected",
            });
        }
    }

    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

struct Witness(Arc<Mutex<Vec<Trigger>>>);

impl<S: tracing::Subscriber> Layer<S> for Witness {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        let meta = event.metadata();
        if meta.target() == "nexa_audiod::runtime"
            && meta.fields().field("initial_prefix_cause").is_some()
        {
            let mut trigger = Trigger::default();
            event.record(&mut trigger);
            self.0.lock().unwrap().push(trigger);
        }
    }
}

fn exact_clip(u: &AudioUtterance, expected: &[f32], rms: f32) -> bool {
    let (words, remainder) = u.pcm_f32le.as_chunks::<4>();
    u.sample_rate == 16_000
        && rms.is_finite()
        && rms > 0.0
        && u.rms.to_bits() == rms.to_bits()
        && remainder.is_empty()
        && words.len() == expected.len()
        && words
            .iter()
            .zip(expected)
            .all(|(bytes, x)| *bytes == x.to_le_bytes())
}

async fn check(slot: Arc<Slot>, enabled: bool, votes: u64, cause: &'static str) {
    let cut = cause != "none";
    // Keep callsite interest mixed even under parallel tests. run polls the
    // processor and publisher together on this current-thread runtime.
    let _off = tracing::Dispatch::new(
        tracing_subscriber::registry().with(tracing::level_filters::LevelFilter::OFF),
    );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let reporter = tracing_subscriber::registry().with(Witness(seen.clone()));
    // The expected interval is fixed before observing the publication.
    // Measure RMS separately from byte order, sign and length.
    let expected = &slot.pcm[START * F..END * F];
    let rms = frame_rms(expected);
    let mut inspected = 0;
    let run = run_inspected(slot.clone(), enabled, |u| {
        assert!(exact_clip(u, expected, rms));
        inspected += 1;
    });
    let result = tokio::time::timeout(Duration::from_secs(6), run.with_subscriber(reporter))
        .await
        .unwrap();
    assert_eq!(inspected, 1);
    assert_eq!(
        *seen.lock().unwrap(),
        [Trigger {
            kept: Some(15),
            votes: Some(votes),
            cut: Some(cut),
            cause: Some(cause),
        }]
    );
    assert_eq!(
        result,
        json!({
            "enabled": enabled, "detected": 1, "selected": 1, "published": 1,
            "dropped": 0, "no_speech": 0, "incomplete": 0, "guard": 0,
            "followups": 0, "replies": [], "clips": [{
                "start": START * F, "end": END * F, "matches": 1, "parent": null,
                "kind": UtteranceKind::Command as i32, "score": 0.9_f32, "rms": rms,
                "solo": true, "ambiguous": false, "leading_speech_cut": cut,
            }]
        })
    );
}

#[test]
fn unchanged_energy_does_not_hide_altered_samples_or_invalid_rms() {
    let slot = scene(18, &[1024; 4], 55, None);
    let expected = &slot.pcm[START * F..END * F];
    let rms = frame_rms(expected);
    let mut u = AudioUtterance {
        sample_rate: 16_000,
        pcm_f32le: expected.iter().flat_map(|s| s.to_le_bytes()).collect(),
        rms,
        ..Default::default()
    };
    assert!(exact_clip(&u, expected, rms));
    u.rms = rms.next_up();
    assert!(!exact_clip(&u, expected, rms));
    u.rms = rms;
    u.sample_rate = 16_001;
    assert!(!exact_clip(&u, expected, rms));
    u.sample_rate = 16_000;
    for byte in [3, u.pcm_f32le.len() - 1] {
        u.pcm_f32le[byte] ^= 0x80;
        assert!(!exact_clip(&u, expected, rms));
        u.pcm_f32le[byte] ^= 0x80;
    }
    u.pcm_f32le.push(0);
    assert!(!exact_clip(&u, expected, rms));
    u.pcm_f32le.pop();
    for bad in [0.0, f32::NAN, f32::INFINITY] {
        u.rms = bad;
        assert!(!exact_clip(&u, expected, bad));
    }
    u.rms = rms;
    u.pcm_f32le.truncate(u.pcm_f32le.len() - 4);
    assert!(!exact_clip(&u, expected, rms));
}

#[test]
fn moving_one_quiet_vote_changes_the_clause_mark_on_the_same_publication() {
    replay(async {
        tokio::time::pause();
        // [14,18) and [55,60) are separated by 37 low-level frames.
        // The weak vote starts the retained VAD at gap 31 or 32 instead.
        let a = scene(18, &[1024; 4], 55, Some((49, 0.35)));
        let b = scene(18, &[1024; 4], 55, Some((50, 0.35)));
        assert!(a.pcm == b.pcm);
        assert_eq!((a.scores[49][0], a.scores[50][0]), (0.35, 0.01));
        let mut expected = a.scores.clone();
        expected.swap(49, 50);
        assert_eq!(b.scores, expected);
        for enabled in [false, true] {
            for (slot, cause) in [(&a, "clause"), (&b, "none"), (&b, "none"), (&a, "clause")] {
                check(slot.clone(), enabled, 6, cause).await;
            }
        }
    });
}

#[test]
fn clause_requires_sustained_audibility_and_both_marks_can_survive_the_shift() {
    replay(async {
        tokio::time::pause();
        let weak = Some((49, 0.35));
        check(scene(18, &[1024; 4], 55, None), true, 5, "none").await;
        check(
            scene(18, &[1024; 4], 55, Some((49, 0.35_f32.next_down()))),
            true,
            5,
            "none",
        )
        .await;
        check(scene(18, &[1024; 3], 55, weak), true, 6, "none").await;
        check(scene(18, &[1024, 1024, 32, 32], 55, weak), true, 6, "none").await;
        // Four VAD votes need three audible frames, including a split pattern.
        check(scene(18, &[1024, 32, 1024, 32], 55, weak), true, 6, "none").await;
        check(
            scene(18, &[1024, 32, 1024, 1024], 55, weak),
            true,
            6,
            "clause",
        )
        .await;
        // With no weak vote a gap of seven frames connects, eight does not.
        check(scene(44, &[1024; 3], 51, None), true, 9, "connected").await;
        check(scene(43, &[1024; 3], 51, None), true, 9, "none").await;
        for enabled in [false, true] {
            for vote in [None, Some((49, 0.35)), Some((50, 0.35))] {
                let extra = u64::from(vote.is_some());
                check(
                    scene(36, &[1024; 4], 55, vote),
                    enabled,
                    5 + extra,
                    "clause",
                )
                .await;
                check(
                    scene(45, &[1024; 3], 51, vote),
                    enabled,
                    9 + extra,
                    "connected",
                )
                .await;
            }
        }
    });
}
