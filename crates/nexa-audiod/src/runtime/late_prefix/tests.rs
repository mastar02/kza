//! LP5. Artificial times and coherent mono/stereo frames.
use super::*;

fn stamp(at: Instant, number: u64) -> AmbientStamp {
    AmbientStamp {
        at: at + Duration::from_millis(80 * number),
        unix_ms: 10_000 + 80 * number,
        source_bound_ms: 9_900 + 80 * number,
    }
}

fn origin(at: Instant, index: u64) -> FrameOrigin {
    FrameOrigin {
        index,
        bound: stamp(at, index),
        channels: None,
    }
}

#[test]
fn cutoff_is_exact_and_a_weak_frame_must_touch_the_run() {
    let at = Instant::now();
    let mut history = History::default();
    for (speech, rms, level) in [
        (0., 0., Level::Other),
        (0., 0.004, Level::Quiet),
        (0.20_f32.next_down(), 0.004_f32.next_up(), Level::Weak),
        (0.13, 0.006_f32.next_down(), Level::Weak),
        (0.13, 0.006, Level::Other),
        (0.20, 0.004, Level::Other),
        (0.5_f32.next_down(), 0.006, Level::Other),
        (0.50, 0.006_f32.next_down(), Level::Other),
        (0.50, 0.006, Level::Strong),
    ] {
        let id = history.last.map_or(1, |(_, n, _)| n + 1);
        assert!(history.observe(0, Some(at), Some(origin(at, id)), speech, rms));
        assert!(history.levels[24] == level);
    }
}

#[test]
fn missing_or_reversed_arrival_unknown_vad_span_or_frame_is_not_quiet() {
    let at = Instant::now();
    let first = origin(at, 1);
    let next = origin(at, 2);
    let mut unknown = next;
    unknown.bound.source_bound_ms = 0;
    let arrival = first.bound.at;
    for (span, arrived, frame, vad) in [
        (0, None, Some(next), 0.),
        (0, Some(at), Some(next), 0.),
        (1, Some(arrival), Some(next), 0.),
        (0, Some(arrival), None, 0.),
        (0, Some(arrival), Some(unknown), 0.),
        (0, Some(arrival), Some(origin(at, 3)), 0.),
        (0, Some(arrival), Some(first), 0.),
        (0, Some(arrival), Some(next), f32::NAN),
        (0, Some(arrival), Some(next), -0.01),
        (0, Some(arrival), Some(next), 1.01),
    ] {
        let mut history = History::default();
        assert!(history.observe(0, Some(arrival), Some(first), 0., 0.001));
        assert!(!history.observe(span, arrived, frame, vad, 0.001));
        assert!(history.levels.iter().all(|s| *s == Level::Unknown));
    }
}

struct Scene {
    history: History,
    frames: VecDeque<PrerollFrame>,
    tx: watch::Sender<AmbientDemand>,
    now: AmbientStamp,
}

impl Scene {
    fn new() -> Self {
        Self::starting_at(10)
    }

    fn starting_at(first: u64) -> Self {
        let at = Instant::now();
        let (mut writer, mut reader) = channel_comparison::queue(2);
        let mut frames = VecDeque::new();
        let mut history = History::default();
        for index in 1..=25 {
            let voice = index >= first;
            let code = if voice { 1024_i16 } else { 32_i16 };
            let vad = if voice { 0.5 } else { 0.01 };
            let samples = [f32::from(code) / 32768.; FRAME_SAMPLES];
            let mut stamp = origin(at, index);
            writer.record(&samples, &[code, -256].repeat(FRAME_SAMPLES), 0, 7, 0, None);
            reader.consumed += FRAME_SAMPLES as u64;
            stamp.channels = reader.take(Some(7)).and_then(|f| f.classify(vad, false));
            assert!(stamp.channels.is_some());
            assert!(history.observe(1, Some(stamp.bound.at), Some(stamp), vad, samples[0]));
            frames.push_back((samples, voice, Some(stamp)));
        }
        Self {
            history,
            frames,
            tx: watch::channel(AmbientDemand::for_test(7)).0,
            now: stamp(at, 26),
        }
    }

    fn clip(&self) -> Recording {
        self.with_floor(None)
    }

    fn with_floor(&self, voiced_floor: Option<f32>) -> Recording {
        let mut frames = self.frames.clone();
        let trigger = frames.pop_back().unwrap_or_else(|| panic!("W0"));
        let mut rec = Recording::new(UtteranceKind::Command, 0.92);
        rec.uncontested_wake = true;
        rec.time = self.now.unix_ms - 80;
        rec.lab_margin = self.history.prepare(
            &frames,
            9,
            PrefixGuard::default(),
            PrefixGuard::default(),
            &self.tx.subscribe(),
            voiced_floor,
        );
        for (pcm, _, origin) in frames.iter().skip(9).chain([&trigger]) {
            rec.append_stamped(pcm, *origin);
        }
        rec
    }

    fn publish(&self, mut rec: Recording) -> Recording {
        if let Some(margin) = rec.lab_margin.take() {
            margin.apply(&mut rec, self.now);
        }
        rec
    }
}

#[test]
fn delivered_bound_and_channel_totals_include_the_same_original_margin() {
    let scene = Scene::new();
    let clip = scene.clip();
    let wake_ms = clip.time;
    let rms = clip.decision_rms();
    assert_eq!(clip.audio_start_bound(scene.now), 9_900 + 10 * 80);
    let result = scene.publish(clip);
    assert_eq!(result.time, wake_ms);
    assert_eq!(result.audio_start_bound(scene.now), 9_900 + 6 * 80);
    assert_eq!(result.decision_rms().to_bits(), rms.to_bits());
    let Some(totals) = result.channels.and_then(|t| t.report(result.samples.len())) else {
        panic!("incomplete totals")
    };
    assert_eq!((totals.voice_frames, totals.background_frames), (16, 4));
    assert_eq!(
        totals.background_energy,
        [4 * 1280 * 32 * 32, 4 * 1280 * 256 * 256]
    );
}

#[test]
fn no_revival_after_a_clock_break_channel_gap_or_demand_change() {
    let mut scene = Scene::new();
    let baseline = 16 * FRAME_SAMPLES;
    let mut frame = scene.frames[6].2.unwrap_or_else(|| panic!("missing stamp"));
    let original = frame;
    frame.bound.unix_ms += 3;
    scene.frames[6].2 = Some(frame);
    assert_eq!(scene.publish(scene.clip()).samples.len(), baseline);
    scene.frames[6].2 = Some(FrameOrigin {
        channels: None,
        ..original
    });
    let result = scene.publish(scene.clip());
    assert_eq!(result.samples.len(), baseline);
    assert!(result.channels.is_some());
    scene.frames[6].2 = Some(original);
    let before = scene.clip();
    assert!(before.lab_margin.is_some());
    scene.tx.send_replace(AmbientDemand::default());
    scene.tx.send_replace(AmbientDemand::for_test(7));
    assert_eq!(scene.publish(before).samples.len(), baseline);
    let mut clip = scene.clip();
    clip.append_stamped(&[0.; FRAME_SAMPLES], None);
    assert_eq!(scene.publish(clip).samples.len(), baseline + FRAME_SAMPLES);
}

#[test]
fn only_an_unmarked_uncontested_primary_can_receive_the_margin() {
    for (scene, floor) in [(Scene::new(), None), (Scene::starting_at(9), Some(0.002))] {
        for veto in [
            |r: &mut Recording| r.uncontested_wake = false,
            |r: &mut Recording| r.ambiguous_source = true,
            |r: &mut Recording| r.follow_up_of = Some(r.id),
            |r: &mut Recording| r.kind = UtteranceKind::RecoveredCommand,
            |r: &mut Recording| r.kind = UtteranceKind::MultiRateWake,
            |r: &mut Recording| r.kind = UtteranceKind::FollowUp,
            |r: &mut Recording| r.disputed_tail_cut = true,
            |r: &mut Recording| r.cut_owned_by = Some(4),
            |r: &mut Recording| onset_debt::mark(r, true),
        ] {
            let mut clip = scene.with_floor(floor);
            assert!(clip.lab_margin.is_some());
            veto(&mut clip);
            let cut = clip.clipped_prefix();
            let result = scene.publish(clip);
            assert_eq!(result.samples.len(), 16 * FRAME_SAMPLES);
            assert_eq!(result.clipped_prefix(), cut);
        }
    }
}

#[test]
fn restored_voice_has_its_own_bound_and_stereo_totals() {
    let scene = Scene::starting_at(9);
    let before = scene.with_floor(Some(0.002));
    let rms = before.decision_rms().to_bits();
    assert_eq!(before.audio_start_bound(scene.now), 9_900 + 10 * 80);
    let result = scene.publish(before);
    assert_eq!(result.audio_start_bound(scene.now), 9_900 + 9 * 80);
    assert_eq!(result.samples.len(), 17 * FRAME_SAMPLES);
    assert_eq!(result.onset_samples, FRAME_SAMPLES);
    assert_eq!(result.decision_rms().to_bits(), rms);
    let Some(totals) = result.channels.and_then(|t| t.report(result.samples.len())) else {
        panic!("incomplete totals")
    };
    assert_eq!((totals.voice_frames, totals.background_frames), (17, 0));
    assert_eq!(
        totals.voice_energy,
        [17 * 1280 * 1024 * 1024, 17 * 1280 * 256 * 256]
    );

    let stale = scene.with_floor(Some(0.002));
    scene.tx.send_replace(AmbientDemand::default());
    assert_eq!(scene.publish(stale).samples.len(), 16 * FRAME_SAMPLES);
}

#[test]
fn voiced_margin_requires_one_strong_omission_after_verified_quiet() {
    let eligible = |scene: &Scene| scene.with_floor(Some(0.002)).lab_margin.is_some();
    let mut scene = Scene::starting_at(9);
    assert!(eligible(&scene));
    assert!(!eligible(&Scene::starting_at(8)));
    assert!(!eligible(&Scene::starting_at(10)));
    assert!(scene.clip().lab_margin.is_none());
    assert!(scene.with_floor(Some(0.011)).lab_margin.is_none());
    assert!(scene.with_floor(Some(f32::NAN)).lab_margin.is_none());
    for i in 0..13 {
        let old = scene.history.levels[i];
        scene.history.levels[i] = Level::Weak;
        assert!(!eligible(&scene));
        scene.history.levels[i] = old;
    }
    scene.frames[8].2 = None;
    assert!(!eligible(&scene));
}
