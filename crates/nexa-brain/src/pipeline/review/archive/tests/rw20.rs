//! RW20. Isolate real signal dispatches after each row's own transcript
//! and CPU comparison. One dispatch per virtual minute is a synthetic load
//! assumption. Neither live throughput nor authorization is inferred.
use super::{signal_trials as trials, *};
use crate::pipeline::review::{COMPARISON_RPC, Purpose};
use nexa_proto::v1::{WakeRates, WakeReplay};

const NOW: u64 = 14_000;
const ROWS: usize = 96;
const FOCUS: usize = 90; // One-based archive index. Every fourth row is ambient.
const NAMES: [&str; 3] = ["neutral", "peak", "hp100"];
const TEXT: &str = "frase de prueba";
type Trace = [[usize; 3]; ROWS];
type Result<T = ()> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Peaks {
    Neither,
    Only11,
    Only12,
    Both,
    HighPrimary,
    Tail,
}

fn comparison_read(peaks: Peaks) -> TranscribeResponse {
    use Peaks::*;
    let high = |on| Some(if on { 0.75 } else { 0.25 });
    // All three clocks refer to the tenth source frame of a 25-frame
    // crop. The tail control stays within the decoder's ten extra frames.
    let (frame_11, frame_12) = if peaks == Tail { (33, 36) } else { (11, 12) };
    TranscribeResponse {
        model_id: comparison::MODEL.into(),
        wake_replay: Some(WakeReplay {
            recipe: "oww-p12-v1".into(),
            primary_peak: high(peaks == HighPrimary),
            probe_peak: Some(0.25),
            primary_frame: 10,
            probe_frame: 10,
            rates: Some(WakeRates {
                recipe: "oww-tempo-v1".into(),
                peak_11: high(!matches!(peaks, Neither | Only12)),
                peak_12: high(!matches!(peaks, Neither | Only11)),
                frame_11,
                frame_12,
            }),
            ..Default::default()
        }),
        ..response(TEXT)
    }
}

fn stage(a: &mut Archive, id: usize, kind: K, peaks: Peaks) -> Result {
    let mut u = trials::paired(id as u64, kind);
    if kind == K::FollowUp {
        u.follow_up_of = format!("clip-{}", id - 1);
    } else if kind == K::Command {
        u.uncontested_wake = true;
        u.wake_score = 0.9;
    }
    let speech = (kind == K::Ambient).then(|| speech(&[]));
    assert!(a.insert(0, 1_000, &u, NOW, speech));
    let (short, _) = a.next("es").ok_or("short read")?;
    assert_eq!(short, id as u64);
    a.finish(short, Ok(&trials::result(TEXT)));
    let (cpu, request) = a
        .comparison(NOW + COMPARISON_RPC.as_millis() as u64)
        .ok_or("CPU read")?;
    assert_eq!(cpu, short);
    assert!(request.include_wake_rates && request.pcm_f32le == u.pcm_f32le);
    let read = comparison_read(peaks);
    a.finish_comparison(cpu, Ok(&read));
    let row = &a.rows[id - 1];
    assert!(row.signals.is_some() && row.comparison.check == Check::Done);
    let replay = read.wake_replay.ok_or("primary")?;
    let rates = replay.rates.ok_or("tempos")?;
    assert_eq!(
        json!(row.comparison.replay)["primary_peak"],
        json!(replay.primary_peak)
    );
    assert_eq!(
        json!(row.comparison.rate_replay),
        json!({
            "peak_11": rates.peak_11, "frame_11": rates.frame_11,
            "peak_12": rates.peak_12, "frame_12": rates.frame_12,
        })
    );
    assert!(row.admitted.is_none() && !row.possible_miss());
    Ok(())
}

fn completions(trace: &Trace, through: usize) -> [usize; 3] {
    std::array::from_fn(|i| trace.iter().filter(|t| t[i] <= through).count())
}

async fn measure(kind: K, peaks: Peaks, others: &[usize], interrupt: bool) -> Result<Trace> {
    let mut a = Archive::new().ok_or("archive")?;
    for id in 1..=ROWS {
        let (source, levels) = if id == FOCUS || others.contains(&id) {
            (kind, peaks)
        } else if id % 4 == 0 {
            (K::Ambient, Peaks::Neither)
        } else {
            (K::Command, Peaks::Neither)
        };
        stage(&mut a, id, source, levels)?;
    }
    assert_eq!(a.rows.iter().filter(|r| r.request()).count(), 72);
    let mut trace = [[0; 3]; ROWS];
    let mut stopped_at = None;
    let mut now = NOW;
    for dispatch in 1..=3 * ROWS + usize::from(interrupt) {
        tokio::time::advance(MINUTE).await;
        now += MINUTE.as_millis() as u64;
        assert!(!a.purge(now));
        let expiry = a.next_deadline(now, Instant::now()).ok_or("expiry")?;
        let mut job = a.next_work("es", now, expiry).ok_or("missing signal")?;
        let Purpose::Signal(mut ticket) = job.purpose else {
            return Err("not a signal");
        };
        assert!(a.signal_current(job.id, ticket, now));
        let id = job.id as usize;
        let row = &mut trace[id - 1];
        let slot = row.iter().position(|&s| s == 0).ok_or("duplicate")?;
        if id == FOCUS {
            use signal_dsp::Profile::*;
            let profile = [Neutral, Peak, Hp100][slot];
            let expected = signal_dsp::render(&job.input.pcm_f32le, profile).ok_or("render")?;
            assert!(ticket.prepare(&mut job.input));
            assert!(job.input.pcm_f32le == expected);
        }
        if interrupt && id == FOCUS && slot == 1 && stopped_at.is_none() {
            stopped_at = Some(dispatch);
            a.finish_signal(job.id, ticket, Err(Failure::Interrupted));
            assert!(!a.signal_current(job.id, ticket, now));
            continue;
        }
        a.finish_signal(job.id, ticket, Ok(&trials::result(TEXT)));
        // Check the named view after dispatch. No text or score enters the
        // test's scheduling loop. A retry is not an additional completion.
        let r = &a.rows[id - 1];
        let card = r
            .signals
            .as_ref()
            .ok_or("views")?
            .card(&a.cipher, r, Detail::TurnSignals);
        assert_eq!(card[NAMES[slot]]["status"], "done");
        row[slot] = dispatch;
    }
    assert_eq!(stopped_at.is_some(), interrupt);
    assert!(a.next_work("es", now, a.rows[0].deadline).is_none());
    assert!(trace.iter().all(|&[n, p, h]| n > 0 && n < p && p < h));
    let focus = trace[FOCUS - 1];
    let before = completions(&trace, focus[1] - 1)[2];
    let at_120 = completions(&trace, 120);
    let at_180 = completions(&trace, 180);
    let other_slots: Vec<_> = others.iter().map(|&i| trace[i - 1]).collect();
    eprintln!(
        "RW20 {kind:?} {peaks:?} focus={focus:?} interrupted_peak={stopped_at:?} others={other_slots:?} closed_before_peak={before} done_by_120={at_120:?} done_by_180={at_180:?} drained={ROWS}"
    );
    Ok(trace)
}

// Compare the same origins, queue and interruption with and without the
// detector discrepancy. Never require the present wait to persist.
fn impact(base: &Trace, trace: &Trace, others: &[usize]) {
    let (mut neutrals, mut ambient, mut later, mut max_delay) = (0, 0, 0, 0);
    for (i, (old, new)) in base.iter().zip(trace).enumerate() {
        let id = i + 1;
        neutrals += usize::from(new[0] != old[0]);
        ambient += usize::from(id % 4 == 0 && old != new);
        if id != FOCUS && !others.contains(&id) && new[2] > old[2] {
            later += 1;
            max_delay = max_delay.max(new[2] - old[2]);
        }
    }
    eprintln!(
        "RW20 moved_neutrals={neutrals} moved_ambient_rows={ambient} later_peers={later} max_peer_delay={max_delay}"
    );
}

#[tokio::test(start_paused = true)]
async fn rw20_wait_for_active_variants_after_a_paired_cpu_pass() -> Result {
    for kind in [K::FollowUp, K::Command] {
        let base = measure(kind, Peaks::Neither, &[], false).await?;
        for peaks in [
            Peaks::Only11,
            Peaks::Only12,
            Peaks::Both,
            Peaks::HighPrimary,
            Peaks::Tail,
        ] {
            let trace = measure(kind, peaks, &[], false).await?;
            impact(&base, &trace, &[]);
            if peaks == Peaks::Both {
                assert!(trace[FOCUS - 1][2] <= 180);
                assert!(trace[FOCUS - 1][2] < base[FOCUS - 1][2]);
                check_schedule(&base, &trace, &[], 4);
            } else {
                assert_eq!(trace, base);
            }
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw20_several_discrepancies_and_an_interrupted_peak() -> Result {
    for (others, interrupt) in [(&[22, 54][..], false), (&[][..], true)] {
        let base = measure(K::FollowUp, Peaks::Neither, others, interrupt).await?;
        let trace = measure(K::FollowUp, Peaks::Both, others, interrupt).await?;
        impact(&base, &trace, others);
        if interrupt {
            assert!(trace[FOCUS - 1][2] < base[FOCUS - 1][2]);
            assert!(trace[FOCUS - 1][2] <= 180);
            check_schedule(&base, &trace, others, 6);
        } else {
            for id in others.iter().copied().chain([FOCUS]) {
                assert!(trace[id - 1][2] < base[id - 1][2]);
            }
            check_schedule(&base, &trace, others, 18);
        }
    }
    Ok(())
}

fn check_schedule(base: &Trace, trace: &Trace, others: &[usize], bound: usize) {
    for (i, (old, new)) in base.iter().zip(trace).enumerate() {
        let id = i + 1;
        assert_eq!(old[0], new[0]);
        if id % 4 == 0 {
            assert_eq!(old, new);
        } else if id != FOCUS && !others.contains(&id) {
            assert!(new[2] <= old[2] + bound, "id={id} {old:?} -> {new:?}");
        }
    }
}

// A large backfill may contain far more disagreements than a quiet
// installation. Reconstruct exactly which overtakes were possible from
// the dispatched rows, independently of the archive's counter.
#[tokio::test(start_paused = true)]
async fn rw20_reserved_slots_do_not_accumulate_or_displace_a_neutral() -> Result {
    let dense: Vec<_> = (49..=ROWS).filter(|i| i % 4 != 0 && *i != FOCUS).collect();
    let base = measure(K::Command, Peaks::Neither, &dense, false).await?;
    let trace = measure(K::Command, Peaks::Both, &dense, false).await?;
    let mut slots = [(0, 0); 3 * ROWS];
    for (i, row) in trace.iter().enumerate() {
        assert_eq!(base[i][0], row[0]);
        if (i + 1) % 4 == 0 {
            assert_eq!(base[i], *row);
        }
        for (view, dispatch) in row.iter().enumerate() {
            slots[*dispatch - 1] = (i + 1, view);
        }
    }
    let (mut count, mut bypassed) = (0, 0);
    for (time, &(id, view)) in slots.iter().enumerate() {
        assert!(id > 0);
        if id % 4 == 0 || view == 0 {
            continue;
        }
        count += 1;
        let oldest = (1..=ROWS)
            .filter(|n| n % 4 != 0)
            .find(|n| trace[n - 1][0] <= time && trace[n - 1][2] > time)
            .ok_or("eligible non-ambient variant")?;
        if oldest != id {
            assert!(oldest < id && id >= 49 && oldest < 49);
            assert_eq!(count % 8, 0);
            bypassed += 1;
        }
    }
    assert_eq!(dense.len() + 1, 36);
    assert_eq!(count, 144);
    assert!(bypassed > 1 && bypassed <= count / 8);
    eprintln!("RW20 eligible=36 overtakes={bypassed} charged={count}");
    Ok(())
}

// Present a contested turn repeatedly. A failed neutral, or a second
// interruption on the same variant, must yield it to the ordinary order.
#[tokio::test(start_paused = true)]
async fn rw20_no_priority_on_incomplete_neutral_or_second_retry() -> Result {
    use Failure::{Busy, Interrupted};
    for failures in [
        None,
        Some([Busy, Busy]),
        Some([Interrupted, Interrupted]),
        Some([Interrupted, Busy]),
        Some([Busy, Interrupted]),
    ] {
        let mut a = Archive::new().ok_or("archive")?;
        stage(&mut a, 1, K::Command, Peaks::Neither)?;
        stage(&mut a, 2, K::Command, Peaks::Both)?;
        let expiry = a.next_deadline(NOW, Instant::now()).ok_or("expiry")?;
        a.order.variant_position = 7;
        for id in 1..=2 {
            let j = a.next_signal(NOW, expiry).ok_or("neutral")?;
            assert_eq!(j.id, id);
            assert_eq!(a.order.variant_position, 7);
            let Purpose::Signal(t) = j.purpose else {
                return Err("signal");
            };
            if failures.is_none() && id == 2 {
                a.finish_signal(id, t, Err(Failure::Quality));
            } else {
                a.finish_signal(id, t, Ok(&trials::result(TEXT)));
            }
        }
        if let Some(pair) = failures {
            for fail in pair {
                a.order.variant_position = 7;
                let j = a.next_signal(NOW, expiry).ok_or("variant")?;
                assert_eq!(j.id, 2);
                assert_eq!(a.order.variant_position, 0);
                let Purpose::Signal(t) = j.purpose else {
                    return Err("signal");
                };
                a.finish_signal(j.id, t, Err(fail));
            }
        }
        a.order.variant_position = 7;
        let ordinary = a.next_signal(NOW, expiry).ok_or("FIFO")?;
        assert_eq!(ordinary.id, 1);
        assert_eq!(a.order.variant_position, 0);
        let Purpose::Signal(t) = ordinary.purpose else {
            return Err("signal");
        };
        a.finish_signal(ordinary.id, t, Ok(&trials::result(TEXT)));
        for (id, name) in [(1, "hp100"), (2, "peak"), (2, "hp100")] {
            let next = a.next_signal(NOW, expiry).ok_or("unused turn")?;
            assert_eq!(next.id, id);
            let Purpose::Signal(t) = next.purpose else {
                return Err("signal");
            };
            a.finish_signal(id, t, Ok(&trials::result(TEXT)));
            let r = &a.rows[id as usize - 1];
            let card = r
                .signals
                .as_ref()
                .ok_or("views")?
                .card(&a.cipher, r, Detail::TurnSignals);
            assert_eq!(card[name]["status"], "done");
            assert_eq!(
                card["neutral"]["status"] == "done",
                id == 1 || failures.is_some()
            );
        }
        assert!(a.next_signal(NOW, expiry).is_none());
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw20_only_complete_tempo_blocks_inside_a_checked_crop() -> Result {
    let mut a = Archive::new().ok_or("archive")?;
    stage(&mut a, 1, K::Command, Peaks::Both)?;
    let c = &a.rows[0].comparison;
    // 11 and 12 complete derived blocks both require 800 ms.
    for (duration, eligible) in [
        (0, false),
        (1, false),
        (799, false),
        (800, true),
        (12_000, true),
        (12_001, false),
        (u32::MAX, false),
    ] {
        assert_eq!(
            c.tempo_disagreement(duration),
            eligible,
            "duration={duration}"
        );
    }
    Ok(())
}
