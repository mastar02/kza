//! Exact sliding half-open windows over virtual millisecond intervals.
//! A canceled call may continue until due. A busy reply reserves no time.
use super::*;

#[derive(Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    reserved: u64,
}

#[derive(serde::Serialize)]
struct Load {
    starts: usize,
    starts_5s: usize,
    busy_ms: u64,
    busy_5s_ms: u64,
    reserved_ms: u64,
    reserved_5s_ms: u64,
}

fn load(spans: &[Span]) -> Load {
    let width = WINDOW.as_millis() as u64;
    // The count peaks at a start. For occupied time the slope can
    // decrease at a start or when a right edge meets an interval end.
    let peak = |end: fn(&Span) -> u64| {
        spans
            .iter()
            .flat_map(|s| [s.start, end(s).saturating_sub(width)])
            .map(|t| {
                spans
                    .iter()
                    .map(|s| end(s).min(t + width).saturating_sub(s.start.max(t)))
                    .sum::<u64>()
            })
            .max()
            .unwrap_or(0)
    };
    Load {
        starts: spans.len(),
        starts_5s: spans
            .iter()
            .enumerate()
            .map(|(i, s)| spans[i..].partition_point(|t| t.start < s.start + width))
            .max()
            .unwrap_or(0),
        busy_ms: spans.iter().map(|s| s.end - s.start).sum(),
        busy_5s_ms: peak(|s| s.end),
        reserved_ms: spans.iter().map(|s| s.reserved - s.start).sum(),
        reserved_5s_ms: peak(|s| s.reserved),
    }
}

fn group(run: &Run, keep: impl Fn(&Clip) -> bool) -> Value {
    let ms = |t: Instant| {
        let d = t - run.arrivals[0];
        assert!(d.subsec_nanos().is_multiple_of(1_000_000));
        d.as_millis() as u64
    };
    let lane = |accept: fn(usize) -> bool| {
        let spans: Vec<_> = run
            .calls
            .iter()
            .filter(|c| keep(&run.clips[c.row]) && accept(c.stage))
            .map(|c| Span {
                start: ms(c.start),
                end: ms(c.end),
                reserved: ms(if c.result == "dropped" {
                    c.due.max(c.end)
                } else {
                    c.end
                }),
            })
            .collect();
        load(&spans)
    };
    json!({"cpu":lane(|s| s == CPU), "signal":lane(|s| s == SIGNAL), "gpu":lane(|s| s != CPU)})
}

pub(super) fn summary(run: &Run) -> Value {
    let last = run.calls.iter().map(|c| c.end).max().unwrap();
    let mut out = json!({
        "last_end_ms": (last - run.arrivals[0]).as_millis(),
        "drain_ms": last.saturating_duration_since(run.cutoff).as_millis(),
        "overall":group(run, |_| true), "by_class":{}, "by_room":{}
    });
    for kind in [DIRECT, CUT, TALK] {
        out["by_class"][kind] = group(run, |c| c.kind == kind);
    }
    for (i, room) in ROOMS.iter().enumerate() {
        out["by_room"][*room] = group(run, |c| c.room == i);
    }
    out
}

#[test]
fn rw5_windows_count_starts_once_and_clip_both_edges() {
    let mut spans = [0, 1000, 2000, 3000, 4000, 5000].map(|start| Span {
        start,
        end: start + 400,
        reserved: start + 400,
    });
    let base = load(&spans);
    assert_eq!((base.starts_5s, base.busy_5s_ms), (5, 2000));
    spans[5] = Span {
        start: 4750,
        end: 4850,
        reserved: 5150,
    };
    let early = load(&spans);
    assert_eq!((early.starts_5s, early.busy_5s_ms), (6, 2100));
    assert_eq!((early.reserved_ms, early.reserved_5s_ms), (2400, 2250));
    assert_eq!(load(&[]).starts_5s, 0);
}
