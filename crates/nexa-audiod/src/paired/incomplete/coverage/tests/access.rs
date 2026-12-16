//! Meter-only experiment. Compare the same stream and a forced collision,
//! not the probability of that collision. No change to the live gate.
use super::*;
use std::sync::RwLock;

fn clock(mut base: AmbientStamp, ms: u64) -> AmbientStamp {
    base.at += Duration::from_millis(ms);
    base.unix_ms += ms;
    base.source_bound_ms = base.unix_ms;
    base
}

// Projection inside Hub::coverage, after the independent permit checks
// exercised by paired::incomplete::tests::coverage::access.
fn block(m: &Meter, now: AmbientStamp) -> Option<PrivateWakeCoverage> {
    if !m.current(5, now) || !now.accepts(m.last?.bound) {
        return None;
    }
    m.closed
}

#[test]
fn shared_reads_can_survive_a_preflight_overlap_but_never_a_write() {
    for (overlap, expected) in [
        ("none", [601, 601]),
        ("ready", [600, 601]),
        ("finish", [600, 600]),
    ] {
        let old = Mutex::new(Meter::default());
        let trial = RwLock::new(Meter::default());
        let base = AmbientStamp::now();
        let first = u64::from(WARM) + BLOCK;
        let mut next = 1;
        let mut valid = [0, 0];
        for check in 0..=600 {
            let at = first * 80 + check * 1_000;
            let now = clock(base, at);
            let frame = |number| Position {
                number,
                span: 1,
                bound: clock(base, number * 80),
            };
            // At 300 s a new frame is due. Freeze it just before its
            // eligibility check completes or before its counters advance.
            let collide = check == 300 && overlap != "none";
            let through = at / 80 - u64::from(collide);
            while next <= through {
                let p = frame(next);
                let bits = Some((next % 187 == 1, next % 311 == 1));
                old.try_lock().unwrap().advance(5, p, bits);
                trial.try_write().unwrap().advance(5, p, bits);
                next += 1;
            }
            // Exactly one attempt per meter. Missing entries always
            // invalidate the run, even when later counts agree again.
            let baseline = collide.then(|| old.try_lock().unwrap());
            let reader = (collide && overlap == "ready").then(|| trial.try_read().unwrap());
            let _writer = (collide && overlap == "finish").then(|| trial.try_write().unwrap());
            let a = old.try_lock().ok().and_then(|m| block(&m, now));
            let b = trial.try_read().ok().and_then(|m| block(&m, now));
            if let Some(meter) = reader {
                assert_eq!(frame(next).bound.at, now.at);
                assert!(meter.ready(5, frame(next)));
                assert!(baseline.as_ref().unwrap().ready(5, frame(next)));
                assert!(trial.try_write().is_err());
                assert_eq!(a, None);
                assert_eq!(b, block(&meter, now));
                assert!(b.is_some());
            } else {
                assert_eq!(a, b);
            }
            valid[0] += i32::from(a.is_some());
            valid[1] += i32::from(b.is_some());
        }
        assert_eq!(valid, expected, "{overlap}");
        let stale = clock(base, (next - 1) * 80 + 2_080);
        assert!(block(&old.try_lock().unwrap(), stale).is_none());
        assert!(block(&trial.try_read().unwrap(), stale).is_none());
    }
}
