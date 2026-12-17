//! A watch can be busy while a grant reaches its own time limit. The sample
//! and its source clock can still be fresh. Use only synthetic in-memory data.
use super::*;
use std::{sync::mpsc as sync, thread};

fn across_limit<T: Send + Sync>(tx: watch::Sender<T>, c: &Case, work: PrivateProbe) {
    let (ready, held) = sync::channel();
    let (checking, receive) = sync::channel();
    let limit = c.end.at + Duration::from_millis(240);
    let ok = thread::scope(|scope| {
        let owner = scope.spawn(move || {
            assert!(!tx.send_if_modified(|_| {
                ready.send(()).unwrap();
                receive.recv_timeout(Duration::from_secs(2)).unwrap();
                // Release the writer only after the grant expires.
                thread::sleep(limit.saturating_duration_since(Instant::now()));
                false
            }));
            tx
        });
        held.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(Instant::now() < limit);
        checking.send(()).unwrap();
        let live = work.active();
        let _unchanged = owner.join().unwrap();
        live
    });
    let now = AmbientStamp::now();
    assert!(now.at >= limit && now.accepts(c.end));
    assert!(
        !ok,
        "time spent checking the watch counts against the grant"
    );
}

fn exercise(wait_for_state: bool) {
    let mut c = Case::new();
    let (state, capture) = watch::channel(running());
    let (tx, demand) = watch::channel(AmbientDemand::for_test(3));
    let witness = Witness(Arc::new(AtomicBool::new(true)));
    c.window.incomplete.as_mut().unwrap().scope = Some(Scope::new(witness, capture));
    let _keys = c.renew(MAX_MS - 240);
    let probe = |n| c.source.probe(position(&c, n), 42, 3, &demand).unwrap();
    for n in 1..=32 {
        probe(n).finish(Some(c.end), 0.1, None);
    }
    let work = probe(33);
    assert!(work.active());
    if wait_for_state {
        across_limit(state, &c, work);
    } else {
        across_limit(tx, &c, work);
    }
}

#[test]
fn grant_budget_includes_checking_unchanged_demand() {
    exercise(false);
}

#[test]
fn grant_budget_includes_checking_unchanged_capture_state() {
    exercise(true);
}
