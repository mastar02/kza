//! A source's existing lease alone owns the route used for local checks.
use super::*;

fn route(hub: &Hub) -> std::sync::Weak<BoundSource> {
    Arc::downgrade(hub.sources.lock().unwrap()[ROOM].lease.as_ref().unwrap())
}

#[test]
fn renewing_the_same_source_preserves_the_route_but_replacement_does_not() {
    let mut lab = setup();
    let original = route(&lab.hub);
    let (_, counts, _) = capture(&mut lab.tx, &mut lab.rx, 0, 1);
    let mut next = grant();
    next.issued_at_unix_ms += 1;
    lab.window.refresh(next, NOW + 1).unwrap();
    assert!(std::sync::Weak::ptr_eq(&original, &route(&lab.hub)));
    let (ring, lease) = {
        let access = original.upgrade().unwrap();
        (access.ring.clone(), access.lease)
    };
    assert!(ring.read(counts, lease.number).is_some());

    let (mut tx, mut rx) = capture_ring();
    let replacement = lab
        .hub
        .register(&mut tx, ROOM, 0, watch::channel(false).1)
        .unwrap();
    rx.compare_during(DEMAND);
    assert!(original.upgrade().is_none());
    assert!(ring.read(counts, lease.number).is_none());
    let mut next = grant();
    next.issued_at_unix_ms += 2;
    lab.window.refresh(next, NOW + 2).unwrap();
    let new = route(&lab.hub);
    let (_, current, _) = capture(&mut tx, &mut rx, 0, 1);
    assert!(!std::sync::Weak::ptr_eq(&original, &new));
    assert!(
        new.upgrade()
            .unwrap()
            .ring
            .read(counts, lease.number)
            .is_none()
    );
    drop(lab.source);
    assert!(
        new.upgrade()
            .unwrap()
            .ring
            .read(current, lease.number)
            .is_some()
    );
    drop(replacement);
    assert!(new.upgrade().is_none());
}

#[test]
fn a_changed_grant_cannot_rebind_old_audio_under_the_same_lease_number() {
    for changed_nonce in [false, true] {
        let mut lab = setup();
        let (u, totals, _) = capture(&mut lab.tx, &mut lab.rx, 0, 2);
        lab.hub.note(&u, totals);
        let original = route(&lab.hub);
        let mut next = Window::new(lab.hub.clone(), 0);
        let mut changed = grant();
        if changed_nonce {
            changed.session[15] ^= 1;
        } else {
            changed.since_unix_ms += 1;
        }
        assert!(next.refresh(changed, NOW).is_none());
        assert!(original.upgrade().is_none());
        let (request, _) = fetch(&u);
        assert!(lab.window.reply(&request, NOW).is_none());
        let rooms = lab.hub.sources.lock().unwrap();
        assert!(rooms[ROOM].current_lease().is_none());
        assert!(rooms[ROOM].slots.iter().all(Option::is_none));
        assert!(
            rooms[ROOM]
                .ring
                .read(totals, lab.window.lease.unwrap().number)
                .is_none()
        );
    }
}
