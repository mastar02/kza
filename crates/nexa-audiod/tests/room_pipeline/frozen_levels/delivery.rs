//! Synthetic transport bookkeeping. Never export UUIDs, even for the lab.
use super::*;
use nexa_proto::v1::WakeCounters;
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(super) struct Lineage {
    ids: HashSet<String>,
    // Each eligible primary offers one continuation, consumed either by
    // a new addressed command or by one unaddressed reply.
    open: HashMap<String, usize>,
}
impl Lineage {
    pub(super) fn observe(&mut self, u: &AudioUtterance, index: usize) -> Option<usize> {
        assert!(!u.utterance_id.is_empty() && self.ids.insert(u.utterance_id.clone()));
        let parent = if u.follow_up_of.is_empty() {
            None
        } else {
            let Some(i) = self.open.remove(&u.follow_up_of) else {
                panic!("unknown or reused parent")
            };
            assert!(i < index);
            Some(i)
        };
        if u.kind() == UtteranceKind::Command {
            self.open.clear();
            if !u.leading_speech_cut && !u.ambiguous_source {
                self.open.insert(u.utterance_id.clone(), index);
            }
        }
        parent
    }
}

type Pending = Option<((u64, u64, u64), Instant)>;
pub(super) fn settled(state: &mut Pending, w: &WakeCounters, now: Instant) -> bool {
    let key = (w.selected, w.published, w.dropped);
    if let Some((last, since)) = state
        && *last == key
    {
        return now.saturating_duration_since(*since) >= Duration::from_millis(3500);
    }
    *state = Some((key, now));
    false
}

pub(super) fn check_guard(a: &WakeCounters, b: &WakeCounters) {
    let columns = |w: &WakeCounters| {
        [
            (w.guard_normal_frames, w.guard_normal_voice_frames),
            (w.guard_strict_frames, w.guard_strict_voice_frames),
            (w.guard_cooldown_frames, w.guard_cooldown_voice_frames),
        ]
    };
    let mut delta = 0u64;
    for ((old, voice), (new, later)) in columns(a).into_iter().zip(columns(b)) {
        assert!(voice <= old && later <= new);
        let frames = new.checked_sub(old).unwrap();
        assert!(later.checked_sub(voice).unwrap() <= frames);
        delta = delta.checked_add(frames).unwrap();
    }
    assert!(delta <= 1);
}

#[test]
fn a_changed_balance_needs_its_own_full_wait() {
    let mut state = None;
    let now = Instant::now();
    let mut w = WakeCounters {
        selected: 1,
        dropped: 1,
        ..Default::default()
    };
    assert!(!settled(&mut state, &w, now));
    let next = now + Duration::from_millis(3400);
    assert!(!settled(&mut state, &w, next));
    w.selected += 1;
    w.dropped += 1;
    assert!(!settled(&mut state, &w, next));
    assert!(!settled(&mut state, &w, next + Duration::from_millis(3499)));
    assert!(settled(&mut state, &w, next + Duration::from_millis(3500)));
}

#[test]
fn a_guard_cannot_transfer_a_frame_or_voice_to_another_band() {
    let a = WakeCounters {
        guard_normal_frames: 3,
        guard_normal_voice_frames: 1,
        guard_strict_frames: 2,
        ..Default::default()
    };
    check_guard(&a, &a);
    check_guard(
        &a,
        &WakeCounters {
            guard_normal_frames: 4,
            guard_normal_voice_frames: 2,
            ..a
        },
    );
    for b in [
        WakeCounters {
            guard_normal_voice_frames: 4,
            ..a
        },
        WakeCounters {
            guard_normal_frames: 2,
            guard_strict_frames: 4,
            ..a
        },
        WakeCounters {
            guard_normal_voice_frames: 0,
            guard_strict_voice_frames: 1,
            ..a
        },
        WakeCounters {
            guard_cooldown_frames: 1,
            guard_normal_voice_frames: 2,
            ..a
        },
        WakeCounters {
            guard_normal_frames: 5,
            ..a
        },
    ] {
        assert!(std::panic::catch_unwind(|| check_guard(&a, &b)).is_err());
    }
    let invalid = WakeCounters {
        guard_normal_voice_frames: 4,
        ..a
    };
    assert!(std::panic::catch_unwind(|| check_guard(&invalid, &invalid)).is_err());
}

#[test]
fn a_continuation_can_claim_only_the_last_available_primary_once() {
    let event = |id: &str, parent: &str, kind: UtteranceKind| AudioUtterance {
        utterance_id: id.to_owned(),
        follow_up_of: parent.to_owned(),
        kind: kind as i32,
        ..Default::default()
    };
    let primary = event("first", "", UtteranceKind::Command);
    let next = event("next", "", UtteranceKind::Command);
    let reply = event("reply", "first", UtteranceKind::FollowUp);
    let mut lineage = Lineage::default();
    assert_eq!(lineage.observe(&primary, 0), None);
    assert_eq!(lineage.observe(&reply, 1), Some(0));
    assert_eq!(lineage.observe(&next, 1), None);
    let follow = event("second", "next", UtteranceKind::Command);
    assert_eq!(lineage.observe(&follow, 2), Some(1));
    let invalid = |entries: &[&AudioUtterance], last: &AudioUtterance, position| {
        let mut line = Lineage::default();
        for (i, e) in entries.iter().enumerate() {
            line.observe(e, i);
        }
        assert!(std::panic::catch_unwind(move || line.observe(last, position)).is_err());
    };
    invalid(&[], &event("", "", UtteranceKind::Command), 0);
    invalid(&[&primary], &primary, 1);
    invalid(&[], &reply, 1);
    invalid(&[&primary], &reply, 0);
    invalid(&[&primary, &next], &reply, 2);
    invalid(
        &[&primary, &reply],
        &event("late", "first", UtteranceKind::FollowUp),
        1,
    );
    for disallowed in [
        AudioUtterance {
            leading_speech_cut: true,
            ..primary.clone()
        },
        AudioUtterance {
            ambiguous_source: true,
            ..primary.clone()
        },
        event("first", "", UtteranceKind::MultiRateWake),
    ] {
        invalid(&[&disallowed], &reply, 1);
    }
}
