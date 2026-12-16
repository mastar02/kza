use super::*;

fn warm(m: &mut Meter) {
    for _ in 0..14 {
        m.observe(false, PrimaryStep::Idle, true);
    }
}

#[test]
fn full_window_must_include_this_frame_and_the_previous_fourteen() {
    for high in 0..=15 {
        let mut m = Meter::default();
        for i in 0..14 {
            m.observe(false, PrimaryStep::Idle, i != high);
        }
        m.observe(true, PrimaryStep::Started, high != 14);
        assert_eq!(m.totals.observed, 1);
        assert_eq!(m.totals.quiet_observed, u64::from(high == 15));
    }
    for before in 0..14 {
        let mut m = Meter::default();
        for _ in 0..before {
            m.observe(false, PrimaryStep::Idle, true);
        }
        m.observe(true, PrimaryStep::Started, true);
        m.observe(
            false,
            PrimaryStep::Capture(EndpointDecision::Complete),
            false,
        );
        assert_eq!(m.totals, PrivateWakeStarts::default());
    }
}

#[test]
fn all_outcomes_are_disjoint_even_after_further_peaks_and_repeated_endpoints() {
    let mut m = Meter::default();
    for decision in [
        EndpointDecision::Complete,
        EndpointDecision::NoSpeech,
        EndpointDecision::IncompleteAtMax,
    ] {
        for low in [false, true, true] {
            warm(&mut m);
            m.observe(true, PrimaryStep::Started, low);
            for _ in 0..48 {
                m.observe(
                    true,
                    PrimaryStep::Capture(EndpointDecision::Listening),
                    false,
                );
            }
            m.observe(false, PrimaryStep::Capture(decision), false);
            m.observe(
                true,
                PrimaryStep::Capture(EndpointDecision::NoSpeech),
                false,
            );
        }
    }
    assert_eq!(
        m.totals,
        PrivateWakeStarts {
            observed: 9,
            quiet_observed: 6,
            completed: 3,
            quiet_completed: 2,
            incomplete: 3,
            quiet_incomplete: 2,
            no_speech: 3,
            quiet_no_speech: 2,
        }
    );
}

#[test]
fn a_missing_step_or_threshold_crossing_never_inherits_an_outcome() {
    let mut m = Meter::default();
    warm(&mut m);
    m.observe(true, PrimaryStep::Idle, true);
    m.observe(false, PrimaryStep::Started, true);
    m.observe(
        false,
        PrimaryStep::Capture(EndpointDecision::Complete),
        false,
    );
    assert_eq!(m.totals, PrivateWakeStarts::default());
    for lose in [true, false] {
        warm(&mut m);
        m.observe(true, PrimaryStep::Started, true);
        if lose {
            m.interrupt();
        } else {
            m.observe(false, PrimaryStep::Idle, true);
        }
        m.observe(
            false,
            PrimaryStep::Capture(EndpointDecision::NoSpeech),
            false,
        );
    }
    assert_eq!(
        m.totals,
        PrivateWakeStarts {
            observed: 2,
            quiet_observed: 2,
            ..Default::default()
        }
    );
}

#[test]
fn activity_breaks_quiet_and_old_outcomes_cannot_change_the_subset() {
    let mut m = Meter::default();
    warm(&mut m);
    m.observe(true, PrimaryStep::Started, true);
    for _ in 0..20 {
        m.observe(
            false,
            PrimaryStep::Capture(EndpointDecision::Listening),
            true,
        );
    }
    m.observe(true, PrimaryStep::Started, true);
    m.observe(
        false,
        PrimaryStep::Capture(EndpointDecision::Complete),
        false,
    );
    assert_eq!(
        m.totals,
        PrivateWakeStarts {
            observed: 2,
            quiet_observed: 1,
            completed: 1,
            ..Default::default()
        }
    );
}
