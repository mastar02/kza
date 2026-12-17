use super::*;

fn floor() -> PrivateChannelFloor {
    PrivateChannelFloor {
        voice_pairs: Some(empty()),
        reset_pairs: Some(empty_resets()),
        ..Default::default()
    }
}

#[test]
fn hf20_each_homogeneous_row_counts_the_four_results_and_only_those() {
    let zero = Some(PrivateResetCell::default());
    let blank = PrivateResetMatch {
        quiet: zero,
        brief: zero,
        sustained: zero,
    };
    let initial = PrivateResetPairs {
        early: Some(blank),
        sustained: Some(blank),
        soft: Some(blank),
    };
    assert_eq!(empty_resets(), initial);
    for band in [Band::Early, Band::Sustained, Band::Soft] {
        for row in [Activity::Quiet, Activity::Brief, Activity::Sustained] {
            let mut totals = floor();
            for (peer, live, [known, peer_known, active, both]) in [
                (true, true, [1, 1, 1, 1]),
                (false, true, [2, 1, 2, 1]),
                (true, false, [3, 2, 2, 1]),
                (false, false, [4, 2, 2, 1]),
            ] {
                let mut expected = initial;
                let value = Some(PrivateResetCell {
                    known,
                    peer_known,
                    active,
                    both,
                });
                let mut rows = blank;
                match row {
                    Activity::Quiet => rows.quiet = value,
                    Activity::Brief => rows.brief = value,
                    Activity::Sustained => rows.sustained = value,
                }
                match band {
                    Band::Early => expected.early = Some(rows),
                    Band::Sustained => expected.sustained = Some(rows),
                    Band::Soft => expected.soft = Some(rows),
                    Band::Mixed => unreachable!(),
                }

                row.update(&mut totals, band, peer);
                let before = totals;
                row.update_reset(&mut totals, band, peer, live);
                assert_eq!(
                    totals,
                    PrivateChannelFloor {
                        reset_pairs: Some(expected),
                        ..before
                    }
                );
                // This HF18 assessment has no remaining capacity.
                row.update_reset(&mut totals, band, peer, !live);
                assert_eq!(totals.reset_pairs, Some(expected));
            }
        }
    }
}

#[test]
fn hf20_missing_reset_remains_unknown_in_its_own_peer_column() {
    for peer in [false, true] {
        let mut totals = floor();
        Activity::Brief.update_reset(&mut totals, Band::Soft, peer, true);
        assert_eq!(totals, floor());
        Activity::Brief.update(&mut totals, Band::Soft, peer);
        let before = totals;
        Activity::Brief.update_reset(&mut totals, Band::Soft, !peer, true);
        Activity::Brief.update_reset(&mut totals, Band::Early, peer, true);
        Activity::Quiet.update_reset(&mut totals, Band::Soft, peer, true);
        assert_eq!(totals, before);
        Activity::Brief.update(&mut totals, Band::Soft, !peer);
        Activity::Brief.update_reset(&mut totals, Band::Soft, !peer, false);
        Activity::Brief.update_reset(&mut totals, Band::Soft, !peer, true);
        assert_eq!(
            totals
                .reset_pairs
                .and_then(|p| p.soft)
                .and_then(|r| r.brief),
            Some(PrivateResetCell {
                known: 1,
                peer_known: u64::from(!peer),
                active: 0,
                both: 0
            })
        );
    }
}

#[test]
fn hf20_mixed_window_keeps_hf18_without_a_live_reset() {
    let mut totals = floor();
    Activity::Sustained.update(&mut totals, Band::Mixed, true);
    let before = totals;
    assert_ne!(before.voice_pairs, floor().voice_pairs);
    Activity::Sustained.update_reset(&mut totals, Band::Mixed, true, true);
    assert_eq!(totals, before);
    assert_eq!(totals.reset_pairs, Some(empty_resets()));
}

#[test]
fn hf20_incomplete_row_or_counter_overflow_invalidates_only_the_extension() {
    for corrupt in [
        None,
        Some(PrivateResetCell {
            active: u64::MAX,
            ..Default::default()
        }),
    ] {
        let mut totals = floor();
        Activity::Quiet.update(&mut totals, Band::Early, true);
        let Some(row) = totals.reset_pairs.as_mut().and_then(|p| p.early.as_mut()) else {
            panic!("missing early rows")
        };
        row.quiet = corrupt;
        let before = totals;
        Activity::Quiet.update_reset(&mut totals, Band::Early, true, true);
        assert_eq!(
            totals,
            PrivateChannelFloor {
                reset_pairs: None,
                ..before
            }
        );
        Activity::Quiet.update(&mut totals, Band::Soft, true);
        Activity::Quiet.update_reset(&mut totals, Band::Soft, true, true);
        assert_eq!(totals.reset_pairs, None);
    }
}

#[test]
fn hf20_brief_subtracts_both_extreme_rows_even_without_their_resets() {
    for peer in [true, false] {
        let mut totals = floor();
        Activity::Quiet.update(&mut totals, Band::Sustained, peer);
        Activity::Sustained.update(&mut totals, Band::Sustained, !peer);
        for requested in [false, true] {
            Activity::Brief.update_reset(&mut totals, Band::Sustained, requested, true);
        }
        assert_eq!(totals.reset_pairs, Some(empty_resets()));
        Activity::Brief.update(&mut totals, Band::Sustained, peer);
        Activity::Brief.update_reset(&mut totals, Band::Sustained, peer, true);
        assert_eq!(
            totals
                .reset_pairs
                .and_then(|p| p.sustained)
                .and_then(|r| r.brief),
            Some(PrivateResetCell {
                known: 1,
                peer_known: u64::from(peer),
                active: 1,
                both: u64::from(peer)
            })
        );
    }
}
