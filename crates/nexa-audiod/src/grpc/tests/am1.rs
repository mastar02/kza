use super::*;
use nexa_proto::v1::PrivateAmbientCoverage as Ambient;

// Exercise all ten common counters and all private extensions at once.
fn report() -> PrivateWakeCoverage {
    PrivateWakeCoverage {
        primary_frames: 10,
        probe_frames: 14,
        both_frames: 3,
        primary_alone: 2,
        probe_alone: 3,
        together: 2,
        censored_primary: 1,
        censored_probe: 1,
        censored_both: 2,
        ambient: Some(Ambient {
            unknown: 2,
            excluded: 450,
            cooldown: 50,
            cooldown_voice: 10,
            vad_rejected: 90,
            level_rejected: 80,
            opened: 5,
            ongoing: 73,
            too_short: 1,
            near_minimum: 1,
            published: 1,
            unsent: 1,
            interrupted: 1,
            censored: 1,
            bridgeable_pairs: 0,
        }),
        ..hf20::report()
    }
}

#[test]
fn only_am1_receives_ambient_and_it_never_receives_starts_or_floor() {
    let full = report();
    let mut previous = full;
    let ambient = previous.ambient.take();
    assert_eq!(project_coverage(previous, "am1"), None);
    let only = PrivateWakeCoverage {
        ambient,
        starts: None,
        channel_floor: None,
        ..previous
    };
    let mut invalid_floor = full;
    invalid_floor.channel_floor.as_mut().unwrap().low_frames = u64::MAX;
    assert_eq!(project_coverage(invalid_floor, "hf20"), None);
    for input in [full, only, invalid_floor] {
        assert_eq!(project_coverage(input, "am1"), Some(only));
    }
    let missing_counts = PrivateWakeCoverage {
        ambient: Some(Ambient::default()),
        ..full
    };
    assert_eq!(project_coverage(missing_counts, "am1"), None);
    for mode in [
        "pc1", "pc2", "hf4", "hf5", "hf6", "hf9", "hf10", "hf12", "hf16", "hf18", "hf20",
    ] {
        let expected = project_coverage(previous, mode).unwrap();
        assert!(expected.ambient.is_none());
        for input in [full, missing_counts] {
            assert_eq!(project_coverage(input, mode), Some(expected), "{mode}");
        }
    }
}

#[test]
fn completed_blocks_can_have_no_openings_or_one_still_open() {
    // The 270,000-frame HF16 limit applies to the floor lineage only.
    for frames in [750, 1500, 270_000, u64::MAX - u64::MAX % 750] {
        for opened in [0, 1] {
            let counts = PrivateWakeCoverage {
                measured_frames: frames,
                ambient: Some(Ambient {
                    unknown: 1,
                    excluded: frames - 1 - opened,
                    opened,
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(project_coverage(counts, "am1"), Some(counts));
        }
    }
    let mut counts = report();
    let a = counts.ambient.as_mut().unwrap();
    a.cooldown_voice = a.cooldown;
    // One near closure costs at least 14 ongoing frames, two complete
    // ones need 34 more. Interruption and censoring have other budgets.
    a.ongoing = 48;
    a.excluded = 475;
    assert!(project_coverage(counts, "am1").is_some());
}

#[test]
fn interruption_and_pause_pairs_spend_disjoint_observations() {
    let mut a = Ambient {
        unknown: 1,
        excluded: 1,
        vad_rejected: 721,
        opened: 3,
        ongoing: 24,
        too_short: 2,
        bridgeable_pairs: 1,
        interrupted: 1,
        ..Default::default()
    };
    let projects = |ambient| {
        let c = PrivateWakeCoverage {
            measured_frames: 750,
            ambient: Some(ambient),
            ..Default::default()
        };
        project_coverage(c, "am1") == Some(c)
    };
    assert!(projects(a));
    assert!(!projects(Ambient {
        excluded: 0,
        vad_rejected: 722,
        ..a
    }));
    assert!(!projects(Ambient {
        ongoing: 23,
        vad_rejected: 722,
        ..a
    }));
    assert!(!projects(Ambient {
        bridgeable_pairs: 2,
        ongoing: 40,
        vad_rejected: 705,
        ..a
    }));
    // One pair may include a near closure. Its votes must not be spent twice.
    a.near_minimum = 1;
    assert!(projects(a));
    assert!(!projects(Ambient {
        near_minimum: 2,
        ..a
    }));
    assert!(!projects(Ambient {
        bridgeable_pairs: u64::MAX,
        ..a
    }));
    assert!(!projects(Ambient {
        unknown: 1,
        opened: 749,
        interrupted: 749,
        ..Default::default()
    }));
}

#[test]
fn two_pairs_share_at_most_two_first_near_closures() {
    for (short, near, frames, expected) in [
        (3, 1, 52, false),
        (4, 3, 50, false),
        (4, 3, 51, false),
        (4, 3, 52, true),
        (4, 4, 55, false),
        (4, 4, 56, true),
        (5, 5, 69, false),
        (5, 5, 70, true),
    ] {
        let ongoing = frames + 17;
        let opened = short + 1;
        let counts = PrivateWakeCoverage {
            measured_frames: 750,
            ambient: Some(Ambient {
                unknown: 1,
                vad_rejected: 749 - opened - ongoing,
                opened,
                ongoing,
                too_short: short,
                near_minimum: near,
                bridgeable_pairs: 2,
                published: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            project_coverage(counts, "am1").is_some(),
            expected,
            "{short}/{near}/{frames}"
        );
    }
}

#[test]
fn invalid_partitions_subsets_and_opening_balances_never_project() {
    let empty = PrivateWakeCoverage {
        ambient: Some(Ambient::default()),
        ..Default::default()
    };
    assert_eq!(project_coverage(empty, "am1"), None);
    let mut counts = report();
    for i in 0..7 {
        let mut broken = counts;
        let a = broken.ambient.as_mut().unwrap();
        match i {
            0 => a.unknown += 1,
            1 => a.excluded += 1,
            2 => a.cooldown += 1,
            3 => a.vad_rejected += 1,
            4 => a.level_rejected += 1,
            5 => a.opened += 1, // One unresolved opening would otherwise be valid.
            _ => a.ongoing += 1,
        }
        assert_eq!(project_coverage(broken, "am1"), None, "partition {i}");
    }
    let a = counts.ambient.unwrap();
    for (i, invalid) in [
        Ambient {
            cooldown_voice: 51,
            ..a
        },
        Ambient {
            near_minimum: 2,
            ..a
        },
        Ambient {
            interrupted: 2,
            ..a
        },
        Ambient {
            interrupted: 0,
            censored: 0,
            ..a
        },
        Ambient {
            ongoing: 47,
            excluded: 476,
            ..a
        },
        Ambient {
            ongoing: 2,
            excluded: 521,
            ..a
        },
        Ambient {
            unknown: 1,
            excluded: 451,
            ..a
        },
        Ambient {
            unknown: 0,
            excluded: 452,
            censored: 0,
            ..a
        },
        // Each of these would balance under wrapping u64 arithmetic.
        Ambient {
            ongoing: u64::MAX,
            excluded: 524,
            ..a
        },
        Ambient {
            published: u64::MAX,
            unsent: 3,
            ..a
        },
        Ambient {
            interrupted: u64::MAX,
            published: 3,
            ..a
        },
    ]
    .into_iter()
    .enumerate()
    {
        counts.ambient = Some(invalid);
        assert_eq!(project_coverage(counts, "am1"), None, "balance {i}");
    }
}

#[test]
fn am1_enforces_the_shared_block_and_crossing_invariants() {
    for i in 0..9 {
        let mut c = report();
        match i {
            0 => {
                c.measured_frames = 749;
                c.ambient.as_mut().unwrap().excluded -= 1;
            }
            1 => c.primary_frames = 2,   // both exceeds primary
            2 => c.primary_frames = 740, // union exceeds 750
            3 => c.both_frames = 8,      // too many isolated primary
            4 => {
                c.primary_frames = 20;
                c.both_frames = 11; // too many isolated probe
            }
            5 => c.primary_frames = 6, // primary groups exceed crossings
            6 => c.probe_frames = 7,   // probe groups exceed crossings
            7 => c.censored_primary = u64::MAX,
            _ => c.together = u64::MAX,
        }
        assert_eq!(project_coverage(c, "am1"), None, "common fields {i}");
    }
}
