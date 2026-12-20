use super::*;

fn fixture(f: &[(i16, f32, f32, f32)]) -> Arc<Slot> {
    let p = packet(0, f);
    Bank::open(&mut header(240, 236).as_slice())
        .unwrap()
        .next(&mut p.as_slice())
        .unwrap()
        .unwrap()
}

#[test]
fn only_unique_starts_and_exact_final_half_frames_are_measurable() {
    let item = fixture(&[(2, 0., 0., 0.), (3, 0., 0., 0.), (2, 0., 0., 0.)]);
    let sample = &item.pcm[FRAME_SAMPLES..5 * FRAME_SAMPLES / 2];
    assert_eq!(position(&item, sample), Some(FRAME_SAMPLES));
    assert_eq!(position(&item, &sample[..sample.len() - 1]), None);
    let mut changed = sample.to_vec();
    *changed.last_mut().unwrap() = 0.;
    assert_eq!(position(&item, &changed), None);
    assert_eq!(position(&item, &item.pcm[..FRAME_SAMPLES]), None);
    assert_eq!(position(&item, &[]), None);
    assert_eq!(position(&item, &item.pcm[1..FRAME_SAMPLES + 1]), None);
}

#[tokio::test]
async fn a_settled_final_half_frame_does_not_admit_a_longer_utterance() {
    for (last, expected) in [(94, 1), (95, 0)] {
        let frames: Vec<_> = (0..114)
            .map(|i| {
                let (power, vad) = if (26..=last).contains(&i) {
                    (4150 + i, 0.91)
                } else {
                    (19 + i, 0.02)
                };
                (power, vad, if i == 39 { 0.9 } else { 0. }, 0.)
            })
            .collect();
        let slot = fixture(&frames);
        for enabled in [false, true] {
            let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
                .await
                .unwrap();
            assert_eq!(r["published"], expected);
            assert_eq!(r["incomplete"], 1 - expected);
            if expected == 1 {
                let clip = &r["clips"][0];
                assert_eq!(clip["start"], 30_720);
                assert_eq!(clip["end"], 131_200);
            }
        }
    }
}

#[tokio::test]
async fn a_second_wake_reuses_the_first_opportunity_but_is_not_a_passive_reply() {
    let frames: Vec<_> = (0..100)
        .map(|i| {
            let (power, vad) = if (14..=37).contains(&i) || (52..=75).contains(&i) {
                (3800 + i, 0.91)
            } else {
                (20 + i, 0.01)
            };
            (power, vad, if i == 24 || i == 61 { 0.9 } else { 0. }, 0.)
        })
        .collect();
    let slot = fixture(&frames);
    for enabled in [false, true] {
        let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
            .await
            .unwrap();
        assert_eq!(r["published"], 2);
        assert_eq!(r["followups"], 0);
        assert!(r["clips"][0]["parent"].is_null());
        assert_eq!(r["clips"][1]["parent"], 0);
        assert_eq!(r["clips"][1]["kind"], UtteranceKind::Command as i32);
    }
}

#[tokio::test]
async fn a_follow_up_keeps_its_parent_without_becoming_a_new_wake() {
    let frames: Vec<_> = (0..84)
        .map(|i| {
            let (power, vad) = if (14..=37).contains(&i) || (52..=60).contains(&i) {
                (3700 + i, 0.91)
            } else {
                (20 + i, 0.01)
            };
            (power, vad, if i == 24 { 0.9 } else { 0. }, 0.)
        })
        .collect();
    let slot = fixture(&frames);
    for enabled in [false, true] {
        let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
            .await
            .unwrap();
        assert_eq!(r["published"], 1);
        assert_eq!(r["followups"], 1);
        assert_eq!(r["clips"].as_array().unwrap().len(), 1);
    }
}

fn header(total: u32, n: u32) -> Vec<u8> {
    let mut raw = b"LP154v1\0".to_vec();
    raw.extend(total.to_le_bytes());
    raw.extend(n.to_le_bytes());
    raw
}

fn packet(id: u32, frames: &[(i16, f32, f32, f32)]) -> Vec<u8> {
    let mut raw = id.to_le_bytes().to_vec();
    raw.extend((frames.len() as u32).to_le_bytes());
    for &(power, vad, wake, bank) in frames {
        for x in [vad, f32::from(power).abs() / 32768., wake, bank] {
            raw.extend(x.to_le_bytes());
        }
    }
    for &(power, ..) in frames {
        raw.extend(power.to_le_bytes().repeat(FRAME_SAMPLES));
    }
    raw
}

#[test]
fn framing_binds_each_level_and_fixed_holes_to_their_positions() {
    for (total, n) in [(1204, 1204), (1536, 1528), (240, 236)] {
        let h = header(total, n);
        for len in 0..h.len() {
            assert!(Bank::open(&mut &h[..len]).is_err());
        }
        let mut b = Bank::open(&mut h.as_slice()).unwrap();
        let mut count = 0;
        for i in 0..total {
            let p = packet(i, &[(i16::MIN, 0.5, 0.0, 0.0)]);
            let next = b.next(&mut p.as_slice());
            if matches!((total,i),(240,90|91|144|145)|(1536,160..=163|504..=507)) {
                assert!(next.is_err());
            } else {
                let item = next.unwrap().unwrap();
                assert_eq!(item.index, i as usize);
                assert!(item.pcm.iter().all(|&v| v == -1.));
                assert_eq!(item.scores[0], [0.5, 1., 0., 0.]);
                assert_eq!(item.seal.len(), 64);
                assert!(b.next(&mut p.as_slice()).is_err());
                count += 1;
            }
        }
        assert_eq!(count, n);
        assert!(b.next(&mut &[][..]).unwrap().is_none());
        assert!(b.next(&mut &[1u8][..]).is_err());
    }
}

#[test]
fn no_partial_or_out_of_range_scores_or_pcm() {
    for h in [
        header(240, 235),
        header(1536, 0),
        header(1204, 1203),
        header(1, 1),
    ] {
        assert!(Bank::open(&mut h.as_slice()).is_err());
    }
    let h = header(240, 236);
    let mut b = Bank::open(&mut h.as_slice()).unwrap();
    let p = packet(0, &[(10, 0.5, 0.12, 0.3)]);
    for n in [0, 1, 7, 8, 16, p.len() - 1] {
        assert!(b.next(&mut &p[..n]).is_err());
    }
    for offset in [8, 12, 16, 20] {
        for v in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
            let mut bad = p.clone();
            bad[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
            assert!(b.next(&mut bad.as_slice()).is_err());
        }
    }
    let mut bad = p.clone();
    bad[24] = 255;
    assert!(b.next(&mut bad.as_slice()).is_err());
    for count in [0u32, 188, u32::MAX] {
        bad[4..8].copy_from_slice(&count.to_le_bytes());
        assert!(b.next(&mut bad.as_slice()).is_err());
    }
    assert!(b.next(&mut p.as_slice()).unwrap().is_some());
}

#[tokio::test]
async fn primary_trigger_preempts_the_same_pending_score_in_both_orders() {
    let f: Vec<_> = (0..60)
        .map(|i| {
            let (sample, voice) = if (9..=45).contains(&i) {
                (3000 + i, 0.8)
            } else {
                (24 + i, 0.02)
            };
            (
                sample,
                voice,
                if i == 24 { 0.9 } else { 0. },
                if i == 22 { 0.55 } else { 0. },
            )
        })
        .collect();
    let p = packet(0, &f);
    let h = header(1204, 1204);
    let slot = Bank::open(&mut h.as_slice())
        .unwrap()
        .next(&mut p.as_slice())
        .unwrap()
        .unwrap();
    let mut prior: [Option<Value>; 2] = [None, None];
    for enabled in [false, true, true, false] {
        let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
            .await
            .unwrap();
        assert_eq!(r["published"], 1);
        let c = &r["clips"][0];
        assert_eq!(c["kind"], UtteranceKind::Command as i32);
        assert_eq!(c["matches"], 1);
        assert_eq!(c["start"], (if enabled { 6 } else { 9 }) * FRAME_SAMPLES);
        assert_eq!(c["leading_speech_cut"], false);
        if let Some(prev) = prior[enabled as usize].replace(r.clone()) {
            assert_eq!(r, prev);
        }
    }
}

#[tokio::test]
async fn the_frozen_secondary_alone_cannot_become_a_primary() {
    let frames: Vec<_> = (0..61)
        .map(|i| {
            let (power, vad) = if (12..=46).contains(&i) {
                (3700 + i, 0.88)
            } else {
                (30 + i, 0.02)
            };
            (power, vad, 0.0, if i == 24 { 0.82 } else { 0.0 })
        })
        .collect();
    let p = packet(0, &frames);
    let h = header(1204, 1204);
    let slot = Bank::open(&mut h.as_slice())
        .unwrap()
        .next(&mut p.as_slice())
        .unwrap()
        .unwrap();
    let mut prior = None;
    for enabled in [true, false] {
        let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
            .await
            .unwrap();
        assert_eq!(r["published"], 1);
        let c = &r["clips"][0];
        assert_eq!(c["kind"], UtteranceKind::MultiRateWake as i32);
        assert_eq!(c["matches"], 1);
        if let Some(previous) = prior.replace(c.clone()) {
            assert_eq!(c, &previous);
        }
    }
}

#[tokio::test]
async fn no_wake_does_not_become_a_publication() {
    let p = packet(0, &[(128, 0.8, 0.0, 0.0); 60]);
    let h = header(240, 236);
    let slot = Bank::open(&mut h.as_slice())
        .unwrap()
        .next(&mut p.as_slice())
        .unwrap()
        .unwrap();
    for enabled in [false, true] {
        let r = tokio::time::timeout(Duration::from_secs(6), run(slot.clone(), enabled))
            .await
            .unwrap();
        assert_eq!(r["published"], 0);
        assert_eq!(r["detected"], 0);
        assert_eq!(r["clips"], json!([]));
    }
}
