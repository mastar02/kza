//! RT55. Exhaust the closed marks without allocating audio or importing ML.
use super::super::{Cipher, Comparison, Part};
use super::*;
use nexa_proto::v1::{SpanishMarks, SpanishPair, WakeReplay};

fn decode(marks: SpanishMarks, lead: bool) -> Option<Zeroizing<[u8; 8]>> {
    let empty = SpanishMarks {
        address: Some(0),
        caution: Some(0),
        target: Some(0),
        action: Some(0),
    };
    let pair = SpanishPair {
        recipe: SpanishPairRecipe::EsRnnt160V1.into(),
        samples: Some(5120),
        plain: Some(if lead { empty } else { marks }),
        lead160: Some(if lead { marks } else { empty }),
    };
    let response = TranscribeResponse {
        wake_replay: Some(WakeReplay {
            spanish_pair: Some(pair),
            ..Default::default()
        }),
        ..Default::default()
    };
    checked(
        Literal::Pending {
            samples: 5120,
            spanish: SpanishPairRecipe::EsRnnt160V1,
        },
        &response,
    )
}

#[test]
fn spanish_pair_accepts_exactly_the_surface_combinations_in_each_arm() {
    for lead in [false, true] {
        let mut accepted = 0;
        for address in 0..=2 {
            for caution in 0..=4 {
                for target in 0..=3 {
                    for action in 0..=4 {
                        let marks = SpanishMarks {
                            address: Some(address),
                            caution: Some(caution),
                            target: Some(target),
                            action: Some(action),
                        };
                        let valid = (address != 0 || (caution, target, action) == (0, 0, 0))
                            && (action == 0 || (address == 2 && caution == 0 && target != 0));
                        let decoded = decode(marks, lead);
                        assert_eq!(decoded.is_some(), valid);
                        accepted += usize::from(decoded.is_some());
                    }
                }
            }
        }
        assert_eq!(accepted, 53);
    }
}

#[test]
fn spanish_pair_rejects_missing_unknown_and_truncated_fields_in_both_arms() {
    for lead in [false, true] {
        for (slot, invalid) in [3, 5, 4, 5].into_iter().enumerate() {
            for value in [None, Some(-1), Some(invalid), Some(256), Some(i32::MAX)] {
                // In every case replacing the mutant by zero would give a
                // valid reading. Keep formula checks independent of bounds.
                let mut fields = if slot == 0 {
                    [Some(0); 4]
                } else {
                    [Some(2), Some(0), Some(1), Some(0)]
                };
                fields[slot] = value;
                let [address, caution, target, action] = fields;
                assert!(
                    decode(
                        SpanishMarks {
                            address,
                            caution,
                            target,
                            action
                        },
                        lead
                    )
                    .is_none()
                );
            }
        }
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn spanish_pair_opens_only_a_complete_valid_payload_in_its_own_domain() {
    let mut cipher = Cipher::new().unwrap();
    let mut c = Comparison::new();
    for (part, codes, readable) in [
        (Part::SpanishPair, &[0u8; 8][..], true),
        (Part::LiteralProbe, &[0; 8], false),
        (Part::SpanishPair, &[0; 7], false),
        (Part::SpanishPair, &[0; 9], false),
        (Part::SpanishPair, &[2, 0, 1, 2, 2, 1, 1, 1], false),
    ] {
        let blob = cipher.seal(1, 0, part, codes).unwrap();
        assert_eq!(blob.reserved_bytes(), codes.len() + 16);
        c.spanish = Some(Zeroizing::new(blob));
        assert_eq!(c.spanish_pair(&cipher, 1, 0).is_some(), readable);
    }
}
