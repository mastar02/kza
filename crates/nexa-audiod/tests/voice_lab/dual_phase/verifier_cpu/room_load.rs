//! VT3. Re-open only the complete synthetic waves corresponding to VT1.
//! Background is generated in memory. No recording or file path comes from a room.

use super::super::paced_rooms::Rig;
use super::*;

fn bed(index: usize, room: usize, frames: usize) -> Arc<[f32]> {
    assert!(index < COUNT && (1..4).contains(&room));
    let mut state = 0x6D2B_79F5_u32 ^ u32::try_from(index * 4 + room).unwrap();
    (0..frames * FRAME_SAMPLES)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let sample = i16::try_from(state % 97).unwrap() - 48;
            f32::from(sample) / 32768.
        })
        .collect()
}

fn playlist<'a>(cases: &'a [Case], clips: &[Crop], reverse: bool) -> Vec<(usize, &'a Case)> {
    let keys = clips
        .iter()
        .map(|slot| {
            assert_eq!(slot.clip, 0);
            slot.id.as_str()
        })
        .collect::<HashSet<_>>();
    assert_eq!(keys.len(), clips.len());
    let mut result = cases
        .iter()
        .enumerate()
        .filter(|(_, c)| keys.contains(c.id.as_str()))
        .collect::<Vec<_>>();
    assert_eq!(result.len(), clips.len());
    for ((_, c), clip) in result.iter().zip(clips) {
        assert_eq!(c.id, clip.id);
    }
    if reverse {
        result.reverse();
    }
    result
}

pub(crate) async fn run(guarded: bool) {
    assert!(!env::vars_os().any(|(key, _)| {
        [b"NEXA_LAB_", b"NEXA_VP3_", b"NEXA_VT2_"]
            .iter()
            .any(|prefix| key.as_bytes().starts_with(*prefix))
    }));
    let root = PathBuf::from(env::var_os("NEXA_VT3_ROOT").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_VT3_OUT").unwrap());
    let (threads, reverse) = settings(
        &env::var("NEXA_VT3_THREADS").unwrap(),
        env::var_os("NEXA_VT3_REVERSE").as_deref(),
    )
    .unwrap();
    let check = || destination_for(&root, &out, if guarded { "vt4c-" } else { "vt3-" });
    let identity = check();
    let bank = root.join("ma1-bank-a");
    let source = private(&bank);
    let cases = inventory(&bank);
    let models = root.join("assets/models");
    let verifier = models.join("stt/nemo-parakeet-tdt-0.6b-v3");
    let selected = select(&cases, &inputs(&root, &verifier), |c| wave(&bank, c)).unwrap();
    assert_eq!(selected.len(), CLIPS);
    let list = playlist(&cases, &selected, reverse);
    assert_eq!(
        list.iter().map(|(_, c)| c.samples).sum::<usize>(),
        16_399 * FRAME_SAMPLES
    );
    drop(selected);

    init_cpu().unwrap();
    let rig = Rig::open(&models, threads);
    assert_eq!(check(), identity);
    let mut tmp = tempfile::NamedTempFile::new_in(&root).unwrap();
    assert_eq!(tmp.as_file().metadata().unwrap().mode() & 0o777, 0o600);
    for (n, (i, c)) in list.into_iter().enumerate() {
        let pcm = wave(&bank, c);
        let channels = std::array::from_fn(|r| {
            if r == 0 {
                pcm.clone()
            } else {
                bed(i, r, pcm.len() / FRAME_SAMPLES)
            }
        });
        let mut row = tokio::time::timeout(Duration::from_secs(25), rig.replay(channels, guarded))
            .await
            .unwrap();
        assert_eq!(row.as_object().unwrap().len(), 2 + usize::from(guarded));
        if guarded {
            assert!(row["prefix_waits"].is_u64());
        }
        assert!(row["clips"].is_array());
        assert_eq!(row["rooms"].as_array().unwrap().len(), 4);
        row["id"] = json!(c.id);
        row["sha256"] = json!(c.sha256);
        row["threads"] = json!(threads);
        row["reverse"] = json!(reverse);
        writeln!(tmp, "{row}").unwrap();
        if n == 0 || (n + 1) % 12 == 0 || n + 1 == CLIPS {
            println!("{} {}", if guarded { "vt4c" } else { "vt3" }, n + 1);
        }
    }
    tmp.as_file().sync_all().unwrap();
    inputs(&root, &verifier);
    recheck(&bank, source);
    assert_eq!(check(), identity);
    tmp.persist_noclobber(out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_follows_the_wave_in_both_directions_and_changes_with_room() {
        let a = bed(4, 1, 3);
        assert_eq!(a.len(), 3 * FRAME_SAMPLES);
        assert_eq!(a, bed(4, 1, 3));
        assert_ne!(a, bed(3, 1, 3));
        assert_ne!(a, bed(4, 2, 3));
        assert!(a.iter().all(|x| x.abs() <= 48. / 32768.));
        assert!(a.windows(2).any(|s| s[0] != s[1]));
    }

    #[test]
    fn choose_original_wave_indices_without_resampling_or_promoting_other_clips() {
        let cases = (0..8)
            .map(|i| Case {
                id: format!("k{i}"),
                sha256: String::new(),
                samples: FRAME_SAMPLES,
            })
            .collect::<Vec<_>>();
        let mut slots = [2, 5, 7].map(|i| Crop {
            id: format!("k{i}"),
            clip: 0,
            start: 0,
            end: FRAME_SAMPLES,
            padded: Vec::new(),
        });
        let indices = |s: &[Crop], r| {
            playlist(&cases, s, r)
                .iter()
                .map(|(i, _)| *i)
                .collect::<Vec<_>>()
        };
        assert_eq!(indices(&slots, false), [2, 5, 7]);
        assert_eq!(indices(&slots, true), [7, 5, 2]);
        slots[2].clip = 1;
        assert!(std::panic::catch_unwind(|| indices(&slots, false)).is_err());
        slots[2].clip = 0;
        slots.swap(1, 2);
        assert!(std::panic::catch_unwind(|| indices(&slots, false)).is_err());
        slots[1].id = slots[0].id.clone();
        assert!(std::panic::catch_unwind(|| indices(&slots, true)).is_err());
    }
}
