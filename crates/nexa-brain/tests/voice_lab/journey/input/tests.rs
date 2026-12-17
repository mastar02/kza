use super::*;

fn packet() -> Vec<u8> {
    let mut raw = vec![0; 44 + FRAME_SAMPLES * 4];
    raw[..4].copy_from_slice(b"RIFF");
    raw[8..16].copy_from_slice(b"WAVEfmt ");
    raw[20..28].copy_from_slice(&[1, 0, 1, 0, 128, 62, 0, 0]);
    raw[32..36].copy_from_slice(&[2, 0, 16, 0]);
    raw[36..40].copy_from_slice(b"data");
    raw[44..46].copy_from_slice(&i16::MIN.to_le_bytes());
    raw[46..48].copy_from_slice(&i16::MAX.to_le_bytes());
    raw[44 + FRAME_SAMPLES * 2..46 + FRAME_SAMPLES * 2].copy_from_slice(&256_i16.to_le_bytes());
    raw
}

#[test]
fn fixed_geometry_including_delayed_copy_and_both_signed_limits() -> Result {
    let raw = packet();
    let n = FRAME_SAMPLES * 2;
    let [source, b, c, d] = waves(&raw, n, Scene::Solo)?;
    assert_eq!(source.len(), n);
    assert_eq!(&source[..2], &[-1., 32767. / 32768.]);
    for quiet in [b, c, d] {
        assert_eq!(quiet.len(), n);
        assert!(quiet.iter().all(|&v| v == 0.));
    }
    let [a, b, _, _] = waves(&raw, n, Scene::Tie)?;
    assert_eq!(a, b);
    assert_eq!(a, source);
    let [a, b, _, _] = waves(&raw, n, Scene::Delayed)?;
    assert!(b[..FRAME_SAMPLES].iter().all(|&v| v == 0.));
    assert_eq!(a, source);
    assert_eq!(b.len(), n);
    assert_eq!(b[FRAME_SAMPLES], -0.5);
    assert_eq!(b[FRAME_SAMPLES + 1], 32767. / 65536.);
    assert!(b[FRAME_SAMPLES + 2..].iter().all(|&v| v == 0.));
    assert!(waves(&raw, n - 1, Scene::Solo).is_err());
    assert!(waves(&raw[..43], n, Scene::Solo).is_err());
    assert!(waves(&[], usize::MAX, Scene::Solo).is_err());
    Ok(())
}

#[test]
fn no_following_links_or_substituting_files() -> Result {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("fixture");
    let raw = packet();
    let key = sha(&raw);
    std::fs::write(&path, &raw)?;
    assert_eq!(bytes(&path, &key)?, raw);
    let alias = path.with_extension("alias");
    std::os::unix::fs::symlink(&path, &alias)?;
    assert!(bytes(&alias, &key).is_err());
    std::fs::write(&path, &raw[1..])?;
    assert!(bytes(&path, &key).is_err());
    Ok(())
}

#[test]
fn no_prompts_or_instructions_in_the_schedule() -> Result {
    use serde_json::{json, to_vec};
    let c = json!({"id":"tune-0-000-0","scene":"solo","initial":"off_off","fault":"none","model":"silent"});
    assert_eq!(schedule(&to_vec(&[&c])?)?.len(), 1);
    assert!(schedule(&to_vec(&[&c, &c])?).is_err());
    for (field, val) in [
        ("expected", "on"),
        ("scene", "choose"),
        ("model", "external"),
        ("fault", "retry"),
        ("initial", "auto"),
    ] {
        let mut bad = c.clone();
        bad[field] = json!(val);
        assert!(schedule(&to_vec(&[bad])?).is_err());
    }
    Ok(())
}
