//! FT56-W. Explicitly isolated from all other synthetic capture experiments.
use std::{env, ffi::OsStr};

fn allowed(name: &OsStr) -> bool {
    !name.as_encoded_bytes().starts_with(b"NEXA_LAB_")
        || matches!(
            name.to_str(),
            Some(
                "NEXA_LAB_FT56_W"
                    | "NEXA_LAB_BANK"
                    | "NEXA_LAB_MODELS"
                    | "NEXA_LAB_THRESHOLD"
                    | "NEXA_LAB_CAPTURE"
                    | "NEXA_LAB_CACHE_READ"
            )
        )
}

pub fn enabled(threshold: f32) -> bool {
    let Some(value) = env::var_os("NEXA_LAB_FT56_W") else {
        return false;
    };
    assert!(
        value == "1" && threshold == 0.40 && env::vars_os().all(|(name, _)| allowed(&name)),
        "FT56-W requires flag 1 and ordinary .40 synthetic capture, optionally replaying BA15"
    );
    true
}

#[test]
fn reject_other_experiments_before_opening_any_asset() {
    assert!(allowed(OsStr::new("ORT_DYLIB_PATH")));
    assert!(allowed(OsStr::new("NEXA_LAB_CACHE_READ")));
    for suffix in [
        "PRIMARY_ONLY",
        "WAKE",
        "SETTLE_MS",
        "PROBE",
        "PROBE_REARM",
        "PROBE_SCREEN",
        "QUIET_TRIGGER",
        "GUARD_REJECTIONS",
        "PACED",
        "CACHE_WRITE",
        "LATE_PREFIX",
        "LP5",
        "OTHER",
    ] {
        assert!(!allowed(OsStr::new(&format!("NEXA_LAB_{suffix}"))));
    }
}
