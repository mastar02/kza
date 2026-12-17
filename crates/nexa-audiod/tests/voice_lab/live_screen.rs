//! BA14 counts the decision on a subordinate verifier result before delivery.
//! A row has at most one such opportunity. Other wakes never become P12 by score.
use std::ffi::OsStr;
use std::sync::Arc;

use nexa_audiod::runtime::LabProbeScreen;
use serde_json::{Value, json};

use super::{LabProbeRearm, UtteranceKind, live_words};

#[derive(Clone)]
pub(super) enum Trial {
    Rearm(Arc<LabProbeRearm>),
    Screen(Arc<LabProbeScreen>),
}

pub(super) struct Audit {
    enforce: bool,
    rows: Vec<Value>,
}

impl Audit {
    pub(super) fn new(flag: &OsStr) -> Self {
        let enforce = match flag.to_str() {
            Some("observe") => false,
            Some("veto") => true,
            _ => panic!("BA14 expects observe or veto"),
        };
        Self {
            enforce,
            rows: Vec::new(),
        }
    }

    pub(super) fn start(&self) -> Trial {
        Trial::Screen(Arc::new(LabProbeScreen::new(
            live_words::accepts,
            self.enforce,
        )))
    }

    pub(super) fn record(&mut self, result: &Value, counts: [u64; 4]) {
        let [checked, matched, published, both] = counts;
        assert!(checked <= 1 && matched <= checked && published <= checked);
        assert_eq!(both, matched * published);
        assert!(!self.enforce || published == both);
        let id = result["id"].as_str().unwrap();
        assert!(!id.is_empty());
        if published > 0 {
            assert!(
                result["clips"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|item| item["kind"] == UtteranceKind::MultiRateWake as i32
                        && item["shadow"]
                            .as_str()
                            .is_some_and(|s| !s.trim().is_empty()
                                && live_words::accepts(s) == (matched == 1)))
            );
        }
        if self.enforce && checked > matched {
            assert!(result["dropped"].as_u64().unwrap() > 0);
        }
        self.rows.push(json!({
            "id":id, "checked":checked, "matched":matched,
            "published":published, "matched_published":both,
        }));
    }

    pub(super) fn finish(self, report: &mut Value) {
        assert_eq!(report["cases"], self.rows.len());
        assert_eq!(report["mode"], "read");
        assert_eq!(report["policy"]["probe_subordinate"], true);
        assert!(report.get("probe_rearm_report").is_none());
        report["policy"]["probe_screen"] = json!(if self.enforce { "veto" } else { "observe" });
        report["probe_screen_report"] = json!({
            "schema":"nexa-ba14-synthetic-v1",
            "production_authorized_by_report":false,
            "cases":self.rows,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    #[test]
    #[ignore = "requires exactly the synthetic BA7 decision table from live_parity.rows() on stdin"]
    fn compare_frozen_python_decisions() {
        use ring::digest::{SHA256, digest};
        use std::fmt::Write as _;
        use std::io::Read;

        let mut raw = Vec::new();
        std::io::stdin()
            .lock()
            .take(3_021_427)
            .read_to_end(&mut raw)
            .unwrap();
        assert_eq!(raw.len(), 3_021_426);
        let mut sha = String::with_capacity(64);
        for byte in digest(&SHA256, &raw).as_ref() {
            write!(&mut sha, "{byte:02x}").unwrap();
        }
        assert_eq!(
            sha,
            "8420aea5dc4ed61a070cf3b395ea23f585a7ca727d8bf639e1be9ab5210f8559"
        );
        // Escaped controls in the negative cases need an owned string.
        let corpus: Vec<(String, Option<String>)> = serde_json::from_slice(&raw).unwrap();
        assert_eq!(corpus.len(), 56_011);
        let mut accepted = 0;
        for (index, (shadow, target)) in corpus.into_iter().enumerate() {
            let (shadow, target) = (shadow.as_str(), target.as_deref());
            assert!(shadow.len() <= 1024);
            assert_eq!(live_words::literal(shadow), target, "literal at {index}");
            assert_eq!(
                live_words::accepts(shadow),
                target.is_some(),
                "filter at {index}"
            );
            accepted += usize::from(target.is_some());
        }
        assert_eq!(accepted, 33_201);
    }

    fn sample(kind: UtteranceKind, text: &str) -> Value {
        json!({"id":"artificial", "dropped":0, "clips":[{"shadow":text,"kind":kind as i32}]})
    }

    fn invalid(flag: &str, data: &Value, counts: [u64; 4]) {
        assert!(
            std::panic::catch_unwind(|| Audit::new(OsStr::new(flag)).record(data, counts)).is_err()
        );
    }

    #[test]
    fn explicit_mode_and_one_checked_proposal_per_trial() {
        for flag in ["", "0", "1", "observe ", "Watch", "VETO", "veto\n"] {
            assert!(std::panic::catch_unwind(|| Audit::new(OsStr::new(flag))).is_err());
        }
        assert!(std::panic::catch_unwind(|| Audit::new(OsStr::from_bytes(&[255]))).is_err());
        for flag in ["observe", "veto"] {
            let audit = Audit::new(OsStr::new(flag));
            let (Trial::Screen(first), Trial::Screen(second)) = (audit.start(), audit.start())
            else {
                panic!()
            };
            assert!(!Arc::ptr_eq(&first, &second));
            assert_eq!(first.counts(), [0; 4]);
            let yes = sample(UtteranceKind::MultiRateWake, "Nexa, apagá la luz.");
            for counts in [
                [2, 1, 1, 1],
                [0, 1, 0, 0],
                [0, 0, 1, 0],
                [1, 1, 0, 1],
                [1, 1, 1, 0],
                [1, 0, 1, 0],
            ] {
                invalid(flag, &yes, counts);
            }
            for no in [
                sample(UtteranceKind::Command, "Nexa, apagá la luz."),
                sample(UtteranceKind::MultiRateWake, "Nexa, no apagues la luz."),
                sample(UtteranceKind::MultiRateWake, ""),
            ] {
                invalid(flag, &no, [1, 1, 1, 1]);
            }
        }
    }

    #[test]
    fn records_conserve_vetoes_without_recording_a_single_word() {
        let no = sample(UtteranceKind::MultiRateWake, "nunca-publicar-este-testigo");
        invalid("veto", &no, [1, 0, 1, 0]);
        invalid("veto", &no, [1, 0, 0, 0]);
        for flag in ["observe", "veto"] {
            let enforce = flag == "veto";
            let mut audit = Audit::new(OsStr::new(flag));
            let mut report = json!({"mode":"read","policy":{"probe_subordinate":true},"cases":3});
            audit.record(
                &if enforce {
                    json!({"id":"artificial","dropped":1,"clips":[]})
                } else {
                    no.clone()
                },
                [1, 0, u64::from(!enforce), 0],
            );
            let mut yes = sample(UtteranceKind::MultiRateWake, "Nexa, prendé la luz");
            yes["id"] = json!("segundo");
            audit.record(&yes, [1; 4]);
            audit.record(&json!({"id":"tercero","dropped":0,"clips":[]}), [0; 4]);
            audit.finish(&mut report);
            assert_eq!(report["policy"]["probe_screen"], flag);
            let log = &report["probe_screen_report"];
            assert_eq!(log["production_authorized_by_report"], false);
            let rows = &log["cases"];
            assert_eq!(rows[0]["published"], u64::from(!enforce));
            assert_eq!(rows[1]["matched_published"], 1);
            assert_eq!(rows[2]["checked"], 0);
            assert!(!report.to_string().contains("testigo"));
            assert!(!report.to_string().contains("prendé"));
        }
    }
}
