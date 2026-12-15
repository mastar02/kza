//! Read-only observers on the same published commands. The EOF observer
//! remains the original one, regardless of when the other futures complete.
use std::ffi::OsStr;
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use tokio::task::JoinSet;

use super::{
    Arc, AudioService, Duration, File, Instant, Ma1260, OpenOptions, Simulation, Value,
    WaitForCommandTailRequest, env, inference_cache::Cache, json, tail_state,
};

const DELAYS: [u64; 3] = [0, 250, 1000];
const BUDGET_MS: u64 = 2600;

fn enabled(flag: Option<&OsStr>, paced: bool, pairs: bool) -> bool {
    let Some(flag) = flag else {
        return false;
    };
    assert!(
        flag == "1" && paced && pairs,
        "tail report requires paced pair cache replay without follow report"
    );
    true
}

pub(super) fn open(capture: &Path, paced: bool, cache: Option<&Cache>) -> Option<File> {
    if !enabled(
        env::var_os("NEXA_LAB_TAIL_REPORT").as_deref(),
        paced,
        cache.is_some_and(Cache::paced_pairs_only),
    ) {
        return None;
    }
    // Cache::open has checked this exact parent is canonical and external.
    let mut name = capture.as_os_str().to_os_string();
    name.push(".tails.jsonl");
    Some(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(name)
            .unwrap(),
    )
}

fn reading(received: Instant, delay: Option<u64>, start: Instant, state: &'static str) -> Value {
    let elapsed = start.elapsed();
    let since = start.checked_duration_since(received).unwrap();
    assert!(since >= Duration::from_millis(delay.unwrap_or(0)));
    json!({"delay_ms":delay,"started_us":since.as_micros(),
        "elapsed_us":elapsed.as_micros(),"state":state})
}

struct Clip {
    received: Instant,
    reads: [Option<Value>; 4],
}

#[derive(Default)]
pub(super) struct Readings {
    clips: Vec<Clip>,
    pending: JoinSet<(usize, usize, Value)>,
    late_count: usize,
}

impl Readings {
    pub(super) fn observe(
        &mut self,
        received: Instant,
        service: &Arc<AudioService<Ma1260, Simulation>>,
        request: &WaitForCommandTailRequest,
    ) {
        let index = self.clips.len();
        self.clips.push(Clip {
            received,
            reads: Default::default(),
        });
        for (slot, delay) in DELAYS.into_iter().enumerate() {
            let service = Arc::clone(service);
            let query = request.clone();
            self.pending.spawn(async move {
                let due = received + Duration::from_millis(delay);
                while Instant::now() < due {
                    tokio::time::sleep_until(due.into()).await;
                }
                let start = Instant::now();
                let state = tail_state(&service, query, BUDGET_MS).await;
                (index, slot, reading(received, Some(delay), start, state))
            });
        }
    }

    pub(super) fn late(&mut self, start: Instant, state: &'static str) {
        let clip = &mut self.clips[self.late_count];
        clip.reads[3] = Some(reading(clip.received, None, start, state));
        self.late_count += 1;
    }

    pub(super) async fn drain(&mut self) {
        while let Some(done) = self.pending.join_next().await {
            let (index, slot, value) = done.unwrap();
            assert!(self.clips[index].reads[slot].replace(value).is_none());
        }
    }

    pub(super) fn finish(self, result: &Value) -> Value {
        let records = result["clips"].as_array().unwrap();
        assert_eq!(records.len(), self.clips.len());
        assert_eq!(self.late_count, records.len());
        assert!(self.pending.is_empty());
        let clips: Vec<_> = self
            .clips
            .into_iter()
            .zip(records)
            .map(|(clip, record)| {
                let reads = clip.reads.map(Option::unwrap);
                assert_eq!(record["command_tail"], reads[3]["state"]);
                json!({"start":record["start"], "end":record["end"],
                    "kind":record["kind"], "reads":reads})
            })
            .collect();
        json!({"id":result["id"],"sha256":result["sha256"],"clips":clips})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_explicit_paced_pairs() {
        assert!(!enabled(None, true, true));
        assert!(enabled(Some(OsStr::new("1")), true, true));
        for (flag, paced, pairs) in [
            ("0", true, true),
            ("", true, true),
            ("1", false, true),
            ("1", true, false),
        ] {
            assert!(
                std::panic::catch_unwind(|| enabled(Some(OsStr::new(flag)), paced, pairs)).is_err()
            );
        }
    }

    #[tokio::test]
    async fn joins_by_publication_and_delay_without_copying_text() {
        let mut log = Readings::default();
        let mut published = vec![];
        for (index, late) in ["unknown", "continued"].into_iter().enumerate() {
            let received = Instant::now() - Duration::from_secs(2);
            log.clips.push(Clip {
                received,
                reads: Default::default(),
            });
            for (slot, delay) in DELAYS.into_iter().enumerate().rev() {
                log.pending.spawn(async move {
                    let state = if index == 0 { "quiet" } else { "continued" };
                    (
                        index,
                        slot,
                        reading(
                            received,
                            Some(delay),
                            received + Duration::from_millis(delay),
                            state,
                        ),
                    )
                });
            }
            log.late(Instant::now(), late);
            published.push(
                json!({"start":index,"end":index+1,"kind":1,"command_tail":late,
                "shadow":"not exported","utterance_id":"private"}),
            );
        }
        log.drain().await;
        let row = log.finish(&json!({"id":"pair","sha256":"pin","clips":published,"trace":[1]}));
        assert_eq!(row.as_object().unwrap().len(), 3);
        let clips = row["clips"].as_array().unwrap();
        assert_eq!(clips[0]["reads"][0]["state"], "quiet");
        assert_eq!(clips[1]["reads"][0]["state"], "continued");
        assert_eq!(clips[0]["reads"][3]["state"], "unknown");
        for clip in clips {
            assert_eq!(clip.as_object().unwrap().len(), 4);
            for (i, delay) in DELAYS.into_iter().enumerate() {
                assert_eq!(clip["reads"][i]["delay_ms"], delay);
                assert_eq!(clip["reads"][i]["started_us"], delay * 1000);
            }
            assert!(clip["reads"][3]["delay_ms"].is_null());
        }
        assert!(!row.to_string().contains("private"));
    }

    #[test]
    #[should_panic]
    fn refuses_missing_publication() {
        Readings::default().finish(&json!({"clips":[{}]}));
    }
}
