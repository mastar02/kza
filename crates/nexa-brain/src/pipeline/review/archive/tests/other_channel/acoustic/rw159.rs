//! RW159. Can the existing counts tell which rejected readings have a
//! usable opposite-channel transcription? All decoder responses are scripted.
//! A stored result measures availability only, never accuracy or authority.
use super::*;
use crate::pipeline::review::{Purpose, archive::signal_trials::acoustic_coverage};

const FIRST: &str = "frase sintética";

#[derive(Debug, Default, PartialEq, Eq)]
struct Overlap {
    rejected: usize,
    paired: usize,
    other_only: usize,
}

// This deliberately narrow cohort has an annotated but unadmitted first
// reading, an RC1 speech rejection and an empty CPU reading. Neither an
// unavailable RPC nor pending work explains either rejection. No cipher.
fn overlap(rows: &VecDeque<Segment>, now: u64) -> Overlap {
    let mut out = Overlap::default();
    for row in rows.iter().filter(|r| r.on_page(0, 0, now)) {
        if row.heard.is_none()
            || row.admitted != Some(false)
            || row.check != Check::Failed(Failure::NoSpeech)
            || row.comparison.check != Check::Failed(Failure::Empty)
        {
            continue;
        }
        out.rejected += 1;
        let (coverage, measured) = acoustic_coverage(row).unwrap();
        out.paired += usize::from(measured);
        // With no attachment, assigned_checks skips other_neutral and the
        // next value is peak. A full set proves attachment independently
        // of the optional, best-effort scan across the two neutral views.
        if let Some(series) = &row.signals
            && series.assigned_checks().count() == coverage.len()
            && series
                .assigned_checks()
                .take(2)
                .eq([Check::Failed(Failure::Empty), Check::Done])
        {
            out.other_only += 1;
        }
    }
    out
}

fn prepare(a: &mut Archive, n: u64, second: Result<&TranscribeResponse, Failure>, attach: bool) {
    let (u, other) = pair(n, (n % 2) as usize, 4);
    assert!(a.insert(0, 1_000, &u, NOW, None));
    if attach {
        let ticket = a.other_request(0, &u, NOW).unwrap();
        assert_eq!(ticket.index, n);
        assert!(a.attach_other(0, ticket.index, &other, NOW));
    }
    a.annotate(0, &u, FIRST, false);
    let expiry = a.rows.back().unwrap().deadline;
    let short = a.next_work("es", NOW, expiry).unwrap();
    assert!(matches!(short.purpose, Purpose::Transcript));
    assert_eq!(short.id, n);
    assert!(short.input.mode() == SttMode::Ambient && !short.input.hotwords.is_empty());
    let pending = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    let latest = &pending["rows"][0];
    assert_eq!(latest["index"], n);
    assert_eq!(
        latest["read_coverage"],
        json!({"second":"pending","third":"pending"})
    );
    assert_eq!(
        latest["trial_coverage"][0],
        trial("pending", "none", "unknown")
    );
    a.finish(n, second);
    let cpu = a.next_work("es", NOW, expiry).unwrap();
    assert!(matches!(cpu.purpose, Purpose::Comparison));
    assert_eq!(cpu.id, n);
    assert!(cpu.input.mode() == SttMode::Review && cpu.input.beam_size == 1);
    assert!(cpu.input.pcm_f32le == u.pcm_f32le);
    let empty = TranscribeResponse {
        model_id: comparison::MODEL.into(),
        no_speech_prob: 1.0,
        ..Default::default()
    };
    a.finish_comparison(n, Ok(&empty));
    let row = a.rows.back().unwrap();
    assert!(row.heard.is_some() && row.admitted == Some(false));
    assert!(
        row.comparison.result.is_none() && row.comparison.check == Check::Failed(Failure::Empty)
    );
}

fn trial_read(a: &mut Archive, n: u64, other: bool, text: &str) {
    let (id, mut ticket, mut request) = take(a);
    assert_eq!(id, n);
    assert!(ticket.prepare(&mut request));
    assert!(request.include_trial_voice && request.mode() == SttMode::SignalTrial);
    assert_eq!((request.sample_rate, request.beam_size), (16_000, 5));
    assert_eq!(request.language, "es");
    assert!(request.initial_prompt.is_empty() && request.hotwords.is_empty());
    assert_eq!(request.pcm_f32le.len(), FRAME * 4 * 4);
    assert_eq!(ticket.pair_candidate(), other);
    let reply = if other {
        voiced(text, 1, 0, 0)
    } else {
        voiced(text, 3, 3, 3)
    };
    if other {
        ticket = a
            .open_signal_pair(id, ticket, &reply, NOW)
            .unwrap()
            .measure()
            .unwrap();
    }
    a.finish_signal(id, ticket, Ok(&reply));
}

fn filtered() -> TranscribeResponse {
    TranscribeResponse {
        no_speech_prob: 0.7_f32.next_up(),
        ..result(FIRST)
    }
}

// RW161. Only the projected job and trial labels enter this count.
// They cannot establish a rejection reason or admission state.
fn peer_when_both_unavailable(page: &Value) -> (usize, usize) {
    let mut both = 0;
    let mut other_only = 0;
    for row in page["rows"].as_array().unwrap() {
        if row["read_coverage"] == json!({"second":"unavailable","third":"unavailable"}) {
            both += 1;
            let views = &row["trial_coverage"];
            other_only += usize::from(
                views[0]["trial_state"] == "unavailable" && views[1]["trial_state"] == "done",
            );
        }
    }
    (other_only, both)
}

fn four_rows(reject_first_two: bool) -> (CommandReviewStatus, Value, Overlap, Value) {
    let mut a = Archive::new().unwrap();
    for n in 1..=4 {
        // Change only the location of the two RC1 failures. Keep the
        // acoustic evidence and both neutral outcomes fixed at every index.
        let reject = (n <= 2) == reject_first_two;
        let second = if reject { filtered() } else { result(FIRST) };
        prepare(&mut a, n, Ok(&second), true);
        let row = a.rows.back().unwrap();
        assert_eq!(row.alternative.is_none(), reject);
        trial_read(&mut a, n, false, "");
        trial_read(&mut a, n, true, if n <= 2 { FIRST } else { "" });
        trial_read(&mut a, n, false, "");
        trial_read(&mut a, n, false, "");
    }
    let mut status = CommandReviewStatus::default();
    a.summarize(&mut status);
    let page = a.acoustic_page(0, "living", 0, NOW, true).unwrap();
    let rows = page["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row["pair_available"], true);
        let views = &row["trial_coverage"];
        assert_eq!(views[0], trial("unavailable", "sustained", "four"));
        let state = if row["index"].as_u64().unwrap() <= 2 {
            "done"
        } else {
            "unavailable"
        };
        assert_eq!(views[1], trial(state, "brief", "rail"));
    }
    // No previously stored text is openable during the new projection.
    a.cipher = Cipher::new().unwrap();
    let reads = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    let mut prior = reads.clone();
    for row in prior["rows"].as_array_mut().unwrap() {
        let unavailable = (row["index"].as_u64().unwrap() <= 2) == reject_first_two;
        let second = if unavailable { "unavailable" } else { "done" };
        assert_eq!(
            row.as_object_mut().unwrap().remove("read_coverage"),
            Some(json!({"second":second,"third":"unavailable"}))
        );
    }
    assert_eq!(prior, page);
    (status, page, overlap(&a.rows, NOW), reads)
}

#[tokio::test(start_paused = true)]
async fn identical_totals_and_acoustic_pages_hide_opposite_channel_coverage() {
    let (left, a, hit, a_reads) = four_rows(true);
    let (right, b, miss, b_reads) = four_rows(false);
    assert_eq!(
        (
            left.saved_requests,
            left.recheck_failed,
            left.comparison_failed
        ),
        (4, 2, 4)
    );
    assert_eq!(left, right);
    assert_eq!(a, b);
    // This fixture fixes first-read availability, admission and failure causes.
    assert_eq!(peer_when_both_unavailable(&a_reads), (2, 2));
    assert_eq!(peer_when_both_unavailable(&b_reads), (0, 2));
    assert_eq!(
        hit,
        Overlap {
            rejected: 2,
            paired: 2,
            other_only: 2
        }
    );
    assert_eq!(
        miss,
        Overlap {
            rejected: 2,
            paired: 2,
            other_only: 0
        }
    );
}

#[tokio::test(start_paused = true)]
async fn no_credit_for_absent_pending_operational_or_expiring_rows() {
    let mut a = Archive::new().unwrap();
    prepare(&mut a, 1, Ok(&filtered()), false);
    trial_read(&mut a, 1, false, "");
    trial_read(&mut a, 1, false, FIRST); // Peak is not the missing peer.
    trial_read(&mut a, 1, false, "");
    let one = Overlap {
        rejected: 1,
        ..Default::default()
    };
    assert_eq!(overlap(&a.rows, NOW), one);
    prepare(&mut a, 2, Err(Failure::Timeout), true);
    trial_read(&mut a, 2, false, "");
    assert_eq!(overlap(&a.rows, NOW), one);
    trial_read(&mut a, 2, true, FIRST);
    assert_eq!(overlap(&a.rows, NOW), one);
    // The second row timed out. It contributes to unavailable but not RC1.
    let reads = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    assert_eq!(peer_when_both_unavailable(&reads), (1, 2));
    trial_read(&mut a, 2, false, "");
    trial_read(&mut a, 2, false, "");

    prepare(&mut a, 3, Ok(&filtered()), true);
    trial_read(&mut a, 3, false, "");
    assert_eq!(
        overlap(&a.rows, NOW),
        Overlap {
            rejected: 2,
            ..Default::default()
        }
    );
    let pending = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    assert_eq!(
        pending["rows"][0]["trial_coverage"][1],
        trial("pending", "none", "unknown")
    );
    assert_eq!(peer_when_both_unavailable(&pending), (1, 3));
    trial_read(&mut a, 3, true, FIRST);
    let complete = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    assert_eq!(peer_when_both_unavailable(&complete), (2, 3));
    let visible = Overlap {
        rejected: 2,
        paired: 1,
        other_only: 1,
    };
    let bound = a.rows[0].until - 5_000;
    assert_eq!(overlap(&a.rows, bound - 1), visible);
    assert_eq!(overlap(&a.rows, bound), Overlap::default());
    tokio::time::advance(Duration::from_millis(bound - NOW - 1)).await;
    assert_eq!(overlap(&a.rows, NOW), visible);
    tokio::time::advance(Duration::from_millis(1)).await;
    assert_eq!(overlap(&a.rows, NOW), Overlap::default());
}

#[tokio::test(start_paused = true)]
async fn an_optional_pair_scan_is_not_a_precondition_for_a_peer_reading() {
    let mut a = Archive::new().unwrap();
    prepare(&mut a, 1, Ok(&filtered()), true);
    trial_read(&mut a, 1, false, "");
    let (id, mut ticket, mut input) = take(&mut a);
    assert!(ticket.prepare(&mut input) && ticket.pair_candidate());
    // Model the worker omitting the optional cross-channel measurement.
    a.finish_signal(id, ticket, Ok(&voiced(FIRST, 1, 0, 0)));
    let row = &acoustic(&a)["rows"][0];
    assert_eq!(row["pair_available"], false);
    assert_eq!(row["trial_coverage"][1], trial("done", "brief", "rail"));
    assert_eq!(
        overlap(&a.rows, NOW),
        Overlap {
            rejected: 1,
            paired: 0,
            other_only: 1
        }
    );
}

#[tokio::test(start_paused = true)]
async fn read_coverage_keeps_the_page_when_a_trial_lacks_valid_voice_counts() {
    let mut a = Archive::new().unwrap();
    prepare(&mut a, 1, Ok(&filtered()), true);
    let (id, mut ticket, mut input) = take(&mut a);
    assert!(ticket.prepare(&mut input));
    let mut reply = voiced("", 3, 3, 3);
    // Five frames cannot describe this four-frame view. The checked replay
    // and levels are still valid and the missing voice is not called quiet.
    reply
        .wake_replay
        .as_mut()
        .unwrap()
        .trial_voice
        .as_mut()
        .unwrap()
        .frames = Some(5);
    a.finish_signal(id, ticket, Ok(&reply));
    let reads = a.read_coverage_page(0, "living", 0, NOW).unwrap();
    assert_eq!(peer_when_both_unavailable(&reads), (0, 1));
    assert_eq!(
        reads["rows"][0]["trial_coverage"][0],
        trial("unavailable", "levels", "four")
    );
}

impl Archive {
    // Fault injection only. Public insertion derives both values from the
    // same turn and cannot pair a follow-up series with a direct origin.
    pub(in crate::pipeline::review) fn rw161_mismatch_oldest_turn(&mut self) {
        let row = self.rows.front_mut().unwrap();
        assert_eq!(row.page_kind(), Some("follow_up"));
        assert!(row.signals.is_some() && row.show_trials("follow_up", Detail::SignalBands));
        row.origin = "direct";
        assert!(!row.show_trials("follow_up", Detail::SignalBands));
    }
}
