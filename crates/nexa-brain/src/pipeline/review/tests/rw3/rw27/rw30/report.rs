//! Count only assigned jobs as pending. A missing slot and a failed
//! delivery are separate from a retained or evicted pending trial.
use super::*;

fn distribution(numbers: impl Iterator<Item = usize>) -> Value {
    let mut values: Vec<_> = numbers.collect();
    values.sort_unstable();
    let n = values.len();
    let at = |q: usize| values.get((q * n).div_ceil(100).saturating_sub(1));
    json!({"n":n,"min":values.first(),"p50":at(50),"p95":at(95),"max":values.last()})
}

fn groups(f: impl Fn(Option<u64>) -> Value) -> Value {
    let mut out = json!({"all":f(None)});
    for ms in LENGTHS {
        out[ms.to_string()] = f(Some(ms));
    }
    out
}

pub(super) fn admissions(entries: &[Entry], limit: usize, raw: bool) -> Value {
    groups(|ms| {
        let rows: Vec<_> = entries
            .iter()
            .filter(|e| e.clip.kind == DIRECT && ms.is_none_or(|m| m == e.clip.ms))
            .collect();
        let free = |e: &Entry| limit - e.primary;
        let need = |e: &Entry| reserve(e.clip).saturating_sub(free(e));
        let short: Vec<_> = rows
            .iter()
            .copied()
            .filter(|e| !e.offered && need(e) > 0)
            .collect();
        let count = |f: &dyn Fn(&Entry) -> bool| rows.iter().filter(|e| f(e)).count();
        let mut group = json!({
            "commands": rows.len(),
            "offered": count(&|e| e.offered),
            "attached": count(&|e| e.attached),
            "offer_not_attached": count(&|e| e.offered && !e.attached),
            "offered_without_budget": count(&|e| e.offered && need(e)>0),
            "accepted_without_budget": count(&|e| e.attached && need(e)>0),
            "rejected_with_budget": count(&|e| !e.offered && need(e)==0),
            "rejected_short":short.len(),
            "used_before_insert_bytes":distribution(rows.iter().map(|e| e.before)),
            "free_at_offer_bytes": distribution(rows.iter().map(|e| free(e))),
            "evicted_at_insert":distribution(rows.iter().map(|e| e.removed)),
            "free_after_delivery_bytes":distribution(rows.iter().map(|e| limit-e.used)),
            "required_bytes": distribution(rows.iter().map(|e| reserve(e.clip))),
            "deficit_bytes": distribution(short.iter().map(|e| need(e))),
            "short_pcm_alone_would_fit":short.iter().filter(|e| free(e)>=saved(e.clip)).count(),
        });
        if raw {
            // A point question at each raw insertion, holding that instant's
            // actual evictions fixed. The reduced primary itself never yields
            // the extra metadata. Never count that credit again in compact B,
            // or feed the instantaneous answers into subsequent admissions.
            group["raw_only"] = json!({
                "saving_alone_covers_peer":short.iter().filter(|e| saved(e.clip)>=reserve(e.clip)).count(),
                "saving_covers_observed_gap":short.iter().filter(|e| saved(e.clip)>=need(e)).count(),
                "still_short":short.iter().filter(|e| saved(e.clip)<need(e)).count(),
                "remaining_gap_bytes":distribution(short.iter().map(|e| need(e).saturating_sub(saved(e.clip)))) ,
                "saving_bytes":distribution(rows.iter().map(|e| saved(e.clip))),
            });
        }
        group
    })
}

fn phase(p: &Phase) -> Value {
    let channels = groups(|ms| {
        let mut group = json!({});
        for (key, gone) in [("retained", false), ("evicted", true)] {
            let rows: Vec<_> = p
                .peers
                .iter()
                .filter(|r| r.evicted == gone && ms.is_none_or(|m| m == r.ms))
                .collect();
            let count = |state| rows.iter().filter(|r| r.state == state).count();
            group[key] = json!({
                "commands":rows.len(),
                "absent":count(Peer::Absent),
                "done":count(Peer::Done),
                "failed":count(Peer::Failed),
                "pending":count(Peer::Pending),
                "pending_nominal_ms":count(Peer::Pending) as u64 * COST[3],
                "pending_age_ms":distribution(rows.iter().filter(|r| r.state==Peer::Pending).map(|r| r.age_ms as usize)),
            });
        }
        group
    });
    for key in ["retained", "evicted"] {
        let group = &channels["all"][key];
        let expected = &p.work.summary[key][DIRECT];
        assert_eq!(group["commands"], expected["rows"]);
        assert_eq!(
            group["commands"].as_u64().unwrap() - group["absent"].as_u64().unwrap(),
            expected["paired_channel"].as_u64().unwrap()
        );
    }
    json!({"opposite":channels,"rw27":p.work.summary})
}

pub(super) fn describe(trial: &Trial, limit: usize, raw: bool) -> Value {
    json!({
        "peak_bytes":trial.entries.iter().map(|e| e.used).max(),
        "max_evicted_at_once":trial.entries.iter().map(|e|e.removed).max(),
        "admission":admissions(&trial.entries,limit,raw),
        "load":phase(&trial.load),
        "recovery":phase(&trial.recovery),
    })
}

pub(super) fn paired(a: &Trial, b: &Trial) -> Value {
    groups(|ms| {
        let mut counts = [0usize; 4];
        for (x, y) in a.entries.iter().zip(&b.entries) {
            if x.clip.kind == DIRECT && ms.is_none_or(|m| m == x.clip.ms) {
                counts[usize::from(x.attached) * 2 + usize::from(y.attached)] += 1;
            }
        }
        let [neither, gain, loss, both] = counts;
        json!({"both":both,"neither":neither,"gained":gain,"lost":loss})
    })
}
