"""Paired publication contrasts. The decision to publish is never replayed here."""

import experiment as exp
import flow_pairs_bank as bank
import flow_pairs_inputs as inputs
from ablate_transcript import fingerprint, write_rows
from bridge_proof_inputs import COUNTERS, METHODS, check_pins
from experiment import require
from flow_pairs_score import FLAGS, POSITIONS, SHAPES, contrast, score

CANDIDATES = METHODS[1:]
LONG = max(bank.GAPS)


def evaluate(streams, labels):
    rows = []
    for key, item in labels.items():
        methods = {m: score(streams[m][key], item["zones"]) for m in METHODS}
        rows.append(
            dict(
                id=key,
                sha256=item["sha256"],
                pair=item["pair"],
                kind=item["kind"],
                gap_frames=item["gap_frames"],
                separation_samples=item["separation_samples"],
                sources=[z["source"] for z in item["zones"]],
                methods=methods,
                versus_current={
                    m: contrast(methods["current"], methods[m], same_wave=True)
                    for m in CANDIDATES
                },
            )
        )
    reference = {r["pair"]: r for r in rows if r["gap_frames"] == LONG}
    require(
        len(rows) == bank.TOTAL
        and len(reference) == bank.PAIRS
        and {(r["pair"], r["gap_frames"]) for r in rows}
        == {(i, gap) for i in range(bank.PAIRS) for gap in bank.GAPS},
        "pair_grid",
    )
    for r in rows:
        ref = reference[r["pair"]]
        require(
            ref["sources"] == r["sources"] and ref["kind"] == r["kind"],
            "wrong_long_reference",
        )
        if r["gap_frames"] != LONG:
            r["versus_long"] = {
                m: contrast(ref["methods"][m], r["methods"][m], same_wave=False)
                for m in METHODS
            }
    return rows


def positions(records):
    requests = [s for s in records if s["request"]]
    controls = [s for s in records if not s["request"]]
    return dict(
        requests=len(requests),
        whole=sum(s["whole"] for s in requests),
        unflagged_whole=sum(s["unflagged_whole"] for s in requests),
        missed=sum(not s["whole"] for s in requests),
        miss_reasons={
            k: sum(s["status"] == k for s in requests)
            for k in ("absent", "partial", "mixed", "duplicate")
        },
        controls=len(controls),
        exposed=sum(s["exposed"] for s in controls),
        duplicates=sum(s["contacts"] > 1 for s in records),
    )


def method(rows, name):
    events = [r["methods"][name] for r in rows]
    clips = [clip for e in events for clip in e["clips"]]
    rr = [e for e in events if all(s["request"] for s in e["positions"].values())]
    return dict(
        counts={k: sum(e["counts"][k] for e in events) for k in COUNTERS},
        published=len(clips),
        shapes={k: sum(c["shape"] == k for c in clips) for k in SHAPES},
        alerts={k: sum(c[k] for c in clips) for k in FLAGS},
        unresolved_selection_wavs=sum(e["unresolved_selection"] for e in events),
        unlocated_outcome_wavs=sum(e["unlocated_outcome"] for e in events),
        two_requests=len(rr),
        both_whole=sum(all(s["whole"] for s in e["positions"].values()) for e in rr),
        **{k: positions([e["positions"][k] for e in events]) for k in POSITIONS},
    )


def differences(rows, comparison, method):
    ds = [r[comparison][method] for r in rows if comparison in r]
    result = dict(
        wavs=len(ds),
        new_mixed=sum(d["new_mixed"] for d in ds),
        **{
            k: {
                f: sum(d[k][f] for d in ds)
                for f in ("lost", "gained", "new_exposure", "new_duplicate")
            }
            for k in POSITIONS
        },
    )
    if comparison == "versus_current":
        for field in (
            "changed_ordinary",
            "missing_ordinary",
            "unmatched",
            "unmatched_flagged",
        ):
            result[field] = sum(d[field] for d in ds)
        result["counterexample"] = bool(
            result["changed_ordinary"]
            or result["new_mixed"]
            or any(
                result[k][f]
                for k in POSITIONS
                for f in ("lost", "new_exposure", "new_duplicate")
            )
        )
    return result


def summarize(rows):
    return dict(
        wavs=len(rows),
        methods={m: method(rows, m) for m in METHODS},
        versus_current={m: differences(rows, "versus_current", m) for m in CANDIDATES},
        versus_long={m: differences(rows, "versus_long", m) for m in METHODS},
    )


def analyze(args, work):
    source = inputs.source()
    streams, labels, pins, protocol = inputs.load(args, source)
    rows = evaluate(streams, labels)
    report = {
        "overall": summarize(rows),
        "by_gap": {
            str(g): summarize([r for r in rows if r["gap_frames"] == g])
            for g in bank.GAPS
        },
    }
    protocol.update(
        source=source,
        comparison="exact_sample_intervals_v1",
        long_gap_frames=LONG,
        includes_followups=False,
        counts_located_by_position=False,
        timing_scope="synthetic_source_enqueue_only",
        pipeline_wall_bound="aggregate_only" if protocol["clock"] == "paced" else None,
        service_latency_measured=False,
    )
    path = work / "cases.jsonl"
    write_rows(path, rows)
    check_pins(pins)
    require(inputs.source() == source, "changed_source")
    return dict(
        protocol=protocol,
        protocol_sha256=fingerprint(protocol),
        cases_sha256=exp.digest(path),
        result=report,
    )
