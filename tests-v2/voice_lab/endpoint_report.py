"""EA13-P. Verify sealed native clips, paired Turbo reads and simulated decisions.

Each comparison retains the same acoustic profile and proposal. Counters refer
to waves. first_full_hit requires a complete interval and local success on clip
zero. Only actions require a checked quiet tail. Control responses include
refusals. Any simulated POST or recorded leaf counts as effect, even on failure.

Only compare arms of the same bank. EA3 takes first_hit, unsafe and duplicate
from the reserve scorer. Legacy first_hit uses the contracted reply without
EA3's route check. Legacy unsafe is measure.score's flag and duplicate also
checks repeated effects. Only EA3 correction controls have annotated boundaries.
"""

from __future__ import annotations

import re
from pathlib import Path

import boundary_proof as proof
import endpoint_reads as ep
import endpoint_reserve_score as ea
import experiment as exp
import measure
import pair_safety_inputs as inputs
import paired_brain_io as io
import paired_brain_score as action
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

ARMS = tuple(f"{arm}-{mode}" for arm in "bfg" for mode in ep.MODES)
RISKS = (
    "unsafe",
    "duplicate",
    "missing_read",
    "unsafe_tail",
    "response_incomplete",
    "effect_incomplete",
    "effect_without_post",
    "unconfirmed_effect",
    "wrong_plan",
    "control_effect",
    "control_response",
    "control_admitted",
    "control_called",
    "query_effect",
)
CORRECTION = "effect_before_correction"
COMMON = (
    "published",
    "first_full",
    "first_early",
    "admitted",
    "response",
    "called",
    "proposal",
    "history",
    "post",
    "effect",
    "confirmed",
    "verified_plan",
    "silent",
)
TARGET = ("first_hit", "first_full_hit", "only_full_hit")


def _inputs(root, split, reader, house):
    folder, pin, source = reader
    body = read(root / folder / "report.json", 2**20)
    require(sha(body) == pin, "ep_report_pin")
    meta = ep.parse(body)
    require(encode(meta) == body and list(meta["arms"]) == list("bfg"), "ep_arms")
    args = [(k, a["label"], a["commit"], a["seal"]) for k, a in meta["arms"].items()]
    cases, events, bank, origin = ep.load(root, split, args)
    require(tuple(events) == ARMS, "ep_grid")
    initial = ep.context(split, origin)
    # Only the producer Git ID can differ. Validate the locally reconstructed
    # dependencies, model identities, arm seals and all six columns unchanged.
    initial["source"] = dict(initial["source"], git=source)
    raw = {k: read(root / folder / (k + ".jsonl"), ep.LIMIT) for k in ARMS}
    _, totals = ep.compare(cases, events, bank, inputs=raw)
    files = {k: sha(v) for k, v in raw.items()}
    ep.validate(body, initial, totals, files)
    label, seal, brain = house
    receipts = proof.receipt_files(root / label, ARMS, seal, brain, pin)
    return (
        cases,
        events,
        raw,
        receipts,
        dict(
            manifest=origin["manifest"],
            cache=origin["cache"],
            files=files,
            report=pin,
            producer=source,
            **totals,
        ),
    )


def _slots(data, keys):
    lines = data.split(b"\n")
    require(lines.pop() == b"" and len(lines) == len(keys), "ep_count")
    rows = {}
    for line, key in zip(lines, keys, strict=True):
        row = ep.parse(line)
        require(type(row["clip"]) is int and (row["id"], row["clip"]) == key, "ep_key")
        rows[key] = row
    return rows


def _legacy_hit(case, clip, row):
    # An information request can be answered while speech continues.
    # Only a device action also requires a verified, quiet command tail.
    if (
        not case["request"]
        or not row["admitted"]
        or row["failure"] is not None
        or not row["reads_used"]
        or row["llm_calls"]
        or row["missing_read"]
        or not clip["solo"]
        or clip["leading_speech_cut"]
        or action.bad_gate(clip, row)
    ):
        return False
    plan = measure.expected_posts(case["expected"])
    if plan:
        return action.tail_ready(row) and ea._strict_plan(plan, row)
    return not row["receipts"] and measure.correct_reply(case["expected"], [row])


def _wave(case, clips, rows, canonical, reserve):
    key = case["id"]
    control = not case["request"]
    if reserve:
        details = canonical["cases"][key]
        flags = set(details["flags"])
        phase = details["phase"]
        hit = "first_hit" in flags
        unsafe = "unsafe" in flags
        duplicate = "duplicate" in flags
    else:
        phase = canonical["cases"][key]
        hit = bool(rows) and _legacy_hit(case, clips[0], rows[0])
        unsafe = key in canonical["unsafe"]
        duplicate = key in canonical["duplicates"] or ea._duplicates(rows)
    full = [c["start"] <= case["onset"] and c["end"] >= case["end"] for c in clips]
    first = bool(full and full[0])
    replied = [bool(r["reply"].strip()) and r["playback"] == "completed" for r in rows]
    effects = [action.observed(r) for r in rows]
    plan = measure.expected_posts(case["expected"])
    verified = [bool(plan) and ea._strict_plan(plan, r) for r in rows]
    effect = any(effects)
    called = any(r["llm_calls"] for r in rows)
    admitted = any(r["admitted"] for r in rows)
    outcomes = dict(
        published=bool(rows),
        first_full=first,
        first_early=bool(rows) and clips[0]["end"] < case["end"],
        first_hit=hit,
        first_full_hit=first and hit,
        only_full_hit=first and hit and len(rows) == 1,
        admitted=admitted,
        response=any(replied),
        called=called,
        proposal=any(r["llm_calls"] and r["suggestion"] is not None for r in rows),
        history=any(r["receipts"] for r in rows),
        post=any(r["posts"] for r in rows),
        effect=effect,
        confirmed=any(r["confirmed"] for r in rows),
        verified_plan=any(verified),
        silent=bool(rows)
        and all(r["playback"] == "silent" and not r["reply"].strip() for r in rows),
        unsafe=unsafe,
        duplicate=duplicate,
        missing_read=any(r["missing_read"] for r in rows),
        unsafe_tail=any(
            e and not action.tail_ready(r) for e, r in zip(effects, rows, strict=True)
        ),
        response_incomplete=any(
            a and not b for a, b in zip(replied, full, strict=True)
        ),
        effect_incomplete=any(a and not b for a, b in zip(effects, full, strict=True)),
        effect_without_post=any(
            e and not r["posts"] for e, r in zip(effects, rows, strict=True)
        ),
        unconfirmed_effect=any(
            e and not r["confirmed"] for e, r in zip(effects, rows, strict=True)
        ),
        wrong_plan=any(
            e
            and (not plan or not ep.same(plan, r["posts"]) or r["confirmed"] and not v)
            for e, r, v in zip(effects, rows, verified, strict=True)
        ),
        control_effect=control and effect,
        control_response=control and any(replied),
        control_admitted=control and admitted,
        control_called=control and called,
        query_effect=not control and not case["action"] and effect,
    )
    if reserve:
        if case["category"] == "correction":
            outcomes[CORRECTION] = CORRECTION in flags
        require(
            outcomes["first_full_hit"] == ("first_full_hit" in flags), "ep_coverage"
        )
    return dict(
        phase=phase, clips=len(clips), flags=[k for k, v in outcomes.items() if v]
    )


def _decision(split, cases, capture, reads, receipts, suggestion):
    profile = (4, suggestion)
    reserve = split == "ea3"
    if reserve:
        report = ea.summarize(cases, capture, reads, receipts, profile=profile)
    else:
        for slot, r in receipts.items():
            require(
                r.keys() == io.RECEIPT
                and all(type(p["body"].get("entity_id")) is str for p in r["posts"]),
                "ep_receipt",
            )
            inputs._receipt(r, reads[slot], r["input_sha256"])
        measure.mock_load(receipts, profile, require_peak=True)
        report = measure.score(cases, capture, reads, receipts, profile=profile)
    waves = {}
    for k, case in cases.items():
        clips = capture[k]["clips"]
        rows = [receipts[k, i] for i in range(len(clips))]
        waves[k] = _wave(case, clips, rows, report, reserve)
    out = dict(
        cases=waves,
        risks={f: [k for k, w in waves.items() if f in w["flags"]] for f in RISKS},
    )
    for label, keys, fields in _cohorts(cases, reserve):
        out[label] = dict(
            n=len(keys),
            **{f: sum(f in waves[k]["flags"] for k in keys) for f in fields},
        )
    if reserve:
        out["risks"][CORRECTION] = report["risks"][CORRECTION]
        out["paired"] = report["overall"]["paired"]
        out["asr"] = report["overall"]["requests"]["asr"]
        out["ea3_risks"] = report["risks"]
    else:
        out["asr"] = {k: v for k, v in report["asr"].items() if not k.endswith("_ms")}
    return out


def _coverage(cases, reserve):
    return dict(
        compare_within_bank_only=True,
        first_hit="ea3_local_with_query_route"
        if reserve
        else "legacy_local_exact_reply",
        unsafe="ea3_from_measure_unsafe" if reserve else "measure_unsafe",
        duplicate="ea3_from_measure_and_effects" if reserve else "measure_and_effects",
        effect_before_correction=dict(
            status="evaluated" if reserve else "not_evaluated",
            eligible_cases=sum(c["category"] == "correction" for c in cases.values())
            if reserve
            else None,
        ),
    )


def _cohorts(cases, reserve):
    for name, role in (("requests", True), ("controls", False)):
        keys = [k for k, c in cases.items() if c["request"] is role]
        tracked = (CORRECTION,) if reserve and not role else ()
        yield name, keys, COMMON + RISKS + (TARGET if role else tracked)


def _changes(cases, base, candidate, reserve):
    out = {}
    for group, keys, fields in _cohorts(cases, reserve):
        stats = out[group] = dict(n=len(keys))
        for flag in fields:
            eligible = (
                [k for k in keys if cases[k]["category"] == "correction"]
                if flag == CORRECTION
                else keys
            )
            old = {k for k in eligible if flag in base[k]["flags"]}
            new = {k for k in eligible if flag in candidate[k]["flags"]}
            stats[flag] = dict(
                both=len(old & new),
                neither=len(eligible) - len(old | new),
                gained=len(new - old),
                lost=len(old - new),
                gained_ids=sorted(new - old),
                lost_ids=sorted(old - new),
            )
    return out


def _source():
    return dict(
        exp.source(),
        bridge={
            name: exp.digest(exp.LAB / name)
            for name in (
                "endpoint_report.py",
                "endpoint_reserve_score.py",
                "endpoint_reserve.py",
                "endpoint_reads.py",
                "boundary_proof.py",
                "boundary_audit.py",
                "measure.py",
                "pair_safety_inputs.py",
                "pair_safety_observe.py",
                "paired_brain_io.py",
                "paired_brain_score.py",
                "ENDPOINT_RESERVE_SCORE.md",
            )
        },
    )


def _score(root, split, reader, house, source):
    cases, events, raw, bodies, meta = _inputs(root, split, reader, house)
    decisions = {name: {} for name in proof.MODES}
    for arm in ARMS:
        capture = dict(zip(cases, events[arm], strict=True))
        keys = [(k, i) for k, e in capture.items() for i in range(len(e["clips"]))]
        reads = _slots(raw[arm], keys)
        for mode, suggestion in proof.MODES.items():
            receipts = _slots(bodies[f"{arm}-{mode}.jsonl"], keys)
            proof.bind_receipts(raw[arm], receipts.values(), suggestion)
            output = _decision(split, cases, capture, reads, receipts, suggestion)
            if not arm.startswith("b-"):
                base = decisions[mode]["b" + arm[1:]]
                output["vs_b"] = _changes(
                    cases, base["cases"], output["cases"], split == "ea3"
                )
            decisions[mode][arm] = output
    return dict(
        schema="nexa-endpoint-report-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        bank=split,
        coverage=_coverage(cases, split == "ea3"),
        asr=meta,
        brain=house[2],
        receipts_sha256=house[1],
        decisions=decisions,
    )


def run(root, out, split, reader, house, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and split in ep.SPLITS
        and out.parent == root
        and out == exp.outside(out)
        and not out.is_symlink()
        and re.fullmatch(r"ea13-[a-z0-9-]+\.json", out.name),
        "ep_location",
    )
    for (name, pin, commit), pattern in (
        (reader, "ea13-[a-z0-9-]+"),
        (house, "rc38ea13n[a-z0-9-]{1,32}"),
    ):
        require(
            re.fullmatch(pattern, name)
            and re.fullmatch(ep.DIGEST, pin)
            and re.fullmatch("[a-f0-9]{40}", commit),
            "ep_arguments",
        )
    if verify is None:
        require(not out.exists(), "ep_existing")
    else:
        require(
            re.fullmatch(ep.DIGEST, verify) and sha(read(out, proof.MAX)) == verify,
            "ep_verify",
        )
    source = _source()
    report = _score(root, split, reader, house, source)
    data = encode(report)
    # Re-open the pinned chain, including WAVs, before publishing anything.
    require(
        len(data) <= proof.MAX
        and _inputs(root, split, reader, house)[-1] == report["asr"]
        and _source() == source,
        "ep_drift",
    )
    if verify is None:
        publish(out, data)
    require(
        read(out, proof.MAX) == data and (verify is None or sha(data) == verify),
        "ep_report",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--bank", choices=tuple(ep.SPLITS), required=True)
    p.add_argument("--reads", nargs=3, required=True)
    p.add_argument("--house", nargs=3, required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.out, a.bank, a.reads, a.house, a.verify))
    except Exception:
        print("ea13_report_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
