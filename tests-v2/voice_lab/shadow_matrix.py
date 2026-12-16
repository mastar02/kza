"""SV1. Counterfactual shadow text, frozen synthetic audio and private mock houses."""

from __future__ import annotations

import sys
from pathlib import Path

import experiment as exp
import measure
import shadow_inputs as data
import shadow_score as scoring
import verifier_compare as metrics
import verifier_io as io
from experiment import require
from verifier_io import encode, save, sha

PREREG = "72bfc6a7950aab51dacfcbcc2710fb78ef9d543a"
VP2 = "17ae4ab870531f7e7b8d28144155d1fc221ee2b9cdd9f595fa58097566a1ee6d"
SM1R = "536fb671f8f3c093cde1e9761286b95cdcd5f0cc73eabb5c08328070381a1368"
SPLITS = ("tune", "guard", "holdout")
ARMS = ("base", "moon", "ctces", "rnnte", "canary", "omni", "nano", "cohere", "adapted")
PROFILES = {"silent": None, "turn_on": "turn_on", "turn_off": "turn_off"}


def source():
    require(
        ARMS[1:] == tuple(data.ENGINES) and PROFILES == io.history.PROFILES,
        "sv1_protocol",
    )
    state = exp.source()
    require(state["dirty"] is False, "sv1_checkout")
    files = [
        "tests-v2/voice_lab/" + name
        for name in (
            "SHADOW_MATRIX.md",
            "shadow_matrix.py",
            "shadow_inputs.py",
            "shadow_score.py",
            "SHADOW_SCORE.md",
            "SHADOW_INPUTS.md",
            "verifier_io.py",
            "verifier_compare.py",
            "ablate_transcript.py",
            "pair_safety_observe.py",
            "paired_brain_io.py",
            "paired_brain_score.py",
            "light_losses_inputs.py",
            "light_losses_score.py",
            "word_context_score.py",
            "sherpa_inputs.py",
            "sherpa_matrix.py",
            "sherpa_score.py",
            "rebind_reads.py",
            "phase_repeat_inputs.py",
        )
    ]
    state["runners"].update({k: exp.digest(exp.ROOT / k) for k in files})
    return state


def seal(root):
    require(root == exp.outside(root) and root.is_dir(), "sv1_root")
    for folder, pin in (("rc36vp2extract1", VP2), ("rc37sm1rerun1", SM1R)):
        path = root / folder / "output.pins"
        require(
            path == exp.outside(path)
            and path.is_file()
            and path.stat().st_size < 65536
            and exp.digest(path) == pin,
            "sv1_bundle",
        )


def bind(inputs, engine):
    """Adapt to the fixed VP2 API. Only type 5 can receive new text."""
    require(engine in ARMS, "sv1_engine")
    cases, events, reads, verified = inputs
    changed = {
        k: {"candidate": observations[engine]} for k, observations in verified.items()
    }
    # Every arm, including base, uses the same serialization and the same path suffix.
    result = cases, events, reads, changed
    files = io.variant(*result[1:], "candidate")
    keys = {r["id"] for r in reads if r["kind"] == 5}
    require(
        keys == set(verified)
        and all(set(v) == set(ARMS) for v in verified.values())
        and all(
            v["shadow"] == verified[v["id"]]["base"]["text"]
            for v in reads
            if v["kind"] == 5
        ),
        "sv1_arms",
    )
    for name, expected, capture in (
        ("reads.jsonl", reads, False),
        ("capture.jsonl", events, True),
    ):
        before = {}
        for record in expected:
            key = record["id"]
            require(key not in before, "sv1_duplicate")
            copy = record.copy()
            if key in keys:
                text = changed[key]["candidate"]["text"]
                require(type(text) is str and len(text.encode()) <= 16384, "sv1_read")
                if capture:
                    (one,) = copy["clips"]
                    require(
                        one["kind"] == 5
                        and one["shadow"] == verified[key]["base"]["text"],
                        "sv1_capture",
                    )
                    copy["clips"] = [dict(one, shadow=text)]
                else:
                    copy["shadow"] = text
            before[key] = copy
        require(
            keys <= before.keys()
            and files[name] == b"".join(map(encode, before.values())),
            "sv1_only_text",
        )
    return result, files


def timing(verified, engine):
    values = [row[engine] for row in verified]
    wall = [v["latency_ms"] for v in values]
    return dict(
        measure.percentiles(wall),
        max=round(max(wall), 3),
        at_budget=sum(t >= 1800 for t in wall),
        cpu_ms=None
        if engine == "base"
        else measure.percentiles([v["cpu_ms"] for v in values]),
        empty=sum(not v["text"].strip() for v in values),
        same_text=sum(v[engine]["text"] == v["base"]["text"] for v in verified),
    )


def simulate(root, profile):
    path = root / "reads.jsonl"
    out = root / (profile + ".receipts.jsonl")
    audit = {"artifacts": {}, "steps": []}
    variables = dict(DECISIONS=path, RECEIPTS=out, CONCURRENCY=4)
    if PROFILES[profile] is not None:
        variables["SUGGESTION"] = PROFILES[profile]
    exp.rust(audit, "synthetic_voice_decisions", out, variables)
    require(
        len(audit["steps"]) == 1 and audit["artifacts"][out.name] == exp.digest(out),
        "sv1_stage",
    )


def invariant(baseline, rows, verified, engine):
    require(
        set(baseline) == set(rows) and verified.keys() <= rows.keys(), "sv1_coverage"
    )
    n = 0
    for k, row in rows.items():
        if (
            k not in verified
            or verified[k]["base"]["text"] == verified[k][engine]["text"]
        ):
            scoring.require_unchanged(baseline[k], row)
            n += 1
    return n


def cell(inputs, folder, engine, reference, execute):
    cases, _, _, verified = inputs
    bound, files = bind(inputs, engine)
    dest = folder / engine
    vp2 = dest / "candidate"
    if execute:
        dest.mkdir(mode=0o700)
        vp2.mkdir(mode=0o700)
        for k, body in files.items():
            save(vp2 / k, body)
    require(exp.outside(vp2) == vp2 and set(dest.iterdir()) == {vp2}, "sv1_folder")
    profiles = {}
    reasons = set()
    for profile in PROFILES:
        if execute:
            simulate(vp2, profile)
        rows, proof = io.receipts(dest, bound, "candidate", profile)
        flags = metrics.decisions(inputs, rows, proof, engine)
        if engine == "base":
            reference[profile] = (flags, rows)
        base_flags, base_rows = reference[profile]
        checked = invariant(base_rows, rows, verified, engine)
        summary = scoring.summarize(cases, base_flags, flags, base_rows, rows)
        reasons.update(summary["blockers"])
        if (
            engine != "base"
            and any(c["request"] for c in cases.values())
            and not summary["groups"]["off_here"]["all"]["gained"].get("correct", 0)
        ):
            reasons.add("no_off_here_gain")
        profiles[profile] = dict(
            score=summary,
            identical_inputs=checked,
            receipt_sha256=proof["receipts_sha256"],
            phases=proof["phases"],
            posts=sum(len(v["posts"]) for v in rows.values()),
            llm_calls=sum(v["llm_calls"] for v in rows.values()),
            n=len(rows),
        )
    require(
        {x.name for x in vp2.iterdir()}
        == set(files) | {f"{p}.receipts.jsonl" for p in PROFILES},
        "sv1_extra",
    )
    return dict(
        profiles=profiles,
        blockers=sorted(reasons),
        hashes={k: sha(v) for k, v in files.items()},
    )


def matrix(root, out, execute):
    seal(root)
    src = source()
    require(
        out.parent == root
        and out == exp.outside(out)
        and out.name.startswith("sv1-")
        and (not out.exists() if execute else out.is_dir()),
        "sv1_output",
    )
    if execute:
        out.mkdir(mode=0o700)
    complete = {k: set() for k in ARMS}
    complete["canary"].add("eos_fallback")
    groups = {}
    total = 0
    verified = []
    for split in SPLITS:
        inputs = data.load(root, split)
        folder = out / split
        if execute:
            folder.mkdir(mode=0o700)
        require(exp.outside(folder) == folder, "sv1_split")
        baseline = {}
        cells = {}
        observations = list(inputs[3].values())
        verified.extend(observations)
        for engine in ARMS:
            result = cell(inputs, folder, engine, baseline, execute)
            stats = timing(observations, engine)
            if stats["at_budget"]:
                complete[engine].add("latency")
            complete[engine].update(result["blockers"])
            cells[engine] = dict(result, latency_ms=stats)
            total += sum(t["n"] for t in result["profiles"].values())
            print("checked", split, engine, total, flush=True)
        require({p.name for p in folder.iterdir()} == set(ARMS), "sv1_files")
        groups[split] = cells
    seal(root)
    require(
        total == 12123 and len(verified) == 202 and source() == src, "sv1_incomplete"
    )
    return dict(
        schema="nexa-synthetic-sv1-v1",
        source=src,
        preregistration=PREREG,
        synthetic_only=True,
        production_authorized_by_report=False,
        sm1r=SM1R,
        vp2=VP2,
        receipts=total,
        protocol=dict(concurrency=4, profiles=PROFILES, arms=ARMS, inputs=io.INPUTS),
        blockers={k: sorted(v) for k, v in complete.items()},
        latency_ms={k: timing(verified, k) for k in ARMS},
        groups=groups,
    )


def run(args):
    out = args.output
    target = out / "report.json"
    execute = args.verify is None
    result = encode(matrix(args.root, out, execute))
    if execute:
        save(target, result)
    else:
        require(
            target.is_file()
            and target == exp.outside(target)
            and exp.digest(target) == args.verify == sha(result),
            "sv1_repeat",
        )
    require(
        {p.name for p in out.iterdir()} == set(SPLITS) | {target.name}, "sv1_artifacts"
    )
    print(sha(result))


def main(argv=None):
    parser = exp.Parser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        run(args)
    except Exception:
        print("sv1_rejected", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
