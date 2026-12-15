"""Authenticate the frozen neutral pairs without reinterpreting old Git identities."""

from pathlib import Path

import bridge_proof_inputs as native
import experiment as exp
import flow_pairs_bank as bank
import flow_pairs_inputs as pairs
import island_reads_inputs as frozen
import measure
import paired_brain as prior
import paired_brain_io as proof
import paired_brain_score as score
import recognize
from ablate_transcript import fingerprint
from experiment import require
from rebind_reads import same

HISTORICAL = "b2bfb3dbbd2cc0675948a162127ad55818fc1bcc"
PAIRED = "1ffc7ce5577f2b5b660e1672e4e828f5170dafe56fe00f02d8e5b68507feef5b"
CASES = "c0bf80e6b6f276d27d80987a4cbb275ac6567c3350df03ce02cf23d283103aa7"
BANK = "9685586d99c446bd5c276bec1c11f9b905c68a5b2206c984740888ee8699a512"


def prepare(args):
    paths = [Path(args.paired[0]), Path(args.bank[0]), args.output]
    roots = [exp.outside(d) for d in paths]
    require(
        not any(d.is_symlink() for d in paths)
        and all(
            not d.is_relative_to(e)
            for i, d in enumerate(roots)
            for j, e in enumerate(roots)
            if i != j
        ),
        "overlapping_fixtures",
    )
    roots[2].mkdir(mode=0o700)
    return roots[2]


def verify_prior(run):
    p = run["protocol"]
    files = {"cases.jsonl"}
    for name in native.METHODS:
        files.add(f"{name}.decisions.jsonl")
        files.update(f"{name}.{profile}.receipts.jsonl" for profile in prior.PROFILES)
    require(
        run["schema"] == prior.SCHEMA
        and run["state"] == "complete"
        and run["scope"] == "synthetic_pairs_only"
        and all(
            run[k] is False
            for k in (
                "production_authorized_by_report",
                "physical_actions_measured",
                "continuous_session_measured",
                "service_latency_measured",
                "asr_measured",
            )
        )
        and run["source"]["git"] == HISTORICAL
        and run["source"]["dirty"] is False
        and run["protocol_sha256"] == fingerprint(p)
        and p["preregistration"] == prior.PREREGISTRATION
        and p["source_git"] == frozen.ORIGIN
        and p["runner_sha256"] == exp.digest(exp.LAB / "recognize.py")
        and same(p["options"], frozen.OPTIONS)
        and set(p["methods"]) == set(prior.ALL)
        and p["bank_run_sha256"] == BANK
        and p["manifest_sha256"] == pairs.MANIFEST
        and p["zones_sha256"] == pairs.ZONES
        and p["native_only"] == list(native.METHODS)
        and p["mock_profiles"] == prior.PROFILES
        and p["isolated_house_per_clip"] is True
        and same(p["concurrency"], proof.CONCURRENCY)
        and same(p["available_reads"], 1)
        and run["artifacts"].keys() == files
        and run["artifacts"]["cases.jsonl"] == CASES,
        "wrong_predecessor",
    )


def grid(root, pins):
    recipe = frozen.read_object(root / "run.json")
    p = recipe["protocol"]
    require(
        recipe["schema"] == "nexa-synthetic-flow-generate-v1"
        and recipe["scope"] == "synthetic_pairs_only"
        and recipe["state"] == "complete"
        and recipe["source"]["dirty"] is False
        and recipe["production_authorized_by_report"] is False
        and recipe["protocol_sha256"] == fingerprint(p)
        and p["split"] == bank.SPLIT
        and p["cases"] == bank.TOTAL
        and p["manifest_sha256"] == pairs.MANIFEST
        and p["zones_sha256"] == pairs.ZONES
        and same(p["gaps"], list(bank.GAPS))
        and p["sample_rate"] == 16000
        and p["frame"] == 1280,
        "wrong_bank",
    )
    manifest = recognize.indexed(root / "manifest.jsonl")
    zones = recognize.indexed(root / "zones.jsonl")
    keys = [
        f"tune-90-{i:03}-{j}" for i in range(bank.PAIRS) for j in range(len(bank.GAPS))
    ]
    require(list(manifest) == list(zones) == keys, "wrong_grid")
    for key, row in manifest.items():
        require(row["sha256"] == zones[key]["sha256"], "zone_sha")
    frozen.merge_pins(
        pins, ((root / (k + ".wav"), m["sha256"]) for k, m in manifest.items())
    )
    native.check_pins(pins)
    return manifest, zones


def inputs(path, method, source, root, manifest):
    """Project published clips only. Internal detector counters were not exported."""
    events = {k: {"clips": []} for k in manifest}
    decisions = {}
    reads = {}
    for row in proof.lines(path):
        key = row["id"], row["clip"]
        require(
            set(row) == frozen.ROW | native.CLIP | {"paired_source"}
            and same(row["paired_source"], {"method": method, **source})
            and key[0] in events
            and key not in reads
            and type(row["kind"]) is int
            and row["kind"] in (1, 5)
            and type(row["start"]) is int
            and row["start"] % bank.FRAME == 0
            and type(row["solo"]) is type(row["leading_speech_cut"]) is bool
            and all(
                type(row[k]) in (float, int) and 0 <= row[k] <= 1
                for k in ("score", "rms")
            )
            and type(row["shadow"]) is str
            and type(row["shadow_ms"]) is int
            and row["command_tail"] in measure.TAIL_STATES,
            "wrong_publication",
        )
        read = {k: row[k] for k in frozen.ROW}
        frozen.validate(read)
        reads[key] = read
        decisions[key] = row
        events[key[0]]["clips"].append({k: row[k] for k in native.CLIP})
    require(same(len(reads), source["slots"]), "lost_publications")
    exp.verify_crops(root, manifest, events, reads)
    measure.command_tail(events, decisions, None)
    for event in events.values():
        # flow_pairs_score needs a closed publication set for its geometry
        # function. These derived counts are never reported as detector data.
        n = len(event["clips"])
        event.update(dict.fromkeys(native.COUNTERS, 0), detected=n, selected=n)
    return events, decisions


def historical(root, run, zones, methods):
    cases, profiles, receipts = [], {}, {}
    for profile, suggestion in prior.PROFILES.items():
        results = {}
        for name, (events, decisions) in methods.items():
            rows = proof.receipts(
                root / f"{name}.{profile}.receipts.jsonl",
                decisions,
                run["artifacts"][f"{name}.decisions.jsonl"],
                suggestion,
            )
            measure.command_tail(events, decisions, rows)
            results[name] = rows
        receipts[profile] = results
        rows = [prior.case(z, profile, methods, results) for z in zones.values()]
        cases.extend(rows)
        profiles[profile] = dict(
            overall=score.report(rows),
            by_gap={
                str(g): score.report([r for r in rows if r["gap_frames"] == g])
                for g in bank.GAPS
            },
        )
    require(
        same(cases, list(proof.lines(root / "cases.jsonl")))
        and same(profiles, run["profiles"]),
        "changed_historical_result",
    )
    return receipts


def load(args, work):
    require(args.paired[1] == PAIRED and args.bank[1] == BANK, "unregistered_input")
    old, root = Path(args.paired[0]), Path(args.bank[0])
    pins = {
        old / "run.json": PAIRED,
        root / "run.json": BANK,
        root / "manifest.jsonl": pairs.MANIFEST,
        root / "zones.jsonl": pairs.ZONES,
    }
    native.check_pins(pins)
    run = frozen.read_object(old / "run.json")
    verify_prior(run)
    frozen.merge_pins(
        pins, ((old / name, sha) for name, sha in run["artifacts"].items())
    )
    manifest, zones = grid(root, pins)
    methods = {}
    for name in native.METHODS:
        path = old / f"{name}.decisions.jsonl"
        target = work / path.name
        with target.open("xb") as out:
            out.write(path.read_bytes())
        require(exp.digest(target) == pins[path], "changed_decisions")
        methods[name] = inputs(
            target, name, run["protocol"]["methods"][name], root, manifest
        )
    receipts = historical(old, run, zones, methods)
    native.check_pins(pins)
    return zones, methods, receipts, pins, run
