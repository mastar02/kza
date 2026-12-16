"""BA3-R. Test an IPA check against certified extra cuts only, never issue commands."""

import hashlib
import json
import math
import re
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import bridge_admission as ba
import bridge_front as front
import ctc_crops as ipa
import experiment as exp
import p12_increment_inputs as source
from experiment import require
from hybrid_run import encode, sha

METHODS = ("all", "base", "selected")


def decisions(evidence):
    values = (evidence.base, evidence.anchored, evidence.rival, *evidence.coda)
    require(
        type(evidence.coda) in (list, tuple)
        and len(evidence.coda) == len(ipa.GAPS)
        and all(
            type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1.00001
            for v in values
        )
        and sorted(evidence.coda) == list(evidence.coda)
        and evidence.coda[-1] <= evidence.anchored + 1e-9
        and evidence.anchored <= evidence.base + 1e-9,
        "invalid_posterior",
    )
    return dict(
        all=True,
        base=bool(ipa.baseline(evidence)),
        selected=bool(source.RULE(evidence)),
    )


def pass_once(samples, paths, reverse):
    result = {}
    before = time.perf_counter()
    engine = ipa.Engine(paths, 2, result)
    result["load_ms"] = (time.perf_counter() - before) * 1000
    decisions(engine(samples[0].pcm))
    batch = ipa.Batch(engine)
    readings = {}
    for sample in reversed(samples) if reverse else samples:
        evidence = batch.score(sample.pcm)
        readings[sample.key] = dict(
            kept=decisions(evidence), score=asdict(evidence), pcm=sha(sample.pcm)
        )
    result["timing"] = batch.report()
    result["readings"] = readings
    result["reverse"] = reverse
    return result


def contrast(samples, forward, backward):
    require(
        samples
        and forward["reverse"] is False
        and backward["reverse"] is True
        and forward["runtime"] == backward["runtime"]
        and forward["runtime"]["provider"] == "CPUExecutionProvider"
        and forward["runtime"]["threads"] == 2,
        "environment",
    )
    a, b = forward["readings"], backward["readings"]
    require(
        len(samples) == len(a) == len(b)
        and set(a) == set(b) == {x.key for x in samples},
        "sample_count",
    )
    changes = {"scores": [], "decisions": []}
    for x in samples:
        key = x.key
        for row in (a[key], b[key]):
            require(
                row["pcm"] == sha(x.pcm)
                and encode(row["kept"])
                == encode(decisions(ipa.Evidence(**row["score"]))),
                "decision",
            )
        if encode(a[key]["score"]) != encode(b[key]["score"]):
            changes["scores"].append(key)
        if a[key]["kept"] != b[key]["kept"]:
            changes["decisions"].append(key)
    for run in (forward, backward):
        t = run["timing"]
        seq = hashlib.sha256()
        for x in reversed(samples) if run["reverse"] else samples:
            seq.update(len(x.pcm).to_bytes(8, "little"))
            seq.update(x.pcm)
        require(
            t["pcm16_sequence_sha256"] == seq.hexdigest()
            and t["audio_ms"] == sum(len(x.pcm) for x in samples) / 32
            and type(run["load_ms"]) in (int, float)
            and math.isfinite(run["load_ms"])
            and run["load_ms"] >= 0,
            "order",
        )
        for field in ("inference_ms", "cpu_ms"):
            require(
                type(t[field]["n"]) is int
                and t[field]["n"] == len(samples)
                and all(
                    type(t[field][k]) in (int, float)
                    and math.isfinite(t[field][k])
                    and t[field][k] >= 0
                    for k in ("p50", "p95", "p99")
                )
                and t[field]["p50"] <= t[field]["p95"] <= t[field]["p99"],
                "timings",
            )
    return changes


def project(rows, proof, readings, method, profile):
    require(method in METHODS and profile in ba.PROFILES, "method")
    masked = {
        k: dict(
            item, measurement=dict(keep=["all"] if readings[k]["kept"][method] else [])
        )
        for k, item in proof.items()
    }
    group = front.score(rows, masked, "all", profile)
    group["requests"] = sum(r["cohort"] != "control" for r in rows)
    off = [r for r in rows if r["local_off"]]
    group["off_here"] = dict(
        n=len(off),
        baseline=sum(r["profiles"][profile]["current"]["correct"] for r in off),
        gained=[r["id"] for r in off if r["id"] in group["gained"]],
        lost=[r["id"] for r in off if r["id"] in group["lost_vs_all"]],
    )
    group["named_controls"] = group["new_controls"] - group["without_name"]
    return group


def matrix(rows, proof, readings, changes):
    result = {}
    for method in METHODS:
        groups = {
            s: {p: project(rows[s], proof[s], readings, method, p) for p in ba.PROFILES}
            for s in ba.GRID
        }
        blockers = front.assess(groups)
        if changes["decisions"] or changes["scores"]:
            blockers.append("non_repeatable")
        result[method] = dict(by_split=groups, blockers=blockers)
    return result


def run(root, label, verify=None):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch("ba3r-[a-z0-9]{1,16}", label),
        "destination",
    )
    path = root / (label + ".json")
    require(
        not path.is_symlink()
        and (
            not path.exists()
            if verify is None
            else re.fullmatch("[0-9a-f]{64}", verify)
            and path.is_file()
            and exp.digest(path) == verify
        ),
        "file",
    )
    provenance = source.provenance()
    paths, rows, proof, samples = source.load(root)
    if verify is None:
        passes = [pass_once(samples, paths, direction) for direction in (False, True)]
        memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, Darwin bytes. Keep the v1 field in whole KiB.
        if sys.platform == "darwin" and type(memory) is int:
            memory = (memory + 1023) // 1024
    else:
        old = json.loads(
            source.read(root, path.name, verify), object_pairs_hook=source.unique
        )
        passes = old["passes"]
        memory = old["peak_rss_kib_linux"]
    require(type(memory) is int and memory > 0 and len(passes) == 2, "runtime")
    changes = contrast(samples, *passes)
    decisions = matrix(rows, proof, passes[0]["readings"], changes)
    report = encode(
        dict(
            schema="nexa-p12-increment-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            projected=True,
            source=provenance,
            passes=passes,
            changes=changes,
            methods=decisions,
            peak_rss_kib_linux=memory,
        )
    )
    # The two captured windows are still the original WAV bytes and slot order.
    require(
        source.load(root) == (paths, rows, proof, samples)
        and provenance == source.provenance(),
        "changed",
    )
    if verify is None:
        front._publish(path, report)
    require(
        path.read_bytes() == report and (verify is None or sha(report) == verify),
        "mismatch",
    )
    return sha(report)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    try:
        a = parser.parse_args(argv)
        print(run(a.root, a.label, a.verify))
        return 0
    except (exp.Invalid, OSError, ValueError):
        print("BA3-R rejected")
        return 2
    except Exception as exc:
        print("BA3-R unavailable", type(exc).__name__)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
