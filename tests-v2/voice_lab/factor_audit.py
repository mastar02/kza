"""FA1. Audit factorial runs against the untouched SI1 reads. CPU only."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

import experiment as exp
import factor_reads as fr
import factor_score as scorer
import measure
import solo_literal as si
from experiment import Invalid, require
from solo_island import encoded

ORIGIN = "ca7ca1e4e11c9df384a753e140f5598680953cf2"
FILES = ("factor_score.py", "factor_audit.py", "FACTOR_SCORE.md")


def parity(rows, grid):
    raw = changed = total = 0
    for key, clips in grid.items():
        for index, item in enumerate(clips):
            original = rows[key, index]["reads"][0]["text"]
            observed = item["000"]["text"]
            total += 1
            raw += original != observed
            changed += measure.words(original) != measure.words(observed)
    require(len(rows) == total, "fa1_reference_count")
    return dict(n=total, raw_different=raw, normalized_different=changed)


def costs(meta):
    cost = meta["cost"]
    times = [t for group in meta["timings"].values() for t in group]
    samples = cost["gpu_samples"]
    memory = [v for v in cost["process_gpu_mib"] if v is not None]
    return dict(
        cells={
            k: {
                stage: measure.percentiles([t[k][stage] for t in times])
                for stage in ("wall_ms", "cpu_ms", "worker_ms")
            }
            for k in fr.CELLS
        },
        calls=cost["calls"],
        elapsed_s=round(cost["elapsed_ms"] / 1000, 3),
        cpu_s=round(cost["cpu_ms"] / 1000, 3),
        peak_rss_kib=cost["peak_rss_kib"],
        checks=len(samples),
        memory_samples=len(memory),
        sampled_process_mib=max(memory, default=None),
        min_free_mib=min(s[0] for s in samples),
        max_temperature_c=max(s[1] for s in samples),
    )


def evaluate(root, folder, reference, pins):
    source, prior = si.bound_report(reference / "report.json")
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and reference.parent == root
        and reference.name.startswith("si1-")
        and reference.resolve() == reference
        and reference.is_dir()
        and len(pins) == len(fr.SPLITS)
        and len(set(pins)) == len(pins)
        and all(re.fullmatch("[a-f0-9]{64}", s) for s in pins),
        "fa1_audit",
    )
    audits = {}
    for split, pin in zip(fr.SPLITS, pins, strict=True):
        cases, grid, meta = fr.load(root, folder, split, pin)
        linked, _, _, rows = si.restore(root, reference, split, prior["groups"][split])
        require(
            meta["source"]["git"] == ORIGIN
            and linked == cases
            and list(linked) == list(cases)
            and list(grid) == list(cases)
            and meta["inputs"]["segments_sha256"]
            == prior["groups"][split]["pins"]["segments.jsonl"],
            "fa1_link",
        )
        match = parity(rows, grid)
        scores = scorer.summarize(cases, grid)
        require(
            scores["coverage"]["all"]["cuts"] == match["n"] == fr.COUNTS[split][1]
            and scores["split"] == split,
            "fa1_denominators",
        )
        audits[split] = dict(
            input_sha256=pin, baseline=match, performance=costs(meta), scores=scores
        )
        print("checked", split, match["n"], flush=True)
    require(
        si.bound_report(reference / "report.json")[0] == source
        and all(
            exp.digest(folder / (split + ".json")) == a["input_sha256"]
            for split, a in audits.items()
        ),
        "fa1_input_drift",
    )
    return dict(
        schema="fa1-audit-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        producer=ORIGIN,
        protocol=fr.PROTOCOL,
        reference=si.REPORT,
        evaluator={k: exp.digest(exp.LAB / k) for k in FILES},
        baseline_drift=any(a["baseline"]["raw_different"] for a in audits.values()),
        groups=audits,
    )


def publish(path, data):
    # Exclusive commit on the same volume, the completed report survives interruption.
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)


def run(root, folder, reference, pins, out, expected):
    require(
        root == exp.outside(root)
        and root.is_dir()
        and out == exp.outside(out)
        and out.parent == root
        and re.fullmatch("fa1-[a-z0-9-]+[.]json", out.name),
        "fa1_destination",
    )
    if expected is None:
        require(not out.exists(), "fa1_exists")
    else:
        require(
            out.is_file()
            and out.stat().st_nlink == 1
            and out.stat().st_size <= 16 * 1024 * 1024
            and exp.digest(out) == expected,
            "fa1_evidence",
        )
    data = encoded(evaluate(root, folder, reference, pins))
    pin = hashlib.sha256(data).hexdigest()
    if expected is None:
        publish(out, data)
    else:
        require(pin == expected, "fa1_replay")
    require(
        out.resolve() == out and out.stat().st_nlink == 1 and exp.digest(out) == pin,
        "fa1_changed",
    )
    print(pin)


def main(argv=None):
    os.umask(0o077)
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("pins", nargs=3)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        run(a.root, a.folder, a.reference, a.pins, a.out, a.verify)
    except Invalid as exc:
        code = exc.args[0] if len(exc.args) == 1 else None
        print(
            code
            if type(code) is str and re.fullmatch("fa1_[a-z0-9_]{1,48}", code)
            else "invalid evidence"
        )
        return 2
    except Exception:
        print("comparison failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
