"""FA1. Audit factorial runs against the untouched SI1 reads. CPU only."""

from __future__ import annotations

import hashlib
import os
import re
import sys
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
# source.git identifies the checkout running the audit. ORIGIN stays pinned
# to the earlier reader campaign. Bind the scoring and validation sources
# themselves as well as the runners already authenticated by SI1 and FA1-R.
FILES = (
    "FACTOR_SCORE.md",
    "factor_audit.py",
    "factor_score.py",
    "factor_reads.py",
    "experiment.py",
    "measure.py",
    "corpus.py",
    "recognize.py",
    "nbest.py",
    "phase_repeat_inputs.py",
    "spanish_inputs.py",
    "solo_island.py",
    "solo_island_inputs.py",
    "solo_island_score.py",
    "solo_literal.py",
    "solo_literal_score.py",
    "speech_islands_stream.py",
    "sherpa_score.py",
    "light_losses_score.py",
    "word_context_score.py",
    "third_vote_report.py",
    "rate_views.py",
)


def _evaluator():
    # Do not label code imported from another checkout with local file hashes.
    files = {}
    for name in FILES:
        path = exp.LAB / name
        if path.suffix == ".py":
            actual = (
                __file__
                if name == "factor_audit.py"
                else getattr(sys.modules.get(path.stem), "__file__", None)
            )
            require(actual and Path(actual).resolve() == path, "fa1_evaluator_path")
        files[name] = exp.digest(path)
    return files


def _recheck(folder, reference, report):
    require(
        si.bound_report(reference / "report.json")[0] == report["source"]
        and all(
            exp.digest(folder / (split + ".json")) == result["input_sha256"]
            for split, result in report["groups"].items()
        ),
        "fa1_input_drift",
    )
    require(_evaluator() == report["evaluator"], "fa1_evaluator_drift")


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
    source, prior = si.bound_report(reference / "report.json")
    evaluator = _evaluator()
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
    report = dict(
        schema="fa1-audit-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=source,
        producer=ORIGIN,
        protocol=fr.PROTOCOL,
        reference=si.REPORT,
        evaluator=evaluator,
        baseline_drift=any(a["baseline"]["raw_different"] for a in audits.values()),
        groups=audits,
    )
    _recheck(folder, reference, report)
    return report


def _verify_file(path, pin):
    require(
        path.resolve() == path
        and path.is_file()
        and path.stat().st_nlink == 1
        and exp.digest(path) == pin,
        "fa1_changed",
    )


def publish(path, data, *, check=None):
    # Validate the synced temporary file and repeat the input checks before
    # the exclusive link. Never remove a concurrent publisher's file.
    pin = hashlib.sha256(data).hexdigest()
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    linked = False
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".fa1-audit-") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            staged = os.fstat(f.fileno())
            if check is not None:
                check()
            _verify_file(Path(f.name), pin)
            os.link(f.name, path)
            linked = True
        _verify_file(path, pin)
        os.fsync(directory)
    except BaseException:
        if linked and os.path.samestat(staged, path.lstat()):
            path.unlink()
            os.fsync(directory)
        raise
    finally:
        os.close(directory)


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
    report = evaluate(root, folder, reference, pins)
    data = encoded(report)
    pin = hashlib.sha256(data).hexdigest()
    if expected is None:
        publish(out, data, check=lambda: _recheck(folder, reference, report))
    else:
        require(pin == expected, "fa1_replay")
        _verify_file(out, pin)
    print(pin)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("pins", nargs=3)
    p.add_argument("out", type=Path)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    previous = os.umask(0o077)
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
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
