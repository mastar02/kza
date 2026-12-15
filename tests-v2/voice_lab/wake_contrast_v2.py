"""Contraste v2 con calibración por hablante, controles y bloqueos fijos."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import signal
import sys
import time
import wave
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from statistics import median

import experiment as exp
import initial_ctc as ctc
import measure
import name_controls as controls
import wake_contrast as lab
import wake_contrast_fit as fit
import wake_training
from corpus import FRAME, digest
from experiment import Invalid, require

SCHEMA = "nexa-wake-contrast-v2"
HEAD = "wake-contrast-v2.onnx"
COST = 2.0
BUFFER = 0.002
LEAD, TAIL = 30, 10
ROLES = ("initial", "rival", "isolated", "ambient", "mention")
V1 = {
    "wake_contrast.py": "33f72645c597ef44605469497d01443775a36ecd51b5f8cee981acc69cc6bd56",
    "wake_contrast_fit.py": "23e87ee90edccf4af05815694484c29a1630f7a377424ab9c6d0f45d43241a08",
}


def source():
    src = lab.source()
    require(all(src["contrast"][k] == sha for k, sha in V1.items()), "v1_changed")
    for name in ("wake_contrast_v2.py", "WAKE_CONTRAST_V2.md", "initial_ctc.py"):
        src["contrast"][name] = digest(exp.LAB / name)
    return src


def recipe():
    return {
        **fit.recipe(),
        "peak_selector": "nearest_three_valid",
        "calibration": {
            "loss": "class_balanced_logistic",
            "negative_cost": COST,
            "aggregation": "median_voice_root",
            "logit_floor": 0,
            "max_ambient_per_voice": 1,
            "ambient_logit_margin": BUFFER,
        },
        "control_padding_frames": [LEAD, TAIL],
    }


def refine(track, scores):
    """Give v1's argmax sampler a center mask, never synthetic classifier scores."""
    if track.role != "initial":
        return scores
    valid = [step for step, positive, _ in fit.examples(track) if positive]
    best = max(valid, key=scores.__getitem__)
    center = min(max(best, valid[1]), valid[-2])
    mask = [step == center for step in range(len(scores))]
    selected = [step for step, positive, _ in fit.examples(track, mask) if positive]
    require(
        len(selected) == 3 and best in selected and set(selected) <= set(valid),
        "invalid_refinement",
    )
    return mask


def estimate(vectors, tracks):
    """Fit both passes from scratch, including scaling and hard negative mining."""
    view = fit.windows(vectors)
    coarse, first = fit.logistic(view, tracks, None)
    scores = fit.predict(view, coarse)
    selectors = [refine(t, row) for t, row in zip(tracks, scores, strict=True)]
    refined, second = fit.logistic(view, tracks, selectors)
    return tuple((a + b) / 2 for a, b in zip(coarse, refined, strict=True)), [
        first,
        second,
    ]


def balanced_cut(positive, negative):
    """Solve the stationary point of the preregistered convex loss."""
    require(len(positive) and len(negative), "empty_calibration_class")
    values = [float(x) for group in (positive, negative) for x in group]
    require(all(math.isfinite(x) for x in values), "nonfinite_peak")

    def sigmoid(z):
        exp_neg_abs = math.exp(-abs(z))
        return (1 if z >= 0 else exp_neg_abs) / (1 + exp_neg_abs)

    lo, hi = min(values) - 2, max(values) + 2
    for _ in range(64):
        cut = (lo + hi) / 2
        misses = math.fsum(sigmoid(cut - x) for x in positive) / len(positive)
        false = math.fsum(sigmoid(x - cut) for x in negative) / len(negative)
        if misses < COST * false:
            lo = cut
        else:
            hi = cut
    return (lo + hi) / 2


def cutoff(tracks, peaks):
    """Only per-utterance peaks from held-out speakers are eligible."""
    require(
        len(tracks) == len(peaks) and all(t.role in ROLES for t in tracks),
        "bad_calibration",
    )
    by_voice = []
    for _, test in fit.folds(tracks):
        groups = {
            role: [float(peaks[i]) for i in test if tracks[i].role == role]
            for role in ROLES
        }
        require(
            all(groups.values()) and len(groups["ambient"]) >= 2, "missing_controls"
        )
        negatives = [x for role in ROLES if role != "initial" for x in groups[role]]
        root = balanced_cut(groups["initial"], negatives)
        floor = sorted(groups["ambient"])[-2] + BUFFER
        by_voice.append(
            {"held_out": tracks[test[0]].voice, "root": root, "ambient_floor": floor}
        )
    center = median(v["root"] for v in by_voice)
    cut = max(0.0, center, *(v["ambient_floor"] for v in by_voice))
    for item in by_voice:
        rates = {}
        for role in ROLES:
            values = [
                float(peak)
                for row, peak in zip(tracks, peaks, strict=True)
                if row.voice == item["held_out"] and row.role == role
            ]
            rates[role] = measure.rate(sum(x >= cut for x in values), len(values))
        require(rates["ambient"]["hits"] <= 1, "ambient_budget")
        item["calibration_crossings"] = rates
    return cut, {"median_root": center, "folds": by_voice, "held_out_logit_cut": cut}


def check_tracks(tracks):
    expected = [
        (voice, i, item.role, profile)
        for voice in range(len(fit.VOICES))
        for i, item in enumerate(fit.inventory())
        for profile in fit.PROFILES
    ]
    require(
        [(t.voice, t.item, t.role, t.profile) for t in tracks] == expected,
        "incomplete_training_grid",
    )


def calibrate(vectors, tracks):
    import numpy as np

    check_tracks(tracks)
    require(len(vectors) == len(tracks), "misaligned_tracks")
    peaks = np.full(len(tracks), np.nan)
    fits = {}
    for train, test in fit.folds(tracks):
        voice = tracks[test[0]].voice
        require(
            sorted(train + test) == list(range(len(tracks)))
            and all(tracks[i].voice != voice for i in train)
            and all(tracks[i].voice == voice for i in test)
            and voice not in fits,
            "speaker_leakage",
        )
        head, passes = estimate(vectors[train], [tracks[i] for i in train])
        peaks[test] = fit.predict(fit.windows(vectors[test]), head).max(axis=1)
        fits[voice] = {"passes": passes, "training_tracks": len(train)}
    require(np.isfinite(peaks).all(), "incomplete_calibration")
    cut, report = cutoff(tracks, peaks)
    for item in report["folds"]:
        item.update(fits[item["held_out"]])
    (weight, bias), final = estimate(vectors, tracks)
    shift = math.log(fit.GATE / (1 - fit.GATE)) - cut
    report.update(
        final_passes=final,
        intercept_shift=shift,
        calibration_tracks=len(peaks),
        held_out_peaks_sha256=hashlib.sha256(
            peaks.astype("<f8", copy=False)
        ).hexdigest(),
    )
    return (weight, bias + shift), report


def train(output, paths, run):
    run["stage"] = "synthesis"
    x, tracks, pcm_hash = fit.training_set(paths, lab.session, lab.Stream(paths))
    run.update(
        stage="calibration",
        training_pcm_sha256=pcm_hash,
        training_vectors_sha256=hashlib.sha256(x.astype("<f4", copy=False)).hexdigest(),
    )
    head, run["fit"] = calibrate(x, tracks)
    run["stage"] = "export"
    path = output / HEAD
    wake_training.export_head(*head, path, fit.WINDOW)
    run["check"] = lab.verify_export(path, x, head)
    for name in lab.FRONT:
        with (output / name).open("xb") as out:
            out.write(paths[name].read_bytes())
    run["artifacts"] = {**lab.FRONT, HEAD: digest(path)}


def pinned(pair, operation, run):
    index, pin = Path(pair[0]), pair[1]
    require(index.name == "run.json" and not index.is_symlink(), "invalid_reference")
    index = exp.outside(index)
    require(digest(index) == pin, "reference_sha256")
    data = exp.read_json(index)
    require(
        data["schema"] == SCHEMA
        and data["operation"] == operation
        and data["state"] == "complete"
        and data["stage"] == "done"
        and data["blockers"] == []
        and data["scope"] == "synthetic_acoustics_only"
        and data["production_authorized_by_report"] is False
        and data["recipe"] == run["recipe"]
        and data["source"]["contrast"] == run["source"]["contrast"]
        and all(data["runtime"][k] == v for k, v in run["runtime"].items())
        and digest(index) == pin,
        "unqualified_reference",
    )
    return index, data


def qualify(args, split, run):
    index, frozen = pinned(args.fit, "fit", run)
    candidate = index.with_name(HEAD)
    require(
        not candidate.is_symlink()
        and candidate.is_file()
        and frozen["artifacts"] == {**lab.FRONT, HEAD: digest(candidate)}
        and all(
            not index.with_name(name).is_symlink()
            and digest(index.with_name(name)) == pin
            for name, pin in lab.FRONT.items()
        ),
        "candidate_changed",
    )
    sha = frozen["artifacts"][HEAD]
    run.update(fit_sha256=args.fit[1], head_sha256=sha)
    require(
        (split in ("guard", "holdout")) == bool(args.qualified),
        "qualification_required",
    )
    if args.qualified:
        _, passed = pinned(args.qualified, "compare", run)
        require(
            passed["bank"]["split"] == "tune"
            and passed["bank"]["manifest_sha256"] == ctc.BANKS["tune"]
            and passed["fit_sha256"] == args.fit[1]
            and passed["head_sha256"] == sha
            and passed["inputs"] == run["inputs"]
            and not lab.blockers("tune", passed["metrics"]),
            "qualification_mismatch",
        )
        run["qualified_sha256"] = args.qualified[1]
    return candidate


class Pair:
    """Both scalar heads see the same embeddings in each trial."""

    def __init__(self, paths, candidate):
        self.frontend = lab.Stream(paths)
        self.heads = {
            "reference": lab.detector(paths[lab.REFERENCE]),
            "candidate": lab.detector(candidate),
        }
        self.times = {k: [] for k in self.heads}

    def __call__(self, raw, padded=False):
        import numpy as np

        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if padded:
            pcm = np.pad(pcm, (LEAD * FRAME, (-len(pcm)) % FRAME + TAIL * FRAME))
        vectors = self.frontend(pcm)
        if padded:
            # Keep the history needed to score frame 31 but skip all lead peaks.
            vectors = vectors[LEAD - fit.WINDOW + 1 :]
        result = {}
        odd = len(self.times["reference"]) % 2
        for label in reversed(self.heads) if odd else self.heads:
            start = time.perf_counter()
            outcome = lab.scan(vectors, self.heads[label])
            self.times[label].append(1000 * (time.perf_counter() - start))
            if padded:
                for key in ("first", "peak_frame"):
                    if outcome[key] is not None:
                        outcome[key] -= fit.WINDOW - 1
            result[label] = outcome
        return result


def evaluate_bank(pair, root, pin, run):
    require(
        not (root / "manifest.jsonl").is_symlink()
        and pin == ctc.BANKS.get(root.name, pin)
        and digest(root / "manifest.jsonl") == pin,
        "bank_sha256",
    )
    cases, info = exp.validate_bank(root)
    require(
        info["split"] == root.name and info["manifest_sha256"] == pin, "invalid_bank"
    )
    run.update(stage="evaluate", bank=info)
    rows = {}
    for key, case in cases.items():
        path = root / (key + ".wav")
        require(not path.is_symlink() and digest(path) == case["sha256"], "wav_changed")
        with wave.open(str(path), "rb") as wav:
            pcm = wav.readframes(case["samples"])
        require(len(pcm) == 2 * case["samples"], "short_input")
        rows[key] = {"sha256": case["sha256"], **pair(pcm)}
    report = lab.metrics(cases, rows)
    require(exp.validate_bank(root)[1] == info, "bank_changed")
    run.update(metrics=report, cases=rows, blockers=lab.blockers(root.name, report))


def evaluate_controls(pair, root, pin, run):
    """Keep true names, rivals, and missing prefixes separate, including byte twins."""
    hashes = controls.load_bank(root, pin)
    rows, evidence = [], {}
    for v, t, stem in controls.grid():
        data = controls.read_pack(root, hashes, v, t, stem)
        for key, group, view in controls.layout():
            result = pair(data[key], padded=True)
            if view == "removed":
                require(
                    result == evidence[stem + controls.POSITIVE],
                    "identical_suffix_drift",
                )
            evidence[stem + key] = result
            rows.append((group, view, result))
    require(
        set(evidence) == set(hashes)
        and controls.load_bank(root, pin) == hashes
        and all(digest(root / (k + ".wav")) == sha for k, sha in hashes.items()),
        "controls_changed",
    )
    summary = {}
    for label in pair.heads:

        def hit(result, label=label):
            return result[label]["first"] is not None

        rivals = [
            hit(result)
            for group, view, result in rows
            if group in controls.NAMES[1:] and view == "whole"
        ]
        summary[label] = {
            **controls.summarize(rows, hit),
            "whole_rivals": measure.rate(sum(rivals), len(rivals)),
        }
    run.update(
        control_manifest_sha256=pin,
        control_recipe=controls.recipe(),
        cases=evidence,
        metrics=summary,
        unique_wavs=len(set(hashes.values())),
        diagnostic_only=True,
    )


def compare(args, paths, run):
    path, pin = args.bank if args.operation == "compare" else args.controls
    require(not Path(path).is_symlink(), "invalid_path")
    root = exp.outside(Path(path))
    if args.operation == "compare":
        require(root.name in lab.SPLITS, "unknown_bank")
        split, evaluate = root.name, evaluate_bank
    else:
        require(root.name not in (*lab.SPLITS, "blind"), "invalid_control_path")
        split, evaluate = "controls", evaluate_controls
    run["stage"] = "qualification"
    candidate = qualify(args, split, run)
    run["stage"] = split
    pair = Pair(paths, candidate)
    evaluate(pair, root, pin, run)
    require(qualify(args, split, run) == candidate, "changed_head")
    run["head_only_ms_per_wav"] = {
        k: measure.percentiles(v) for k, v in pair.times.items()
    }


def execute(args, run):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    training = args.operation == "fit"
    packages = ["numpy", "onnxruntime"]
    if training:
        packages.extend(("scipy", "piper-tts", "scikit-learn", "onnx"))
    run.update(
        source=source(),
        recipe=recipe(),
        stage="assets",
        runtime={
            "python": platform.python_version(),
            "arch": platform.machine(),
            "os": platform.system(),
            "ort_threads": 1,
            "blas_threads": 2,
            **{p: version(p) for p in packages},
        },
    )
    assets = exp.outside(args.assets)
    paths, run["inputs"], snapshot = lab.fixed_inputs(assets, training)
    if training:
        train(args.output, paths, run)
    else:
        compare(args, paths, run)
    run["stage"] = "verify"
    require(
        exp.stamps(paths) == snapshot
        and source() == run["source"]
        and all(
            digest(args.output / k) == pin
            for k, pin in run.get("artifacts", {}).items()
        ),
        "changed_during_run",
    )
    run.update(stage="done", state="blocked" if run["blockers"] else "complete")


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="operation", required=True)
    for op in ("fit", "compare", "controls"):
        cmd = sub.add_parser(op, allow_abbrev=False)
        cmd.add_argument("assets", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.set_defaults(qualified=None)
        if op != "fit":
            cmd.add_argument(
                "--fit", nargs=2, required=True, metavar=("FIT_JSON", "SHA256")
            )
            cmd.add_argument(
                "--bank" if op == "compare" else "--controls",
                nargs=2,
                required=True,
                metavar=("FOLDER", "MANIFEST_SHA256"),
            )
        if op == "compare":
            cmd.add_argument("--qualified", nargs=2, metavar=("TUNE_JSON", "SHA256"))
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    old, env = os.umask(0o077), os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        started, cpu = time.perf_counter(), time.process_time()
        run = {
            "schema": SCHEMA,
            "operation": args.operation,
            "state": "error",
            "scope": "synthetic_acoustics_only",
            "blockers": [],
            "production_authorized_by_report": False,
            "started_utc": datetime.now(UTC).isoformat(),
            "stage": "environment",
        }
        try:
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(
                clean,
                OMP_NUM_THREADS="2",
                OMP_THREAD_LIMIT="2",
                OPENBLAS_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                BLIS_NUM_THREADS="2",
                NUMEXPR_NUM_THREADS="2",
                VECLIB_MAXIMUM_THREADS="2",
            )
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
            where = error.__traceback__
            while where:
                file = Path(where.tb_frame.f_code.co_filename).name
                if file in (*V1, "wake_contrast_v2.py"):
                    run["location"] = [file, where.tb_lineno]
                where = where.tb_next
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        run.update(
            finished_utc=datetime.now(UTC).isoformat(),
            elapsed_s=round(time.perf_counter() - started, 3),
            cpu_s=round(time.process_time() - cpu, 3),
            peak_rss_mib=round(
                rss / (1024**2 if platform.system() == "Darwin" else 1024), 2
            ),
        )
        with (args.output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, sort_keys=True, indent=2, allow_nan=False)
        print(run["state"], run["stage"], run.get("error", run["blockers"]))
        return {"complete": 0, "error": 2, "blocked": 3}[run["state"]]
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
