"""Freeze the recipe, re-score saved decisions and guard the evaluation order."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import experiment as exp
import initial_ctc as ctc
import recognize
import wake_contrast as lab
import wake_contrast_fit as fit
import wake_contrast_v2 as v2
import wake_nonlinear_export as export
import wake_nonlinear_fit as net
from corpus import FRAME, digest
from experiment import require

SCHEMA = "nexa-wake-nonlinear-v1"
PROTOCOL = "98105f15e7118ed25f4d474e3b997e4b8f8c2ec77af332442b27c5fe5be7f695"
SHARED = "b22820feffa642613a6e498176814b833790e4b269ba14173b68760a8442a003"
FILES = (
    "wake_nonlinear.py",
    "wake_nonlinear_fit.py",
    "wake_nonlinear_export.py",
    "wake_nonlinear_seal.py",
    "WAKE_NONLINEAR.md",
)
BANKS = {
    **ctc.BANKS,
    "holdout": "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
}
CONTROLS = "38983081721c13b084cd6492dda8d7ff9251b50d0e3e135aae32be53bafc922c"
HISTORY = {
    "v1": "f5bd4950e1f20c75cbe9136d53ba2514df3967f1999f8ba54d4a4d02e33217a6",
    "v2": "a3f2ed2a5b0140507b2413b82fcc2cde7c58e5d16a3cdba3ef08bfa24db2d4a3",
}


def source():
    src = v2.source()
    originals = json.dumps(src["contrast"], sort_keys=True).encode()
    md = (exp.LAB / "WAKE_NONLINEAR.md").read_bytes()
    protocol = md.partition("\n## Reproducción\n".encode())[0]
    require(
        hashlib.sha256(originals).hexdigest() == SHARED
        and hashlib.sha256(protocol).hexdigest() == PROTOCOL,
        "frozen_sources_changed",
    )
    src["contrast"].update({name: digest(exp.LAB / name) for name in FILES})
    return src


def recipe():
    return {
        **net.recipe(),
        "protocol_sha256": PROTOCOL,
        "onnx_tolerance": export.TOLERANCE,
        "permitted_crossing_changes": 0,
        "order": list(lab.SPLITS),
        "banks": BANKS,
        "controls": CONTROLS,
        "historical_runs": HISTORY,
    }


def document(pair):
    path, pin = Path(pair[0]), pair[1]
    require(path.name == "run.json" and not path.is_symlink(), "invalid_reference")
    path = exp.outside(path)
    require(digest(path) == pin, "reference_sha256")
    data = exp.read_json(path)
    require(
        data["stage"] == "done"
        and data["scope"] == "synthetic_acoustics_only"
        and data["production_authorized_by_report"] is False
        and digest(path) == pin,
        "invalid_evidence",
    )
    return path, data


def pinned(pair, operation, run, diagnostic=False):
    path, data = document(pair)
    require(
        data["schema"] == SCHEMA
        and data["operation"] == operation
        and (
            (data["state"] == "complete" and data["blockers"] == [])
            or (diagnostic and data["state"] == "blocked" and data["blockers"])
        )
        and data["source"]["contrast"] == run["source"]["contrast"]
        and data["recipe"] == run["recipe"]
        and all(data["runtime"][k] == v for k, v in run["runtime"].items()),
        "unqualified_reference",
    )
    return path, data


def calibration_roles():
    # v2.cutoff uses only voice and role. Rebuild the ordered Piper grid
    # without loading the synthesizer, onset labels, embeddings or models.
    return [
        SimpleNamespace(voice=voice, role=item.role)
        for voice in range(len(fit.VOICES))
        for item in fit.inventory()
        for _ in fit.PROFILES
    ]


def verify_cut(info):
    peaks = info["held_out_peaks"]
    require(
        len(peaks) == export.TRACKS
        and hashlib.sha256(struct.pack(f"<{export.TRACKS}d", *peaks)).hexdigest()
        == info["held_out_peaks_sha256"],
        "changed_peaks",
    )
    cut, expected = v2.cutoff(calibration_roles(), peaks)
    require(
        len(info["folds"]) == len(expected["folds"])
        and info["median_root"] == expected["median_root"]
        and info["held_out_logit_cut"] == cut
        and info["intercept_shift"] == math.log(fit.GATE / (1 - fit.GATE)) - cut
        and info["final"]["voices"] == [0, 1, 2]
        and info["final"]["training_tracks"] == export.TRACKS,
        "changed_calibration",
    )
    for saved, ref in zip(info["folds"], expected["folds"], strict=True):
        require(
            all(saved[k] == value for k, value in ref.items())
            and saved["fit"]["voices"] == [v for v in range(3) if v != ref["held_out"]]
            and saved["fit"]["training_tracks"] == 2 * export.TRACKS // 3,
            "changed_fold",
        )


def candidate(pair, run):
    index, data = pinned(pair, "fit", run)
    check = data["check"]
    require(
        data["inputs"] == {**lab.FRONT, **v2.controls.voice_hashes()}
        and data["fit"]["calibration_tracks"] == export.TRACKS
        and check["windows"] == export.WINDOWS
        and 0 <= check["max_abs_error"] <= export.TOLERANCE
        and check["crossing_changes"] == 0
        and all(
            re.fullmatch("[0-9a-f]{64}", pin)
            for pin in (
                data["training_vectors_sha256"],
                data["training_pcm_sha256"],
                data["fit"]["held_out_peaks_sha256"],
                check["scores_sha256"],
            )
        ),
        "invalid_training_proof",
    )
    verify_cut(data["fit"])
    head = index.with_name(export.HEAD)
    pin = data["artifacts"][export.HEAD]
    require(
        data["artifacts"] == {**lab.FRONT, export.HEAD: pin}
        and all(
            not index.with_name(name).is_symlink()
            and digest(index.with_name(name)) == sha
            for name, sha in data["artifacts"].items()
        ),
        "candidate_changed",
    )
    run.update(fit_sha256=pair[1], head_sha256=pin)
    return head


def valid_score(item, frames):
    first, peak, at = item["first"], item["peak"], item["peak_frame"]
    return (
        math.isfinite(peak)
        and 0 <= peak <= 1
        and type(at) is int
        and fit.WINDOW <= at <= frames
        and (
            (first is None and peak < lab.GATE_F32)
            or (
                type(first) is int
                and fit.WINDOW <= first <= at
                and peak >= lab.GATE_F32
            )
        )
    )


def replay(data, split, cases):
    """Recompute both blocked and passing reports against the pinned manifest."""
    require(
        data["bank"]
        == {"split": split, "cases": len(cases), "manifest_sha256": BANKS[split]}
        and data["inputs"] == {**lab.FRONT, lab.REFERENCE: lab.P12}
        and cases.keys() == data["cases"].keys(),
        "comparison_inputs",
    )
    rows = {key: data["cases"][key] for key in cases}
    for key, case in cases.items():
        row = rows[key]
        require(
            row["sha256"] == case["sha256"]
            and all(
                valid_score(row[label], case["samples"] // FRAME)
                for label in ("reference", "candidate")
            ),
            "comparison_row",
        )
    metrics = lab.metrics(cases, rows)
    blockers = lab.blockers(split, metrics)
    require(
        metrics == data["metrics"]
        and blockers == data["blockers"]
        and data["state"] == ("blocked" if blockers else "complete"),
        "comparison_mismatch",
    )
    return rows


def read_labels(path, split):
    require(not path.is_symlink() and digest(path) == BANKS[split], "manifest_changed")
    cases = recognize.indexed(path)
    require(
        all(row["split"] == split for row in cases.values())
        and digest(path) == BANKS[split],
        "manifest_mismatch",
    )
    return cases


def previous(pair, split, run, diagnostic=False):
    index, data = pinned(pair, "compare", run, diagnostic)
    require(
        data["bank"]["split"] == split
        and data["fit_sha256"] == run["fit_sha256"]
        and data["head_sha256"] == run["head_sha256"]
        and (split != "guard" or data["qualified_sha256"] == run["qualified_sha256"]),
        "qualification_mismatch",
    )
    cases = read_labels(index.with_name("manifest.jsonl"), split)
    rows = replay(data, split, cases)
    require(digest(index) == pair[1], "changed_qualification")
    return cases, rows


def qualify(args, split, run):
    require(
        split in (*lab.SPLITS, "controls")
        and bool(args.qualified) == (split in ("guard", "holdout"))
        and bool(args.guard) == (split == "holdout"),
        "qualification_required",
    )
    head = candidate(args.fit, run)
    if args.qualified:
        previous(args.qualified, "tune", run)
        run["qualified_sha256"] = args.qualified[1]
    if args.guard:
        previous(args.guard, "guard", run)
        run["guard_sha256"] = args.guard[1]
    return head


def improved(metrics):
    requests = metrics["requests"]
    unnamed = metrics["unnamed"]
    timing = metrics["timing"]
    hits = requests["candidate"]["hits"] - requests["reference"]["hits"]
    removed = unnamed["reference"]["hits"] - unnamed["candidate"]["hits"]
    return (
        hits >= 0
        and removed >= 0
        and hits + removed > 0
        and timing["candidate"]["premature"] <= timing["reference"]["premature"]
    )


def history(args, run):
    """Post-hoc diagnostics only. Never accepted as a qualifying comparison."""
    candidate(args.fit, run)
    cases, selected = previous(args.tune, "tune", run, diagnostic=True)
    reports = {"P12": lab.metrics(cases, selected)}
    for name, schema in (("v1", lab.SCHEMA), ("v2", v2.SCHEMA)):
        _, prior = document((getattr(args, name), HISTORY[name]))
        require(
            prior["schema"] == schema and prior["operation"] == "compare",
            "wrong_reference",
        )
        rows = replay(prior, "tune", cases)
        require(
            all(selected[k]["reference"] == rows[k]["reference"] for k in cases),
            "historical_p12_drift",
        )
        reports[name] = lab.metrics(
            cases,
            {
                k: {
                    "reference": rows[k]["candidate"],
                    "candidate": selected[k]["candidate"],
                }
                for k in cases
            },
        )
    run.update(
        diagnostic_only=True,
        candidate_tune_sha256=args.tune[1],
        candidate_blockers=lab.blockers("tune", reports["P12"]),
        comparisons=reports,
        improved={k: improved(metrics) for k, metrics in reports.items()},
    )
    require(
        previous(args.tune, "tune", run, diagnostic=True) == (cases, selected)
        and all(digest(Path(getattr(args, k))) == pin for k, pin in HISTORY.items()),
        "changed_comparison",
    )
    candidate(args.fit, run)
