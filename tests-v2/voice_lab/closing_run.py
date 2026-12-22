"""WK300-R. Two synthetic-only stages. A vetoed ceiling never starts inference."""

from pathlib import Path
import os
import re
import sys

import numpy as np

import closing_inputs as evidence
import closing_ridge as ridge
import closing_score as scoring
import closing_vector as features
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as storage
import wake_address_front as front
import wake_complete_bank as bank
import wake_contrast as wake

TRAINING = "6018c77bf6b5ebd1d7d7810d17fd369db6dd7c25c770851d0430daeadf93770d"
PRODUCER = "98394d37392ca036613c2880a8180c1b54b17ed8"
PASSES = ("forward", "reverse")


def _digest(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "wk300_pin")


def _session(root):
    paths, pins, stamps = wake.fixed_inputs(root / "assets", False)
    vad = front.engine(root)
    return wake.Stream(paths), vad, pins, stamps


def _entries(stream, session, samples):
    rows, clock = [], {}
    for example, raw in samples:
        close, x = features.training(stream, session, raw)
        require(example.key not in clock, "wk300_training_duplicate")
        rows.append((example, x))
        clock[example.key] = (
            close,
            None if x is None else sha(x.astype("<f8").tobytes()),
        )
    model, report = ridge.fit(tuple(rows))
    report["clock_sha256"] = sha(encode(clock))
    report["closed"] = sum(close is not None for close, _ in clock.values())
    return model, report


def _scores(root, model, stream, rows):
    out, fingerprints = {}, {}
    for item in rows:
        require(item.key not in out, "wk300_position_duplicate")
        x = None
        close = item.window.close
        if close is not None:
            raw = evidence.pcm(root, item.split, item.key, item.digest)
            x = features.vector(stream, raw, close)
        require((x is None) == (close is None or close < 12), "wk300_availability")
        out[item.key] = None if x is None else ridge.score(model, x)
        fingerprints[item.key] = None if x is None else sha(x.astype("<f8").tobytes())
    return out, sha(encode(fingerprints))


def _controls(report):
    # The threshold is fixed by the original protocol. Missing observations
    # are reported as missing. An unobserved group never establishes safety.
    issues = []
    for group in ("calibration", "held"):
        if not report[group]["reject"]["scored"]:
            issues.append(group + "_no_negatives")
        if report[group]["reject"]["passed"]:
            issues.append(group + "_control")
        if not report[group]["positive"]["passed"]:
            issues.append(group + "_no_positives")
    return issues


def _compare(root, rows):
    require(
        all(
            os.environ.get(k) == "1"
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        )
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and (
            sys.platform != "darwin" or os.environ.get("VECLIB_MAXIMUM_THREADS") == "1"
        )
        and PASSES == scoring.PASSES == ("forward", "reverse"),
        "wk300_environment",
    )
    reports, vectors, scores, assets = {}, {}, {}, {}
    for order in PASSES:
        samples = bank.verified(root, TRAINING, PRODUCER)
        stream, vad, pins, stamps = _session(root)
        assets[order] = pins
        reverse = order == "reverse"
        model, fit = _entries(stream, vad, reversed(samples) if reverse else samples)
        reports[order] = fit
        sequence = rows[order]
        scores[order], vectors[order] = _scores(
            root, model, stream, reversed(sequence) if reverse else sequence
        )
        require(
            wake.fixed_inputs(root / "assets", False)[1:] == (pins, stamps)
            and exp.digest(root / "assets/models/vad/silero_vad.onnx") == front.hf.VAD,
            "wk300_model_changed",
        )
        require(
            bank.verified(root, TRAINING, PRODUCER) == samples, "wk300_training_changed"
        )
        del samples, stream, vad

    require(assets["forward"] == assets["reverse"], "wk300_model_pair")
    common = reports["forward"]
    # Do not apply a threshold to the other model if the two fits differ.
    require(encode(common) == encode(reports["reverse"]), "wk300_fit_drift")
    performance = scoring.report(rows, scores, common["threshold"])
    veto = _controls(common)
    if vectors["forward"] != vectors["reverse"]:
        veto.append("prefix_vectors")
    pins = {key: sha(encode(value)) for key, value in scores.items()}
    if pins["forward"] != pins["reverse"]:
        veto.append("score_encoding")
    # BA1, classifier calibration and the held voices have separate vetoes.
    # Publish one advance decision across all three.
    passed = performance.pop("advance")
    require(
        type(passed) is bool and passed == (not performance["veto"]), "wk300_assessment"
    )
    return dict(
        bank=TRAINING,
        training_producer=PRODUCER,
        frontend=assets["forward"],
        vad=front.hf.VAD,
        onnxruntime=front.ORT,
        numpy=np.__version__,
        fit=common,
        vectors=vectors,
        score_pins=pins,
        assessment=performance,
        veto=veto,
        next_synthetic_bank=not veto and passed,
    )


def _report(root, acquisition, ceiling):
    _digest(acquisition)
    if ceiling is not None:
        _digest(ceiling)
    rows, opportunity = evidence.verify(root, acquisition)
    require(
        opportunity["production_authorized_by_report"] is False
        and opportunity["synthetic_only"] is True
        and opportunity["physical_actions_measured"] is False
        and opportunity["independent_validation"] is False
        and opportunity["seal"] == acquisition
        and opportunity["plan"] == evidence.PLAN
        and type(opportunity["drift"]) is int
        and opportunity["drift"] >= 0,
        "wk300_status",
    )
    if ceiling is None:
        return encode(opportunity)
    require(
        sha(encode(opportunity)) == ceiling
        and opportunity["training_permitted"] is True
        and opportunity["drift"] == 0
        and all(
            opportunity["summaries"][p]["training_permitted"] is True
            and not opportunity["summaries"][p]["veto"]
            for p in PASSES
        ),
        "wk300_preflight",
    )
    result = _compare(root, rows)
    again, checked = evidence.verify(root, acquisition)
    require(
        again == rows and encode(checked) == encode(opportunity),
        "wk300_acquisition_changed",
    )
    return encode(
        dict(
            schema="nexa-wk300-shadow-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            source=opportunity["source"],
            plan=evidence.PLAN,
            ceiling=ceiling,
            seal=acquisition,
            result=result,
        )
    )


def run(root, label, acquisition, *, ceiling=None, verify=None):
    storage.private(root, folder=True)
    require(type(label) is str and re.fullmatch("[a-z0-9-]{1,36}", label), "wk300_name")
    output = root / ("wk300-" + label + ".json")
    if verify is not None:
        _digest(verify)
        previous = storage.locked(output, verify)
    else:
        require(not os.path.lexists(output), "wk300_exists")
    raw = _report(root, acquisition, ceiling)
    if verify is None:
        storage.publish(output, raw)
    else:
        require(raw == previous, "wk300_regression")
    require(storage.locked(output) == raw, "wk300_output")
    return sha(raw)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--acquisition", required=True)
    parser.add_argument("--ceiling")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
        return 0
    except exp.Invalid as exc:
        allowed = {
            "wk300_status",
            "wk300_preflight",
            "wk300_fit_drift",
            "wk300_model_changed",
            "wk300_regression",
            "wk300_environment",
            "wk300_acquisition_changed",
            "wk300_training_changed",
            "wk300_assessment",
        }
        print(str(exc) if str(exc) in allowed else "wk300_invalid", file=sys.stderr)
        return 1
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        OverflowError,
    ):
        print("wk300_invalid", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
