"""BA14. Replay the sealed synthetic comparison with no audio or action endpoint."""

import os
from pathlib import Path
import re
import resource
import sys

import bridge_proof_inputs as capture
import experiment as exp
import live_admission as home
import live_cache as cache
import live_choices as choices
import live_inputs as inputs
from experiment import require
from fresh_bank import publish
from hybrid_run import sha
from rebind_reads import same
from verifier_io import encode

SEAL = "dce1d5a70d204b1db4f73e51e2faef5e0a4825cdb41115521b590226c7276284"
CLOCK_FIELDS = {"trace", "max_wake_ms"}


def source():
    data = capture.source()
    for file in (
        "live_inputs.py",
        "live_cache.py",
        "live_report.py",
        "live_admission.py",
        "live_compare.py",
        "live_choices.py",
        "LIVE_SCREEN.md",
        "ambient_contrast_cache.py",
        "causal_cover_cache.py",
        "rebind_reads.py",
        "bridge_courtesy.py",
        "bridge_preflight_score.py",
        "bridge_admission_inputs.py",
        "p12_increment_inputs.py",
        "boundary_proof.py",
        "verifier_io.py",
    ):
        path = exp.LAB / file
        data["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return data


def sources(root):
    require(root == exp.outside(root) and root.is_dir(), "live_location")
    native, parity = inputs.basis(root)
    return dict(
        source=source(),
        native=native,
        cache_parity=parity,
        replay=inputs.snapshots(root, SEAL),
    )


def streams(root, bound):
    """Retain both clocks, and keep producer events distinct from all projections."""
    metrics, first, aligned = {}, {}, {}
    for split in cache.BANKS:
        metrics[split], first[split], aligned[split] = inputs.bank(
            root,
            split,
            bound["source"],
            bound["replay"],
            bound["native"],
            bound["cache_parity"][split],
        )
    return metrics, first, aligned


def _blockers(metrics, raw, normalized):
    reasons = set(normalized["blocked_by"])
    by_bank = {}
    for split, size in cache.BANKS.items():
        row = metrics[split]
        comparison = row["comparison"]
        require(
            comparison["production_authorized_by_report"] is False
            and comparison["independent_validation"] is False
            and set(row["native_observe"]) == set(inputs.PASSES),
            "live_measurement",
        )
        faults = set(comparison["vetoes"])
        for label in inputs.PASSES:
            parity = row["native_observe"][label]
            require(parity["waves"] == size, "live_population")
            if parity["different_waves"]:
                faults.add("native_" + label)
        if not normalized["by_bank"][split]["attributed"]:
            faults.add("history_mismatch")
        for arm in home.ARMS:
            old = raw["by_bank"][split]["parity"][arm]
            if set(old["differences_by_field"]) - CLOCK_FIELDS:
                faults.add("raw_non_clock_" + arm)
        for run in comparison["passes"]:
            for cohort in ("requests", "controls"):
                ref, trial = run[cohort]["current"], run[cohort]["veto"]
                if trial["missing"]:
                    faults.add("lost_publication")
                if cohort == "controls" and trial["additional"]:
                    faults.add("new_control")
                if (
                    cohort == "requests"
                    and split in {"tune", "holdout"}
                    and trial["deliveries"] <= ref["deliveries"]
                ):
                    faults.add("no_delivery_gain")
        by_bank[split] = sorted(faults)
        reasons.update(faults)
    return dict(by_bank=by_bank, union=sorted(reasons))


def audit(root):
    bound = sources(root)
    metrics, first, aligned = streams(root, bound)
    # Raw comparison is expected to reject attribution when timing fields
    # changed. Report it even when the clock-only comparison succeeds.
    raw = home.report(root, first)
    normalized = home.report(root, aligned)
    for result in (raw, normalized):
        require(
            result["synthetic_only"] is True
            and result["independent_validation"] is False
            and result["production_authorized_by_report"] is False
            and result["physical_actions_measured"] is False
            and result["inference_executed"] is False,
            "live_scope",
        )
    blockers = _blockers(metrics, raw, normalized)
    _, reads, pins = choices.load(root, first)
    counts = {
        s: {a: len(rows) for a, rows in arms.items()} for s, arms in reads.items()
    }
    require(same(bound, sources(root)), "live_changed")
    return dict(
        schema="nexa-synthetic-live-screen-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        measurements_from_raw_events=True,
        asr_inference_run_by_report=False,
        new_brain_receipts=False,
        physical_actions_measured=False,
        replay_seal=SEAL,
        native_seal=inputs.NATIVE_SEAL,
        cache_proof=inputs.PROOF,
        proposal_commit=inputs.PRODUCER,
        acquisition_executable=inputs.BINARY,
        historical_projection=home.BA7[1],
        **bound,
        capture=metrics,
        historical_raw=raw,
        historical_clock_aligned=normalized,
        mapped_asr=counts,
        mapped_inputs=pins,
        blockers=blockers,
    )


def run(root, name, verify=None):
    require(
        type(name) is str and re.fullmatch(r"ba14-[a-z0-9-]{1,56}\.json", name),
        "live_name",
    )
    require(root == exp.outside(root) and root.is_dir(), "live_location")
    path = root / name
    if verify is None:
        require(not os.path.lexists(path), "live_exists")
        previous = None
    else:
        require(
            type(verify) is str and re.fullmatch("[a-f0-9]{64}", verify), "live_digest"
        )
        previous = cache.read(root, name, verify, 2 << 20)
    data = encode(audit(root))
    require(0 < len(data) <= 2 << 20, "live_size")
    pin = sha(data)
    if previous is None:
        publish(path, data)
    else:
        require(data == previous and pin == verify, "live_replay")
    require(data == cache.read(root, name, pin, 2 << 20), "live_output")
    return pin


def main(argv=None):
    parser = exp.Parser(prog="live_report.py", description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument("--verify")
    a = parser.parse_args(argv)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        digest = run(a.root, a.name, a.verify)
    except Exception:
        print("ba14_failed", file=sys.stderr)
        return 1
    print(digest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
