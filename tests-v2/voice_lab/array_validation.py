"""Validate the frozen room ambiguity veto on registered synthetic holdout audio."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import array_onnx as engine
import array_onnx_p12 as probe
import array_persistence as tune
import array_persistence_score as score
import array_validation_plan as grid
import array_witness as witness
import experiment as exp
import nbest
from experiment import require
from rebind_reads import same

SCHEMA = "nexa-synthetic-array-validation-v1"
STAGES = ("primary", "paired")
FILES = ("plan.json", "trace.jsonl", "observed.jsonl")


class Collector:
    """Keep measurements paired to publications before the original validator runs."""

    def __init__(self) -> None:
        self.clips = []
        self.series = []

    def __call__(self, row: dict) -> dict:
        """Detach the four channels for each published clip, including duplicates."""
        arms = row["observed"]["arms"]
        require(set(arms) == set(probe.ARMS), "wrong_arms")
        self.series.append(
            {
                arm: [e["witness"].pop("series") for e in arms[arm]["publications"]]
                for arm in probe.ARMS
            }
        )
        return witness.collect(self.clips, row)


def _pins(directory: Path, native: dict) -> dict:
    require(directory.is_dir() and not directory.is_symlink(), "invalid_stage")
    pins = {}
    for name in FILES:
        point = directory / name
        require(not point.is_symlink() and point.is_file(), "missing_stage_file")
        pins[name] = exp.digest(point)
    encoded = json.dumps(native, sort_keys=True, allow_nan=False).encode()
    require(
        pins["plan.json"] == hashlib.sha256(encoded).hexdigest(), "wrong_transport_plan"
    )
    return pins


def _reopen(
    directory: Path, plan: dict, primary: dict | None, collect: Collector
) -> dict:
    # Use holdout names even in the engine on recheck. The initial run supplied
    # loader aliases but must reproduce the same decisions under real names.
    with (directory / "trace.jsonl").open(encoding="utf8") as f:
        cache = engine.traces((json.loads(line) for line in f), primary is not None)
    with (directory / "observed.jsonl").open(encoding="utf8") as f:
        rows = (json.loads(line) for line in f)
        return engine.analyze(
            plan, rows if primary is None else map(collect, rows), cache, primary
        )


def _capture(
    root: Path, bank: Path, plan: dict, paths: tuple[Path, ...], collect: Collector
) -> dict:
    models, ort, probe_head = paths
    native = grid.transport(plan)
    root.mkdir(mode=0o700)
    for stage in STAGES:
        (root / stage).mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        copies = Path(scratch) / "bank"
        grid.copy_batch(bank, plan, copies)
        primary = engine.invoke(native, models, ort, copies, False, root / "primary")
        grid.check_batch(plan, copies)
        require(tune.FLAG not in os.environ, "unexpected_opt_in")
        os.environ[tune.FLAG] = "strength-v1"
        try:
            paired = engine.invoke(
                native,
                models,
                ort,
                copies,
                False,
                root / "paired",
                dict(head=probe_head, reference=primary),
                witness=collect,
            )
        finally:
            del os.environ[tune.FLAG]
        grid.check_batch(plan, copies)
    # Both stages were parsed by the frozen pipeline. The second additionally
    # checks that every primary counter, score trace and publication is unchanged.
    for stage, data in zip(STAGES, (primary, paired), strict=True):
        require(
            _pins(root / stage, native)
            == {
                "plan.json": data["plan_sha256"],
                "trace.jsonl": data["trace_sha256"],
                "observed.jsonl": data["observations_sha256"],
            },
            "changed_stage",
        )
    return paired


def _breakdown(plan: dict, paired: dict, collect: Collector, voice: int) -> dict:
    indices = [
        i
        for i, t in enumerate(plan["trials"])
        if plan["samples"][t["sample"]]["id"].startswith(f"holdout-{voice}-")
    ]
    require(len(indices) * 2 == len(plan["trials"]), "voice_imbalance")
    return score.summarize(
        dict(trials=[plan["trials"][i] for i in indices]),
        [paired["results"][i] | dict(index=k) for k, i in enumerate(indices)],
        [collect.clips[i] for i in indices],
        [collect.series[i] for i in indices],
    )["source"]


def _identity_changes(plan: dict, rows: list, collect: Collector, arm: str) -> int:
    """Check post-veto outcomes as well as the engine's original identity test."""
    outcomes = {"clear": [], "early_far": []}
    for i, trial in enumerate(plan["trials"]):
        profile = trial["profile"]
        if profile in outcomes:
            result, _ = score.assess(
                rows[i]["arms"][arm], collect.clips[i][arm], collect.series[i][arm]
            )
            outcomes[profile].append(result["after"])
    return sum(
        a != b for a, b in zip(outcomes["clear"], outcomes["early_far"], strict=True)
    )


def grade(plan: dict, paired: dict, collect: Collector) -> dict:
    """Apply the preregistered criteria independently to one complete matrix."""
    require(
        len(plan["trials"]) == len(paired["results"]) == grid.TRIALS
        and paired["identical_primary_pairs"] == grid.TRIALS // 8,
        "missing_trials",
    )
    summary = score.summarize(plan, paired["results"], collect.clips, collect.series)
    source = {}
    for arm in probe.ARMS:
        result = summary["source"][arm]
        mismatches = paired["counterexamples"][arm]["identical_signal_mismatches"]
        post = _identity_changes(plan, paired["results"], collect, arm)
        require(result["n"] == 5 * grid.TRIALS // 8, "wrong_source_count")
        source[arm] = result | dict(
            identical_signal_mismatches=mismatches,
            identical_after_mismatches=post,
            eligible=result["eligible"] and mismatches == post == 0,
        )
    return dict(
        n=grid.TRIALS,
        source=source,
        by_arm=summary["by_arm"],
        by_voice={str(v): _breakdown(plan, paired, collect, v) for v in range(2)},
        by_outcome=paired["by_kind"],
        eligible=all(v["eligible"] for v in source.values()),
    )


def _matrix(
    plan: dict,
    root: Path,
    bank: Path,
    paths: tuple[Path, ...] | None,
    expected: dict | None,
) -> dict:
    native = grid.transport(plan)
    collect = Collector()
    if expected is not None:
        require(root.is_dir() and not root.is_symlink(), "missing_matrix")
        for stage in STAGES:
            require(
                _pins(root / stage, native) == expected["pins"][stage], "changed_inputs"
            )
        primary = _reopen(root / "primary", plan, None, collect)
        paired = _reopen(root / "paired", plan, primary, collect)
    else:
        require(paths is not None, "missing_models")
        paired = _capture(root, bank, plan, paths, collect)
    matrix = dict(
        pins={stage: _pins(root / stage, native) for stage in STAGES},
        plan_sha256=nbest.fingerprint(plan),
        aliases={
            s["id"]: slot for s, slot in zip(plan["samples"], grid.SLOTS, strict=True)
        },
        summary=grade(plan, paired, collect),
    )
    if expected is not None:
        require(same(matrix, expected), "different_grade")
    return matrix


def decision(matrices: dict) -> dict:
    """Keep each matrix independent. Never pool stress and near denominators."""
    require(set(matrices) == set(grid.VARIANTS), "incomplete_matrices")
    passes = {k: matrices[k]["summary"]["eligible"] for k in grid.VARIANTS}
    return dict(
        near=passes.pop("near"),
        stress=passes,
        not_refuted=all(matrices[v]["summary"]["eligible"] for v in grid.VARIANTS),
    )


def run(args: argparse.Namespace) -> dict:
    """Run outside Git or verify the hashes and replay the synthetic receipts."""
    output = exp.outside(args.output)
    require(
        not args.output.is_symlink()
        and not output.exists()
        and not output.is_relative_to(args.bank.resolve()),
        "bad_output",
    )
    require(tune.FLAG not in os.environ, "unexpected_opt_in")
    paths = None
    archive = None
    if args.reuse:
        previous, pin = args.reuse
        base = exp.outside(Path(previous))
        require(
            not Path(previous).is_symlink()
            and not output.is_relative_to(base)
            and engine.SHA.fullmatch(pin),
            "invalid_archive",
        )
        archive = tune.checked(base / "run.json", pin)
        require(archive["reuse_sha256"] is None, "not_a_primary_report")
    else:
        paths = tuple(exp.outside(Path(p)) for p in args.onnx)
        require(
            not any(
                output.is_relative_to(p) for p in (paths[0], paths[1], paths[2].parent)
            ),
            "output_inside_models",
        )
        base = output
    grid.verify_tuning(args.tuning)
    context = dict(
        schema=SCHEMA,
        preregistration=grid.PROTOCOL,
        tuning_sha256=grid.TUNING,
        source=grid.source(),
        inputs=grid.plans(args.bank),
        models=grid.model_pins(paths),
        recovery="pair",
        actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
    )
    if archive is not None:
        require(all(same(archive[k], v) for k, v in context.items()), "wrong_context")
    output.mkdir(mode=0o700)
    matrices = {}
    for variant, plan in context["inputs"]["plans"].items():
        expected = archive["matrices"][variant] if archive is not None else None
        if archive is not None:
            require(isinstance(expected, dict), "missing_matrix")
        matrices[variant] = _matrix(plan, base / variant, args.bank, paths, expected)
        print(
            json.dumps(dict(complete=variant, trials=grid.TRIALS)),
            file=sys.stderr,
            flush=True,
        )
    verdict = decision(matrices)
    for variant, matrix in matrices.items():
        native = grid.transport(context["inputs"]["plans"][variant])
        require(
            not (base / variant).is_symlink()
            and all(
                _pins(base / variant / stage, native) == matrix["pins"][stage]
                for stage in STAGES
            ),
            "receipts_changed",
        )
    require(
        context["models"] == grid.model_pins(paths)
        and context["inputs"] == grid.plans(args.bank)
        and context["source"] == grid.source()
        and exp.digest(args.tuning) == grid.TUNING,
        "inputs_changed",
    )
    report = context | dict(matrices=matrices, decision=verdict, reuse_sha256=None)
    if archive is not None:
        require(
            same(report, archive) and exp.digest(base / "run.json") == pin,
            "changed_report",
        )
        report["reuse_sha256"] = pin
    target = output / "run.json"
    with target.open("x", encoding="utf8") as out:
        json.dump(report, out, sort_keys=True, allow_nan=False, separators=(",", ":"))
        out.write("\n")
    return dict(
        status="verified" if archive is not None else "measured",
        decision=verdict,
        report_sha256=exp.digest(target),
    )


def main(argv: list[str] | None = None) -> int:
    """Print only a decision and hashes. Return 2 for missing or invalid evidence."""
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "tuning", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--onnx", nargs=3, metavar=("MODELS", "ORT", "P12"))
    mode.add_argument("--reuse", nargs=2, metavar=("DIRECTORY", "RUN_SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        message = run(args)
    except (
        exp.Invalid,
        KeyboardInterrupt,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        subprocess.SubprocessError,
    ) as error:
        reason = error.args[0] if isinstance(error, exp.Invalid) else "invalid_evidence"
        print(json.dumps(dict(status="error", reason=reason)), file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
