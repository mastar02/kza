"""Contraste sintético de persistencia para el margen de ARRAY_WITNESS."""

import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import array_persistence_score as score
import array_witness as previous
import experiment as exp
import nbest
from experiment import require
from rebind_reads import same

PROTOCOL = "e81c5862ad99c8e2340ce6a395b907c8802a281e"
EXPECTED = "f514687079480da87ba14f3c87101f7a6aa0afd528173d5ad0c583981048d247"
SCHEMA = "nexa-synthetic-array-persistence-v1"
FLAG = "KZA_LAB_ARRAY_PERSISTENCE"
TRIALS = 3264


def source():
    state = previous.source()
    for name in (
        "ARRAY_PERSISTENCE.md",
        "array_persistence.py",
        "array_persistence_score.py",
    ):
        state["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
    return state


def checked(path, sha):
    require(
        path.is_file()
        and not path.is_symlink()
        and exp.digest(exp.outside(path)) == sha,
        "wrong_pin",
    )
    return exp.read_json(path)


class Collector:
    """Detach only the new field. Pair exact receipts before using any new measurement."""

    def __init__(self, expected):
        self.expected = expected
        self.archive = []
        self.series = []

    def __call__(self, row):
        index = len(self.archive)
        require(row["index"] == index, "trial_order")
        frames = {
            arm: [event["witness"].pop("series") for event in state["publications"]]
            for arm, state in row["observed"]["arms"].items()
        }
        previous.collect(self.archive, row)
        paired = {}
        for arm in probe.ARMS:
            got, expected = self.archive[index][arm], self.expected[index][arm]
            require(
                same(sorted(got, key=score.key), sorted(expected, key=score.key)),
                "different_witness",
            )
            by_clip = defaultdict(list)
            for receipt, data in zip(got, frames[arm], strict=True):
                by_clip[score.key(receipt)].append(data)
            paired[arm] = [by_clip[score.key(c)].pop() for c in expected]
        self.series.append(paired)
        return row


def regenerate(args, raw, witness, output):
    models, ort = (exp.outside(Path(v)) for v in args.onnx[:2])
    bank = exp.outside(args.bank)
    require(
        not any(
            output.is_relative_to(p) for p in (models, ort, args.p12.parent.resolve())
        ),
        "bad_output",
    )
    cases, identity, pins = engine.verify(bank, models, ort, *args.onnx[2:])
    plan = lab.make_plan(cases, True)
    extra = probe.configure(
        args.p12,
        (args.reference, previous.PINS[True][0]),
        plan,
        identity,
        pins,
        False,
        True,
    )
    require(
        same(raw["models"], pins)
        and same(raw["plan"], plan)
        and same(raw["bank"], identity)
        and all(same(raw[k], v) for k, v in probe.metadata(extra).items()),
        "reference_changed",
    )
    collect = Collector(witness["observations"])
    # The standard launcher cleans NEXA_* and explicitly sets the original
    # sustained-v1 request. This opt-in is scoped to its isolated invocation.
    require(FLAG not in os.environ, "unexpected_opt_in")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        os.environ[FLAG] = "strength-v1"
        try:
            result = engine.invoke(
                plan, models, ort, bank, False, Path(tmp), extra, witness=collect
            )
        finally:
            del os.environ[FLAG]
    previous.verify_replay(raw, result)
    require(
        same(
            previous.summarize(plan, result["results"], collect.archive, True),
            witness["summary"],
        ),
        "changed_summary",
    )
    require(
        engine.verify(bank, models, ort, *args.onnx[2:])[1:] == (identity, pins)
        and all(same(raw[k], v) for k, v in probe.metadata(extra).items()),
        "changed_inputs",
    )
    return collect.series, result["observations_sha256"]


def verify_baseline(raw, witness):
    base, prior = previous.PINS[True]
    require(
        witness["schema"] == "nexa-synthetic-array-witness-v1"
        and witness["preregistration"] == previous.PROTOCOL
        and witness["reference_git"] == raw["source"]["git"] == previous.REFERENCE
        and raw["source"]["dirty"] is witness["source"]["dirty"] is False
        and witness["primary_report_sha256"] == base
        and witness["counterfactual_report_sha256"] == prior
        and witness["full"] is True
        and witness["recovery"] == "pair"
        and witness["rooms"] == list(lab.ROOMS)
        and witness["frame_ms"] == 80
        and witness["provider"] == "cpu"
        and all(
            witness[k] is False
            for k in (
                "production_authorized_by_report",
                "rollout_eligible",
                "asr_measured",
                "actions_measured",
                "service_latency_measured",
                "service_secondary_policy",
            )
        )
        and all(
            same(raw[k], witness[k])
            for k in (
                "plan_sha256",
                "trace_sha256",
                "bank",
                "models",
                "probe_sha256",
                "threshold_f32",
                "probe_min_f32",
            )
        )
        and witness["bank"]["split"] == "tune"
        and witness["matched_trials"]
        == len(witness["observations"])
        == len(raw["results"])
        == len(raw["plan"]["trials"])
        == TRIALS,
        "different_baseline",
    )


def run(args):
    output = exp.outside(args.output)
    require(not args.output.is_symlink() and not output.exists(), "existing_output")
    require(not output.is_relative_to(args.bank.resolve()), "bad_output")
    require(args.witness[1] == EXPECTED, "unsupported_witness")
    primary, prior = previous.PINS[True]
    frozen = [
        (args.reference, primary),
        (args.prior, prior),
        (Path(args.witness[0]), EXPECTED),
    ]
    require(exp.digest(exp.outside(args.reference)) == primary, "wrong_primary")
    raw, witness = (checked(path, sha) for path, sha in frozen[1:])
    verify_baseline(raw, witness)
    src = source()
    protocol = dict(
        schema=SCHEMA,
        preregistration=PROTOCOL,
        witness_sha256=EXPECTED,
        primary_report_sha256=primary,
        counterfactual_report_sha256=prior,
        plan_sha256=raw["plan_sha256"],
        trace_sha256=raw["trace_sha256"],
        matched_trials=len(raw["results"]),
        recovery="pair",
        full=True,
        production_authorized_by_report=False,
        rollout_eligible=False,
        actions_measured=False,
        asr_measured=False,
        service_latency_measured=False,
        service_secondary_policy=False,
    )
    if args.reuse:
        require(args.p12 is None, "unexpected_model")
        require(engine.SHA.fullmatch(args.reuse[1]), "invalid_archive_pin")
        frozen.append((Path(args.reuse[0]), args.reuse[1]))
        archived = checked(*frozen[-1])
        series = archived["series"]
        require(
            all(same(archived[k], v) for k, v in protocol.items())
            and archived["source"]["dirty"] is False
            and archived["series_sha256"] == nbest.fingerprint(series),
            "different_archive",
        )
        require(
            exp.outside(args.bank).name == "tune"
            and same(exp.validate_bank(exp.outside(args.bank))[1], witness["bank"]),
            "wrong_bank",
        )
        observation_sha = archived["extended_observations_sha256"]
    else:
        require(args.p12 is not None, "probe_required")
        series, observation_sha = regenerate(args, raw, witness, output)
    summary = score.summarize(
        raw["plan"], raw["results"], witness["observations"], series
    )
    if args.reuse:
        require(
            same(summary["by_arm"], archived["summary"]["by_arm"]), "different_replay"
        )
    require(
        source() == src and all(exp.digest(path) == sha for path, sha in frozen),
        "changed_inputs",
    )
    report = dict(
        **protocol,
        source=src,
        extended_observations_sha256=observation_sha,
        series_sha256=nbest.fingerprint(series),
        series=series,
        reuse_sha256=args.reuse[1] if args.reuse else None,
        summary=summary,
    )
    with output.open("x", encoding="utf8") as out:
        json.dump(report, out, sort_keys=True, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    return dict(
        status="measured",
        report_sha256=exp.digest(output),
        source=summary["source"],
        candidate_for_independent_test=summary["candidate_for_independent_test"],
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for arg in ("bank", "output", "reference", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--full", action="store_true", required=True)
    parser.add_argument(
        "--witness", nargs=2, required=True, metavar=("RUN_JSON", "SHA256")
    )
    parser.add_argument("--p12", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--onnx", nargs=4, metavar=("MODELS", "ORT", "VAD_SHA256", "ORT_SHA256")
    )
    mode.add_argument("--reuse", nargs=2, metavar=("RUN_JSON", "SHA256"))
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
        reason = (
            error.args[0]
            if isinstance(error, exp.Invalid)
            else "invalid_or_missing_evidence"
        )
        print(json.dumps(dict(status="error", reason=reason)), file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
