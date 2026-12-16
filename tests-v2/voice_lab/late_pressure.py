"""Congelar LP1 y cotejar dos recorridos nativos sin ONNX ni reconocimiento."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import experiment as exp
import late_pressure_inputs as lp
import late_pressure_score as score
import late_pressure_verify as verify
from experiment import Invalid, require

NATIVE = "crates/nexa-audiod/"
TESTS = (
    "tests/late_pressure.rs",
    "tests/late_pressure/inputs.rs",
    "tests/late_pressure/replay.rs",
)
COMPILED = (*TESTS, "src/runtime.rs", "src/endpoint.rs")
TOOLS = [
    *[NATIVE + p for p in TESTS],
    *[
        "tests-v2/voice_lab/" + p + ".py"
        for p in (
            "late_pressure",
            "late_pressure_inputs",
            "late_pressure_verify",
            "late_pressure_score",
            "experiment",
            "bridge_proof_inputs",
            "causal_cover_cache",
            "guard_pressure",
            "rebind_reads",
            "corpus",
            "recognize",
            "measure",
            "initial_ctc",
            "ctc_crops",
            "ablate_transcript",
            "name_cover",
        )
    ],
    "Cargo.toml",
    "Cargo.lock",
    NATIVE + "Cargo.toml",
]


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def malformed(_):
    raise Invalid("nonfinite_json")


def parse(raw):
    return json.loads(raw, object_pairs_hook=lp.guard.unique, parse_constant=malformed)


def external(path):
    require(path.is_absolute() and exp.outside(path) == path, "noncanonical_path")
    return path


def pinned(path, sha):
    path = external(Path(path))
    lp.proof.check_pins({path: sha})
    raw = path.read_bytes()
    require(lp.sha(raw) == sha, "input_moved")
    return raw


def save(path, obj):
    external(path)
    data = encode(obj)
    with path.open("xb") as f:
        f.write(data)
    digest = lp.sha(data)
    lp.proof.check_pins({path: digest})
    return digest


def git(*args):
    return exp.version(["git", *args])


def expected(arm, commit, pin):
    require(
        re.fullmatch("[0-9a-f]{40}", commit)
        and git("rev-parse", "--verify", commit + "^{commit}") == commit,
        "git_pin",
    )
    tree = git("rev-parse", commit + ":" + NATIVE + "src")
    require(
        arm in ("A", "B") and (tree == lp.BASE) == (arm == "A"), "not_approved_source"
    )
    require(
        not git(
            "diff",
            "--name-only",
            commit,
            "HEAD",
            "--",
            *TOOLS,
            "crates/nexa-proto",
            "crates/nexa-config",
        ),
        "changed_tools",
    )
    compiled = {}
    for name in COMPILED:
        source = subprocess.check_output(
            ["git", "show", commit + ":" + NATIVE + name],
            cwd=exp.ROOT,
            env=exp.environment(),
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        compiled[name] = lp.sha(source)
    return dict(
        schema=lp.SCHEMA, plan=pin, git=commit, tree=tree, arm=arm, compiled=compiled
    )


def identify():
    src = exp.source()
    return src["git"], {p: exp.digest(exp.ROOT / p) for p in TOOLS}


def plan(rows, tools):
    return dict(
        schema=lp.SCHEMA,
        reference=lp.BASE,
        tools=tools,
        manifests=lp.binder.BANKS,
        caches=lp.guard.CACHES,
        rows=rows,
        eligibility=score.eligibility(rows),
    )


def freeze(root, path):
    head, tools = identify()
    require(
        git("rev-parse", "HEAD:" + NATIVE + "src") == lp.BASE, "plan_requires_reference"
    )
    frozen = plan([row for row, _, _ in lp.inputs(root)], tools)
    require((head, tools) == identify(), "changed_checkout")
    return dict(
        sha256=save(path, frozen),
        cases=len(frozen["rows"]),
        arms=sum(len(lp.arms(r)) for r in frozen["rows"]),
    )


def observations(spec, header):
    path, pin, _ = spec
    lines = iter(pinned(path, pin).splitlines())
    require(lp.binder.same(parse(next(lines)), header), "wrong_producer")
    for _ in range(sum(lp.SPLITS.values())):
        yield parse(next(lines))
    require(
        lp.binder.same(
            parse(next(lines)),
            dict(complete=sum(lp.SPLITS.values()), plan=header["plan"]),
        )
        and next(lines, None) is None,
        "incomplete_capture",
    )


def compare(root, path, pin, a, b):
    head, tools = identify()
    frozen = parse(pinned(path, pin))
    require(lp.binder.same(frozen, plan(frozen["rows"], tools)), "wrong_plan")
    require(len(frozen["rows"]) == sum(lp.SPLITS.values()), "incomplete_plan")
    sources = {arm: expected(arm, spec[2], pin) for arm, spec in (("A", a), ("B", b))}
    summary = score.Summary()
    pairs = zip(
        frozen["rows"],
        lp.inputs(root),
        observations(a, sources["A"]),
        observations(b, sources["B"]),
        strict=True,
    )
    for row, (authentic, pcm, ticks), left, right in pairs:
        require(lp.binder.same(authentic, row), "changed_wave_or_plan")
        summary.add(
            row,
            ticks,
            verify.runs(left, row, pcm, ticks),
            verify.runs(right, row, pcm, ticks),
        )
    lp.proof.check_pins({path: pin, Path(a[0]): a[1], Path(b[0]): b[1]})
    require((head, tools) == identify(), "changed_checkout")
    return dict(
        schema=lp.SCHEMA,
        plan=pin,
        observed={"A": a[1], "B": b[1]},
        producers=sources,
        source_changes=git(
            "diff", "--name-only", a[2], b[2], "--", NATIVE + "src"
        ).splitlines(),
        eligibility=frozen["eligibility"],
        **summary.finish(),
    )


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "compare", "verify"):
        sub = subs.add_parser(name, allow_abbrev=False)
        sub.add_argument("root", type=Path)
        sub.add_argument("plan", type=Path)
        if name != "plan":
            sub.add_argument("pin")
            for arm in ("a", "b"):
                sub.add_argument(
                    "--" + arm,
                    nargs=3,
                    metavar=("JSONL", "SHA256", "COMMIT"),
                    required=True,
                )
            sub.add_argument("--report", type=Path, required=True)
            if name == "verify":
                sub.add_argument("--report-sha256", required=True)
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        root = external(args.root)
        if args.command == "plan":
            result = freeze(root, args.plan)
        else:
            report = compare(root, args.plan, args.pin, args.a, args.b)
            if args.command == "compare":
                pin = save(args.report, report)
            else:
                pin = args.report_sha256
                require(pinned(args.report, pin) == encode(report), "report_mismatch")
            result = dict(
                sha256=pin,
                issues=len(report["issues"]),
                investigate_further=report["investigate_further"],
                unique_requests_gaining_complete=report[
                    "unique_requests_gaining_complete"
                ],
            )
        print(json.dumps(result, sort_keys=True))
        return 0
    except Invalid as e:
        print(str(e), file=sys.stderr)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        RuntimeError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        print("invalid_input_or_checkout", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
