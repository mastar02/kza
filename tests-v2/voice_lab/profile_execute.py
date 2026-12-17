"""Run only the frozen voice_lab synthetic transitions harness for AC7."""

from contextlib import suppress
import os
from pathlib import Path
import re
import signal
import stat
import subprocess
import sys
import time

import boundary_proof as proof
import endpoint_report as ep
import experiment as exp
import pair_safety_inputs as inputs_io
import profile_repeat as repeat
import profile_stage as stage
import transition_score as tr
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

CARGO = (
    "cargo",
    "test",
    "--locked",
    "--offline",
    "-p",
    "nexa-brain",
    "--test",
    "voice_lab",
    "--",
    "--ignored",
    "--exact",
    "synthetic_voice_transitions",
)
TIMEOUT = 900
SUMMARY = re.compile(
    rb"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; [0-9]+ filtered out"
    rb"(?:; finished in [0-9]+(?:\.[0-9]+)?s)?"
)


def _environment(*extra):
    # Keep the offline toolchain and the explicit build budget. No inherited
    # Rust flags, target runners, wrappers, loader hooks or laboratory options.
    keep = ("HOME", "PATH", "TMPDIR", "LANG", "LC_ALL", *extra)
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        # Git also reads the default XDG ignore list without a global config.
        GIT_CONFIG_COUNT="1",
        GIT_CONFIG_KEY_0="core.excludesFile",
        GIT_CONFIG_VALUE_0=os.devnull,
    )
    return env


def brain_ok(brain):
    def git(*args):
        return subprocess.run(
            ("git", *args),
            cwd=brain,
            env=_environment(),
            check=True,
            timeout=20,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout

    try:
        clean = (
            brain.is_absolute()
            and brain.resolve(strict=True) == brain
            and git("rev-parse", "--show-toplevel") == os.fsencode(brain) + b"\n"
            and git("rev-parse", "--verify", "HEAD") == stage.BRAIN.encode() + b"\n"
            and not git("status", "--porcelain", "--untracked-files=all")
        )
    except (OSError, subprocess.SubprocessError):
        raise exp.Invalid("ac7_brain") from None
    require(clean, "ac7_brain")


def order(which):
    require(
        stage.PASSES == ("forward", "reverse") and which in stage.PASSES, "ac7_pass"
    )
    grid = [
        (p, i, m, a)
        for p in stage.PROFILES
        for i in tr.INITIALS
        for m in proof.MODES
        for a in stage.ARMS
    ]
    require(len(set(grid)) == len(grid) == 72, "ac7_schedule")
    return grid if which == "forward" else grid[::-1]


def _target(brain):
    # Different Brain snapshots can reuse stale bindings from a shared target.
    # Check Cargo's build roots every time, including a warm second pass.
    target = brain / "target"
    debug = target / "debug"
    try:
        require(brain.resolve(strict=True) == brain and brain.is_dir(), "ac7_brain")
        for directory in (
            target,
            target / "tmp",
            debug,
            debug / ".fingerprint",
            debug / "deps",
            debug / "build",
            debug / "incremental",
        ):
            # An absent directory is normal before Cargo's first run. lstat
            # distinguishes that case from a dangling or redirected link.
            with suppress(FileNotFoundError):
                require(stat.S_ISDIR(directory.lstat().st_mode), "ac7_brain")
    except (OSError, RuntimeError, ValueError):
        raise exp.Invalid("ac7_brain") from None
    return str(target)


def trial(brain, src, output, initial, mode):
    env = _environment(
        "CARGO_HOME",
        "RUSTUP_HOME",
        "CARGO_BUILD_JOBS",
        "CARGO_PROFILE_TEST_DEBUG",
        "CARGO_PROFILE_DEV_DEBUG",
        "CARGO_INCREMENTAL",
    )
    env.update(
        CARGO_TARGET_DIR=_target(brain),
        NEXA_LAB_INITIAL=initial,
        NEXA_LAB_CONCURRENCY="4",
        NEXA_LAB_DECISIONS=str(src),
        NEXA_LAB_TRANSITIONS=str(output),
        CARGO_NET_OFFLINE="true",
        CUDA_VISIBLE_DEVICES="",
    )
    if proof.MODES[mode] is not None:
        env["NEXA_LAB_SUGGESTION"] = proof.MODES[mode]
    try:
        with subprocess.Popen(
            CARGO,
            cwd=brain,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            try:
                stdout, _ = proc.communicate(timeout=TIMEOUT)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                # The harness also writes receipts. Stop this invocation's
                # entire group before pending() removes its private staging.
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                raise
    except subprocess.TimeoutExpired:
        raise exp.Invalid("ac7_elapsed") from None
    except (OSError, subprocess.SubprocessError):
        raise exp.Invalid("ac7_runner") from None
    results = [
        line for line in stdout.splitlines() if line.startswith(b"test result: ")
    ]
    require(
        proc.returncode == 0 and len(results) == 1 and SUMMARY.fullmatch(results[0]),
        "ac7_runner",
    )


def path_for(suite, which, p, i, m, a):
    return f"{suite}-{p}-{a}.jsonl", f"{which}-{p}-{i}-{a}-{m}.jsonl"


def validate_output(column, raw, initial, mode):
    """Bind every ordered decision to this input, condition and actual dispatch."""
    try:
        rows, projected, pin, _ = repeat.checked(raw, initial, mode)
        proof.bind_receipts(column, rows.values(), proof.MODES[mode])
        reads = ep._slots(column, rows)
        for key, row in projected.items():
            inputs_io._receipt(row, reads[key], pin)
            require(
                all(type(p["body"].get("entity_id")) is str for p in row["posts"])
                and not (row["admitted"] and row["path"] == "PATH_TYPE_REJECTED"),
                "ac7_receipt",
            )
    except repeat.ERRORS:
        raise exp.Invalid("ac7_receipt") from None


def run(root, brain, suite, pin):
    require(suite in stage.SUITES, "ac7_suite")
    brain_ok(brain)
    inputs = stage.inspect(root, pin)
    with stage.pending(root, root / f"ac7-house-{suite}") as folder:
        seal, progress = _dispatch(root, brain, suite, pin, inputs, folder)
    # Keep stderr to one closed reason on failure, including a late failure
    # in pending(). Publish the fixed 24 milestones only once installed.
    print(*progress, sep="\n", flush=True, file=sys.stderr)
    return seal


def _dispatch(root, brain, suite, pin, inputs, folder):
    source = stage.tape.source()
    schedule = []
    progress = []
    dest = set()
    for which in stage.PASSES:
        for index, (p, i, m, a) in enumerate(order(which)):
            label, name = path_for(suite, which, p, i, m, a)
            src = root / "ac7-columns" / label
            target = folder / name
            require(
                stage.locked(src) == inputs[label]
                and not os.path.lexists(target)
                and name not in dest,
                "ac7_before",
            )
            brain_ok(brain)
            start = time.monotonic_ns()
            trial(brain, src, target, i, m)
            elapsed = time.monotonic_ns() - start
            require(0 < elapsed <= TIMEOUT * 10**9, "ac7_elapsed")
            require(stage.locked(src) == inputs[label], "ac7_content")
            raw = stage.locked(target)
            require(
                raw.endswith(b"\n") and raw.count(b"\n") == stage.NAMES[label],
                "ac7_count",
            )
            validate_output(inputs[label], raw, i, m)
            dest.add(name)
            schedule.append(
                dict(
                    output=name,
                    input_sha256=sha(inputs[label]),
                    output_sha256=sha(raw),
                    elapsed_ns=elapsed,
                )
            )
            if (index + 1) % 6 == 0:
                progress.append(f"{which} {index + 1}")
    brain_ok(brain)
    require(
        stage.inspect(root, pin) == inputs and stage.tape.source() == source,
        "ac7_closing",
    )
    require(
        set(f.name for f in folder.iterdir()) == dest and len(dest) == 144, "ac7_files"
    )
    for r in schedule:
        stage.locked(folder / r["output"], r["output_sha256"])
    raw = encode(
        dict(
            schema="nexa-ac7-receipts-v1",
            suite=suite,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            concurrency=4,
            brain=stage.BRAIN,
            source=source,
            columns_sha256=pin,
            schedule=schedule,
        )
    )
    stage.private(folder, folder=True)
    publish(folder / "index.json", raw)
    require(stage.locked(folder / "index.json") == raw, "ac7_publication")
    return sha(raw), progress


def main(argv=None):
    a = exp.Parser(allow_abbrev=False)
    a.add_argument("root", type=Path)
    sub = a.add_subparsers(dest="task", required=True)
    sub.add_parser("prepare", allow_abbrev=False).add_argument("--verify")
    cmd = sub.add_parser("house", allow_abbrev=False)
    cmd.add_argument("brain", type=Path)
    cmd.add_argument("suite", choices=stage.SUITES)
    cmd.add_argument("seal")
    args = a.parse_args(argv)
    os.umask(0o077)
    try:
        if args.task == "prepare":
            print(stage.prepare(args.root, args.verify))
        else:
            print(run(args.root, args.brain, args.suite, args.seal))
        return 0
    except Exception as error:
        reasons = {
            "ac7_brain",
            "ac7_pass",
            "ac7_suite",
            "ac7_outside",
            "ac7_arms",
            "ac7_race",
            "ac7_receipt",
            "ac7_publication",
            "ac7_before",
            "ac7_runner",
            "ac7_elapsed",
            "ac7_count",
            "ac7_files",
            "ac7_closing",
            "ac7_schedule",
            "ac7_acquisition",
            "ac7_provenance",
            "ac7_neutral",
            "ac7_content",
            "ac7_recompute",
            "ac7_evidence",
            "ac7_synthetic",
            "ac7_seal",
            "ac7_close",
            "ac7_new",
            "ac7_private",
            "ac7_publish",
            "ac7_index",
            "ac7_size",
            "q17_location",
            "q17_pin",
            "ac7_origin",
            "ac7_reordering",
            "ac7_turbo",
        }
        print(
            str(error)
            if type(error) is exp.Invalid and str(error) in reasons
            else "ac7_invalid",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
