"""PR8-B. Standalone synthetic delay, polarity and drift controls."""

import os
import platform
import re
import stat
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

import arrival_stress_probe as probe
import arrival_stress_score as score
import arrival_stress_signals as signals
import experiment as exp
from experiment import require
from fresh_bank import publish
from phase_repeat_inputs import parse
from sherpa_inputs import _Files
from verifier_io import encode, sha

FROZEN = {
    "ARRIVAL_STRESS.md": "a25883c3df9088b04bda334eac9dc772837c611e9f618d60a5ffd2f5b6addd85",
    "ARRAY_ARRIVAL.md": "18c5347984de849a2ee4ce3e830fde673ee313163cb0d8720ae280843ad53a8f",
    "array_arrival_signals.py": "f949df65fd6f0d04f6e98baa589088570b6d3f621e07467010236d3626133d79",
    "arrival_estimate.py": "f45ea5c1f3cb6f6e31c69d4cb535e58663e917df101bcb2e6d8f4e01757273bf",
}
MODULES = (
    "arrival_stress.py",
    "arrival_stress_signals.py",
    "arrival_stress_probe.py",
    "arrival_stress_score.py",
    "experiment.py",
    "fresh_bank.py",
    "phase_repeat_inputs.py",
    "sherpa_inputs.py",
    "verifier_io.py",
)
PUBLIC_ERRORS = frozenset(
    """
    dirty_checkout unknown_checkout path_inside_git hf2_partial
    pr8b_baseline pr8b_changed pr8b_cost pr8b_design pr8b_empty pr8b_inventory
    pr8b_json pr8b_location pr8b_mode pr8b_mutation pr8b_new_vote pr8b_order
    pr8b_plan pr8b_protocol pr8b_replay pr8b_seal pr8b_sign pr8b_signal
    pr8b_timing_count
    """.split()
)


def plan():
    for name, pin in FROZEN.items():
        require(exp.digest(exp.LAB / name) == pin, "pr8b_protocol")
    cases = signals.scenes()
    require(
        len(cases) == len(set(cases)) == 140 and len(probe.ORDERS) == 24, "pr8b_design"
    )
    source = exp.source()
    inputs = [
        dict(
            scene=asdict(s), truth=s.truth(), sha256=signals.hashes(signals.channels(s))
        )
        for s in cases
    ]
    return dict(
        git=source["git"],
        fixed=FROZEN,
        software={f: exp.digest(exp.LAB / f) for f in MODULES},
        python=platform.python_version(),
        numpy=np.__version__,
        system=platform.system(),
        machine=platform.machine(),
        orders=probe.ORDERS,
        scenes=inputs,
    )


def report(bound, saved=None):
    cases = signals.scenes()
    if saved is not None:
        require(type(saved) is list and len(saved) == len(cases), "pr8b_inventory")
        for row in saved:
            require(type(row) is dict and "elapsed_ns" in row, "pr8b_inventory")
            probe._costs(row["elapsed_ns"])
    rows = []
    for i, (s, meta) in enumerate(zip(cases, bound["scenes"], strict=True)):
        waves = signals.channels(s)
        require(signals.hashes(waves) == meta["sha256"], "pr8b_signal")
        previous = None if saved is None else saved[i]["elapsed_ns"]
        pair = probe.evaluate(waves, i, replay=previous)
        require(signals.hashes(waves) == meta["sha256"], "pr8b_mutation")
        rows.append(dict(**meta, **pair))
    return dict(
        schema="nexa-synthetic-arrival-stress-v1",
        production_authorized_by_report=False,
        plan_sha256=sha(encode(bound)),
        plan={k: v for k, v in bound.items() if k != "scenes"},
        rows=rows,
        summary=score.summarize(rows),
    )


@contextmanager
def _sealed(output, pin):
    require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "pr8b_seal")
    files = _Files()
    try:
        # bind requires a canonical path outside Git and one regular file.
        # Pin its inode and ctime before checking mode and opening for read.
        entry = files.bind(output, pin)
        require(stat.S_IMODE(entry.st_mode) == 0o600, "pr8b_seal")
        raw = files.read(output, pin)
    except (OSError, RuntimeError, ValueError, exp.Invalid):
        raise exp.Invalid("pr8b_seal") from None
    yield raw
    try:
        files.verify()
        # _Files pins ctime. Also check permissions explicitly on filesystems
        # where consecutive metadata changes can share the same timestamp.
        require(stat.S_IMODE(files.bind(output, pin).st_mode) == 0o600, "pr8b_seal")
    except (OSError, RuntimeError, ValueError, exp.Invalid):
        raise exp.Invalid("pr8b_seal") from None


def _location(output, *, creating):
    require(
        isinstance(output, Path)
        and output.is_absolute()
        and "\x00" not in str(output)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name),
        "pr8b_location",
    )
    try:
        # Check the directory before probing the leaf. A forbidden directory
        # must give the same result even when the leaf is a link out of Git.
        require(output.parent == exp.outside(output.parent), "pr8b_location")
        if creating:
            require(
                output == exp.outside(output)
                and output.parent.is_dir()
                and not os.path.lexists(output),
                "pr8b_location",
            )
    except (OSError, RuntimeError, ValueError):
        raise exp.Invalid("pr8b_location") from None


def run(output, *, preflight=False, verify=None):
    require(
        type(preflight) is bool and not (preflight and verify is not None), "pr8b_mode"
    )
    _location(output, creating=verify is None)
    if verify is not None:
        with _sealed(output, verify) as raw:
            try:
                doc = parse(raw)
            except (ValueError, RecursionError, exp.Invalid):
                raise exp.Invalid("pr8b_json") from None
            bound = plan()
            pin = sha(encode(bound))
            require(
                doc.get("plan_sha256") == pin and type(doc.get("rows")) is list,
                "pr8b_plan",
            )
            require(encode(report(bound, doc["rows"])) == raw, "pr8b_replay")
            require(sha(encode(plan())) == pin, "pr8b_changed")
        return verify
    bound = plan()
    pin = sha(encode(bound))
    if preflight:
        return pin
    print("PR8B_PLAN", pin, file=sys.stderr, flush=True)
    raw = encode(report(bound))
    require(sha(encode(plan())) == pin, "pr8b_changed")
    publish(output, raw)
    return sha(raw)


def main(argv=None):
    p = exp.Parser(prog="arrival_stress.py", description=__doc__, allow_abbrev=False)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify", metavar="SHA256")
    args = p.parse_args(argv)
    try:
        digest = run(**vars(args))
    except exp.Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        print(
            "PR8B",
            code if type(code) is str and code in PUBLIC_ERRORS else "invalid",
            file=sys.stderr,
        )
        return 1
    except Exception:
        print("PR8B invalid", file=sys.stderr)
        return 1
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
