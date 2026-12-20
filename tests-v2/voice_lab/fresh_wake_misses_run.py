"""WT129-U. Rebuild the synthetic VD86 and FT97 receipts before summarizing."""

from collections import Counter
import math
import os
from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
import fresh_wake_misses as metric
from hybrid_run import encode, sha
import onset_evidence as onset
import profile_stage as store
import voice_design_bank as bank


FT97_PIN = "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
PLAN = "8284162a3503a827bcf762ca6d11473f3b31fc7221ddb650a6ea906bd0ed6b08"
METRIC = "1688eae4324493f064c41fe3d1640d08fbb0111d54db3d4a048f2cf861febbf3"
OUT = "wt129-vd86"
FLAGS = dict(
    synthetic_only=True,
    physical_actions_measured=False,
    functional_success_measured=False,
    independent_validation=False,
    production_authorized_by_report=False,
)


def _source():
    # FT97 and VD86 already seal their respective reconstruction dependencies.
    # Pin the extra scoring layer by content, independently of checkout path.
    require(
        Path(__file__).resolve() == exp.LAB / "fresh_wake_misses_run.py"
        and Path(metric.__file__).resolve() == exp.LAB / "fresh_wake_misses.py"
        and exp.digest(exp.LAB / "FRESH_WAKE_MISSES.md") == PLAN,
        "wt129_plan",
    )
    files = {
        name: exp.digest(exp.LAB / (name + ".py"))
        for name in (
            "fresh_wake_misses_run",
            "fresh_wake_misses",
            "fresh_prefix",
            "prefix_geometry",
            "fresh_detection",
            "fresh_measure",
            "onset_evidence",
            "wake_onset_gate",
            "profile_stage",
            "voice_design_bank",
            "experiment",
            "hybrid_run",
        )
    }
    require(files["fresh_wake_misses"] == METRIC, "wt129_metric")
    return dict(
        plan_sha256=PLAN,
        files=files,
        python=list(sys.version_info[:3]),
        numpy=np.__version__,
    )


def _numeric(value, shape):
    # The empty cell fixes every key, including keys in empty timing groups.
    if type(shape) is dict:
        return (
            type(value) is dict
            and value.keys() == shape.keys()
            and all(_numeric(value[k], item) for k, item in shape.items())
        )
    if shape is None:
        return value is None or (type(value) in (float, int) and math.isfinite(value))
    return type(value) is int and value >= 0


def _check(result, slots, native, proof):
    header = dict(
        schema="nexa-synthetic-wt129c-v1",
        **FLAGS,
        slots=1536,
        readable=native["readable"],
        matrix_sha256=native["matrix_sha256"],
        primary_threshold=native["primary_threshold"],
        secondary_threshold=native["secondary_threshold"],
        primary_grid=dict(
            p20=0.20000000298023224, p30=0.30000001192092896, p40=0.4000000059604645
        ),
    )
    require(
        type(result) is dict
        and result.keys() == header.keys() | {"groups"}
        and encode({k: result[k] for k in header}) == encode(header)
        and native["repeats_match"] is True
        and len(slots) == native["slots"] == 1536,
        "wt129_header",
    )
    expected = Counter()
    for case, _, marks in slots:
        expected.update(metric.fresh_prefix._groups(case, marks))
        role = "requests" if case["request"] else "controls"
        expected[f"profile/{marks['profile']}/{role}"] += 1
    groups = result["groups"]
    require(type(groups) is dict and groups.keys() == expected.keys(), "wt129_groups")
    shape = metric._group([])
    for name, cell in groups.items():
        require(
            _numeric(cell, shape)
            and sum(cell["stages"].values()) == cell["slots"] == expected[name]
            and cell["stages"]["unavailable"] + cell["readable"] == cell["slots"]
            and cell["unpublished_readable"] + cell["stages"]["published"]
            == cell["readable"],
            "wt129_cell",
        )
    for name, old in native["groups"].items():
        cell = groups[name]
        require(
            cell["readable"] == old["readable"]
            and cell["stages"]["published"] == old["counts"]["published"]
            and cell["primary_sensitivity"]["p40"]["crossed"]
            == old["counts"]["primary_crossing"],
            "wt129_native",
        )
    for name, old in (
        ("all", "all"),
        ("requests", "request"),
        ("controls", "control"),
        ("off_literal", "off_literal"),
    ):
        cell = groups[name]
        prior = proof["groups"][old]
        require(
            all(
                sum(counts.values()) == prior["crossing"].get(path, 0)
                for path, counts in cell["by_crossing"].items()
            )
            and cell["unpublished_flags"]["ft97_eligible"] == prior["eligible"]
            and cell["unpublished_flags"]["ft97_opportunity"] == prior["opportunities"],
            "wt129_ft97",
        )


def _run(root, pin, verify):
    require(isinstance(root, Path) and bank._pin(pin) == FT97_PIN, "wt129_pin")
    state = store.private(root, folder=True)
    out = root / OUT
    if verify is not None:
        prior = onset._sealed(out, bank._pin(verify))
    else:
        require(not os.path.lexists(out), "wt129_exists")

    folder = root / "ft97-vd86"
    original = onset._sealed(folder, pin)
    index = store.record(original[1], "wt129_index")
    baseline = bank._pin(index["seal"])
    # Order is fixed by the two schedules, never by JSON object iteration.
    names = [name + ".jsonl" for name in onset.SUITES["vd86"][1]]
    require(
        type(index["activity"]) is dict and index["activity"].keys() == set(names),
        "wt129_activity",
    )
    activity = [bank._pin(index["activity"][name]) for name in names]
    vd86, stamp, raw, pins = onset._input(root, "vd86", baseline)

    def snapshot():
        return onset._snapshot(root, "vd86", state, pins), _source()

    before = snapshot()

    def unchanged():
        require(
            before == snapshot()
            and original == onset._sealed(folder, pin)
            and (stamp, raw) == onset._sealed(vd86, baseline),
            "wt129_changed",
        )

    slots, events, observations, proof = onset.verified(
        root, "vd86", baseline, activity, verify=pin
    )
    require(encode(proof) == original[1], "wt129_proof")
    native = store.record(raw, "wt129_native")
    result = metric.report(slots, events, observations)
    _check(result, slots, native["result"], proof)
    body = encode(
        dict(
            schema="nexa-synthetic-wt129-v1",
            suite="vd86",
            **FLAGS,
            binary_identity_verified=False,
            ft97=pin,
            vd86=baseline,
            activity=dict(zip(onset.fresh.ORDERS, activity, strict=True)),
            executables_declared_by_launcher=dict(
                vd86=native["executable_declared_by_launcher"],
                ft97=proof["executable_declared_by_launcher"],
            ),
            source=before[1],
            result=result,
        )
    )
    require(len(body) < store.LIMIT, "wt129_size")
    unchanged()
    if verify is None:
        store.store_new(root, out, {onset.SUMMARY: body})
        verify = sha(body)
        prior = onset._sealed(out, verify)
    require(prior[1] == body and prior == onset._sealed(out, verify), "wt129_report")
    unchanged()
    require(bank._snapshot(out) == prior[0], "wt129_changed")
    return verify


def evaluate(root: Path, pin, verify=None):
    """Create once or revalidate the complete result without writing."""
    try:
        return _run(root, pin, verify)
    except (*onset.prefix.capture.BAD, OSError, RuntimeError):
        raise Invalid("wt129_inputs") from None


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    try:
        require(
            type(args) in (list, tuple)
            and (len(args) == 2 or (len(args) == 4 and args[2] == "--verify"))
            and all(type(a) is str and a for a in args),
            "wt129_args",
        )
        print(evaluate(Path(args[0]), args[1], args[3] if len(args) == 4 else None))
    except (Invalid, OSError):
        print("WT129-U invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
