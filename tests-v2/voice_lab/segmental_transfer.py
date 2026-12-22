"""WK265. Measure the causal detector twice on complete synthetic inventories."""

from __future__ import annotations

import gc
import os
from pathlib import Path
import re
import resource
import sys
import time

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as stage
import segmental_evidence as ev
import wake_alignment_store as alignment

TIMING = "2a9f5a444150501000cdde919db47d664eaa66a453e1974246672bb91b3fd50d"
ORIGIN = "892e17c23135e1613eaf7e24185400c4f927f12b"
PLANS = {
    "SEGMENTAL_TRANSFER.md": "b420382da972afb217fb074cacf55dde122bb0c40c2147baa826b26350fdf444",
    "SEGMENTAL_NAME.md": "39a6dcde4b5cb2c48b2d7d0c69ddec909d10a32243a3cec4c3c7f954dae9f198",
    "SEGMENTAL_BA1.md": "2133db5a3efd47e0e5a64aaf8b1f86c2128923d3a93b6e79413653e62a2970ca",
    "SEGMENTAL_GRID.md": "2bee71100f53bfa3443e8b2933e553b2d465be30097b7f15767baf5b82daa9f0",
}
ARMS = ("segmental", "union")
ORDERS = ("forward", "reverse")
OUT = "wk265-transfer"
FILE = "summary.json"


def _pin(pin):
    return type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin) is not None


def _scope(root):
    stage.private(root, folder=True)
    require(
        Path.cwd() == exp.ROOT
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "HF_HUB_OFFLINE",
            )
        )
        and np.__version__ == "2.5.5"
        and all(exp.digest(exp.LAB / k) == v for k, v in PLANS.items()),
        "wk265_scope",
    )
    files = {p.name: exp.digest(p) for p in exp.LAB.glob("segmental_*.py")}
    require(
        all(
            "segmental_" + k + ".py" in files
            for k in ("transfer", "name", "evidence", "ba1", "grid")
        ),
        "wk265_sources",
    )
    return dict(
        local=files,
        recipe=PLANS,
        numpy=np.__version__,
        producer=exp.source(),
        alignment=dict(sha256=TIMING, git=ORIGIN),
    )


def _fit(root):
    import segmental_name

    for hold in (alignment.fit.model.HOLD, segmental_name.HOLD, ev.HOLD):
        require(
            type(hold) is tuple
            and all(type(group) is int for group in hold)
            and hold == (0, 7, 14, 21, 28, 35),
            "wk265_origin",
        )
    bank, spans, info = alignment.load(root, TIMING, ORIGIN)
    require(info["aligned"] == 3240, "wk265_origin")
    train, reserve = ev.partition(bank, spans)
    then = time.perf_counter_ns()
    model, report = segmental_name.fit(bank, spans)
    cost = time.perf_counter_ns() - then
    digest = model.fingerprint()
    require(
        _pin(digest)
        and report["model"]["sha256"] == digest
        and report["protocol_sha256"] == PLANS["SEGMENTAL_NAME.md"]
        and report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and report["independent_validation"] is False
        and report["train"] == len(train)
        and report["held"] == len(reserve)
        and report["calibration"]["cut"] == model.cut
        and report["calibration"]["controls"] == dict(n=972, crossings=0)
        and len(report["oof"]["folds"]) == 9
        and all((f["train"], f["test"]) == (1296, 324) for f in report["oof"]["folds"]),
        "wk265_fit",
    )
    quiet = np.frombuffer(bytes(ev.FRAME * 150 * 4), dtype=np.float32)
    require(ev._checked(model.scan(quiet), 150)[1] is None, "wk265_silence")
    return model, report, train, reserve, cost


def _reasons(v):
    require(
        type(v) is list
        and all(type(k) is str and 0 < len(k) <= 96 for k in v)
        and len(set(v)) == len(v),
        "wk265_reasons",
    )
    return v


def _validate(name, result):
    require(
        result["synthetic_only"] is True
        and result["production_authorized_by_report"] is False
        and type(result["cases"]) is int
        and result["cases"] == ev.SIZES[name]
        and _pin(result["results_sha256"]),
        "wk265_bank",
    )
    if name == "reserve":
        _reasons(result["blockers"])
        return
    require(
        type(result["blockers"]) is dict and set(result["blockers"]) == set(ARMS),
        "wk265_arms",
    )
    for arm in ARMS:
        _reasons(result["blockers"][arm])
    if name in ("hf2", "wn4"):
        require(
            result["summary"]["arms"]["p12"]["timely_requests"]
            == (100 if name == "hf2" else 38),
            "wk265_parent",
        )
    else:
        require(
            {
                k: result["splits"][k]["requests"]["p12"]["timely"]
                for k in ("tune", "holdout")
            }
            == {"tune": 98, "holdout": 90},
            "wk265_parent",
        )


def _pass(root, reverse):
    import segmental_ba1
    import segmental_grid

    model, fit, train, held, fit_ns = _fit(root)
    groups, clocks, margins = {}, {}, {}
    inventories = {"train": train}
    for name in reversed(ev.SIZES) if reverse else ev.SIZES:
        observe = ev.Observer(model, reserve=name == "reserve")
        if name == "reserve":
            result = ev.reserve(held, observe, reverse)
        elif name == "ba1":
            result = segmental_ba1.evaluate(root, observe, reverse)
        else:
            result = segmental_grid.evaluate(root, name, observe, reverse)
        _validate(name, result)
        margins[name], clocks[name] = observe.finish(name)
        groups[name] = result
        inventories[name] = observe.inventory
        require(model.fingerprint() == fit["model"]["sha256"], "wk265_mutated")
    evidence = dict(
        training=fit, margins=margins, groups=groups, overlap=ev.overlap(inventories)
    )
    cost = dict(
        fit_ns=fit_ns,
        groups=clocks,
        process_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return evidence, cost


def _slow(cost):
    require(
        type(cost) is dict
        and set(cost) == {"fit_ns", "groups", "process_peak_kib"}
        and all(
            type(cost[k]) is int and cost[k] > 0 for k in ("fit_ns", "process_peak_kib")
        )
        and set(cost["groups"]) == set(ev.SIZES),
        "wk265_resources",
    )
    slow = []
    for name in ev.SIZES:
        row = cost["groups"][name]
        require(set(row) == {"wave", "first_block", "slow"}, "wk265_clocks")
        overdue = False
        for k in ("wave", "first_block"):
            x = row[k]
            require(
                set(x) == {"first_ns", "warm_ns", "max_ns"}
                and set(x["warm_ns"]) == {"50", "95", "99"},
                "wk265_percentiles",
            )
            a, b, c = (x["warm_ns"][q] for q in ("50", "95", "99"))
            require(
                all(
                    type(v) is int and 0 < v < 2**63
                    for v in (a, b, c, x["first_ns"], x["max_ns"])
                )
                and a <= b <= c <= x["max_ns"]
                and x["first_ns"] <= x["max_ns"],
                "wk265_times",
            )
            overdue |= b > 80_000_000
        require(row["slow"] is overdue, "wk265_slow")
        if overdue:
            slow.append(name)
    return slow


def _summary(source, left, right, costs):
    require(
        encode(left) == encode(right) and set(costs) == set(ORDERS), "wk265_reversal"
    )
    groups = left["groups"]
    require(set(groups) == set(left["margins"]) == set(ev.SIZES), "wk265_grid")
    for name, data in groups.items():
        _validate(name, data)
        require(_pin(left["margins"][name]), "wk265_margins")
    slow = {order: _slow(costs[order]) for order in ORDERS}
    discard = {}
    for arm in ARMS:
        discard[arm] = bool(
            left["overlap"]["veto"]
            or groups["reserve"]["blockers"]
            or any(groups[k]["blockers"][arm] for k in ("ba1", "hf2", "wn4"))
            or any(slow.values())
        )
    return dict(
        schema="nexa-synthetic-segmental-transfer-v1",
        source=source,
        evidence=left,
        cost=costs,
        slow=slow,
        discard=discard,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        repeated=True,
    )


def _read(out, pin):
    stage.private(out, folder=True)
    require(_pin(pin) and {p.name for p in out.iterdir()} == {FILE}, "wk265_path")
    return stage.locked(out / FILE, pin)


def run(root, verify=None):
    """Rebuild every non-timing result even on verification of a pinned report."""
    identity = _scope(root)
    out = root / OUT
    expected = None
    if verify is None:
        require(not os.path.lexists(out), "wk265_exists")
    else:
        raw = _read(out, verify)
        expected = stage.record(raw, "wk265_json")
        require(
            encode(expected) == raw and expected["source"] == identity, "wk265_wire"
        )
    a, forward = _pass(root, False)
    gc.collect()
    b, reverse = _pass(root, True)
    require(_scope(root) == identity, "wk265_changed")
    summary = _summary(identity, a, b, dict(forward=forward, reverse=reverse))
    if expected is not None:
        # Clocks belong to the original two traversals. Do not
        # replace a slow measurement by one from a later reconstruction.
        require(
            _read(out, verify)
            == raw
            == encode(_summary(identity, a, b, expected["cost"])),
            "wk265_replay",
        )
        return verify
    raw = encode(summary)
    require(len(raw) <= stage.LIMIT, "wk265_size")
    stage.store_new(root, out, {FILE: raw})
    pin = sha(raw)
    require(_read(out, pin) == raw, "wk265_write")
    return pin


def main(argv=None):
    args = exp.Parser(description=__doc__, allow_abbrev=False)
    args.add_argument("root", type=Path)
    args.add_argument("--verify")
    ns = args.parse_args(argv)
    try:
        print(run(ns.root, ns.verify))
        return 0
    except (Exception, KeyboardInterrupt):
        print("wk265_invalid", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
