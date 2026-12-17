"""WN4. Compare two frozen acoustic candidates without callers or home state."""

import math
import os
from pathlib import Path
import re
import resource
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_address_fit as fit
import wake_address_score as score
from wake_sequence_run import source as old_source

FIT = "45d86095aa1cdf0226fa41473cfc76e43f35806dceea7419a0aff00d631d3149"
PRODUCER = "7bb9094da91c415d50a27fea35e9499a446e6534"
GENERATOR = "3dee23213f5716f84f08a25214fd53bde2636248"
OUTPUTS = ("wn4-transfer1.json", "wn4-transfer2.json")


def source():
    return dict(
        fit=fit.source(),
        bank=score.held._source(),
        proof=old_source()["files"],
        files={
            k: exp.digest(exp.LAB / (k + ".py"))
            for k in ("wake_address_score", "wake_address_run")
        },
    )


def _pin(value):
    require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "wn4_pin")


def _check(cost, ready):
    require(
        type(cost) is dict and set(cost) == {"vad", "features", "rss_kib", *score.ARMS},
        "wn4_cost",
    )
    require(type(cost["rss_kib"]) is int and cost["rss_kib"] > 0, "wn4_rss")
    for k in ("vad", "features", *score.ARMS):
        obj = cost[k]
        require(
            type(obj) is dict
            and set(obj) == {"n", "p50", "p95", "p99"}
            and type(obj["n"]) is int
            and obj["n"] == (1536 if k == "vad" else ready),
            "wn4_time",
        )
        qs = [obj[f"p{x}"] for x in (50, 95, 99)]
        require(
            all(type(q) in (int, float) and math.isfinite(q) and q >= 0 for q in qs)
            and qs == sorted(qs),
            "wn4_time",
        )


def result(root, torch, idx, held):
    require(type(idx) is int and idx in (1, 2), "wn4_order")
    _pin(held)
    before = source()
    nets, exposures = fit.verified(torch, root, FIT, PRODUCER, replica=idx)
    rows, trace = score.inputs(root, held, GENERATOR)
    engine = score.front.engine(root)

    def judge(arm, x):
        params, net = nets[arm]
        return fit.model.classify(torch, net, params, x)

    report, cost = score.measure_calls(engine, rows, exposures, judge, idx == 2)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost["rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
    _check(cost, report["ready"])
    for name in score.held.OUTPUTS:
        store.locked(root / name / score.held.MANIFEST, held)
    require(
        source() == before
        and fit.files(root, 1, FIT) == fit.files(root, 2, FIT)
        and exp.digest(root / "assets/models/vad/silero_vad.onnx")
        == score.front.hf.VAD,
        "wn4_changed",
    )
    return dict(
        schema="nexa-synthetic-wn4-transfer-v2",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        source=before,
        fit_sha256=FIT,
        fit_git=PRODUCER,
        bank_sha256=held,
        bank_git=GENERATOR,
        wn1_sha256=score.old.WN1_PIN,
        wn1_decisions=trace,
        replica=idx,
        performance=cost,
        **report,
    )


def compare(reports):
    require(
        len(reports) == 2 and [r["replica"] for r in reports] == [1, 2], "wn4_reports"
    )
    shared = [
        {k: v for k, v in r.items() if k not in ("replica", "performance")}
        for r in reports
    ]
    changed = encode(shared[0]) != encode(shared[1])
    decisions = {}
    for arm in score.ARMS:
        issues = set()
        for item in reports:
            issues.update(item["arms"][arm]["blockers"])
        if changed:
            issues.add("order_changed")
        decisions[arm] = dict(discard=bool(issues), blockers=sorted(issues))
    return dict(arms=decisions, changed=changed, production_authorized=False)


def verify(root, torch, pins, held):
    require(type(pins) in (tuple, list) and len(pins) == len(OUTPUTS), "wn4_pins")
    reports = []
    for i, (name, pin) in enumerate(zip(OUTPUTS, pins, strict=True), 1):
        _pin(pin)
        raw = store.locked(root / name, pin)
        item = store.record(raw, "wn4_record")
        require(
            type(item) is dict and item.get("replica") == i and encode(item) == raw,
            "wn4_report_order",
        )
        reports.append(item)
    for i, item in enumerate(reports, 1):
        observed = result(root, torch, i, held)
        _check(item["performance"], observed["ready"])
        observed["performance"] = item["performance"]
        require(encode(observed) == encode(item), "wn4_rebuild")
    for name, pin in zip(OUTPUTS, pins, strict=True):
        store.locked(root / name, pin)
    return compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--held", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replica", type=int, choices=(1, 2))
    mode.add_argument("--verify", nargs=2)
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        torch = fit.base.runtime()
        store.private(a.root, folder=True)
        _pin(a.held)
        if a.verify is not None:
            print(encode(verify(a.root, torch, a.verify, a.held)).decode().strip())
            return 0
        out = a.root / OUTPUTS[a.replica - 1]
        require(not os.path.lexists(out), "wn4_occupied")
        identity = exp.source()
        raw = encode(result(a.root, torch, a.replica, a.held))
        require(exp.source() == identity, "wn4_identity")
        store.publish(out, raw)
        store.locked(out, sha(raw))
        print(sha(raw))
    except (Exception, KeyboardInterrupt) as exc:
        msg = (
            str(exc)
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("wn4[a-z]?_[a-z0-9_]{1,40}", str(exc))
            else "wn4_failure"
        )
        print(msg, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
