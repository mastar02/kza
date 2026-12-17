"""WN6. Transfer the frozen posterior model against both verified WN5 passes."""

import os
from pathlib import Path
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_complete_run as old
import wake_posterior_fit as fit
import wake_posterior_pairs as pairs


PRODUCER = "571a80bca885a08d6403369fd608c938dfa32d6f"
BASELINE = "51c69c3fd39279bdea06e0a0861e1b98e04cea1d"
WEIGHTS = "2d88a829821872356a7eeb0923c96a6369af42a4b33c73c221626924288557dc"
REFERENCES = (
    "ab18592ffa96dff824108d8a14b99a5da08fc0f229fa7c13672c66ab22573467",
    "b485fdd6a36f8db2fd921fd127a2c32736020306fb525ef0072c52fc1320cb05",
)
PLAN = "cec3ab7a108fa43acc9869a44907a24fdd1fba978eb625b3847d65bcd669e6ac"
PAIRS = "c65d38a9acd45a71ad8cfbb0e94872119dad26699c66517120f4a846f4057a5d"
OUTPUTS = ("wn6-transfer1.json", "wn6-transfer2.json")


def source():
    require(
        exp.digest(exp.LAB / "WAKE_POSTERIOR_PAIRS.md") == PLAN
        and exp.digest(exp.LAB / "wake_posterior_pairs.py") == PAIRS
        and pairs.score is old.score
        and old.fit is fit.cache.old
        and old.COSTS == ("window", "features", "complete", "address"),
        "wn6r_plan",
    )
    return dict(
        plan=PLAN,
        pairs=PAIRS,
        old=old.source(),
        fit=fit.source(),
        transfer=exp.digest(exp.LAB / "wake_posterior_run.py"),
    )


def _baseline(root, idx, prior):
    # Frozen digests of two WN5 transfers already rebuilt with --verify.
    # Do not read a caller-selected alternative or trust its flags alone.
    rows = []
    for n, (name, pin) in enumerate(zip(old.OUTPUTS, REFERENCES, strict=True), 1):
        raw = store.locked(root / name, pin)
        r = store.record(raw, "wn6r_prior")
        require(
            type(r) is dict
            and encode(r) == raw
            and r.get("schema") == "nexa-synthetic-wn5-transfer-v1"
            and r.get("synthetic_only") is True
            and r.get("independent_validation") is False
            and r.get("production_authorized") is False
            and type(r.get("replica")) is int
            and r["replica"] == n
            and r.get("git") == BASELINE
            and r.get("weights") == WEIGHTS
            and r.get("bank") == fit.cache.BANK
            and r.get("held") == old.HELD
            and r.get("wn4") == old.initial.FIT
            and r.get("producer") == old.PRODUCER
            and encode(r.get("source")) == encode(prior)
            and sha(encode(r["observations"])) == r["wave_results_sha256"],
            "wn6r_reference",
        )
        old._cost(r["performance"], r["ready"])
        rows.append(r)
    require(not old.compare(rows)["changed"], "wn6r_repeat")
    return rows[idx - 1]


def infer(torch, model, session, clip, costs):
    start = time.perf_counter_ns()
    z = fit.cache.posterior(session, clip)
    encoded = time.perf_counter_ns()
    p = fit.model.classify(torch, *model, z)
    stop = time.perf_counter_ns()
    old.fit.data.decision(p)
    costs["features"].append((encoded - start) / 1e6)
    costs["complete"].append((stop - encoded) / 1e6)
    return p


def _measure(torch, model, session, engine, nets, rows, exposed, windows, reverse):
    groups = {k: [] for k in pairs.BENCHES}
    costs = {k: [] for k in old.COSTS}
    front = old.initial.score.front
    order = old.initial.score.ARMS
    ready = 0
    for bench, row, raw in reversed(rows) if reverse else rows:
        pin = sha(raw)
        require(pin not in exposed, "wn6r_overlap")
        start = time.perf_counter_ns()
        trace, clip = old.score.window.window(engine, raw)
        costs["window"].append((time.perf_counter_ns() - start) / 1e6)
        p = None
        if clip is not None:
            require(
                sha(clip.astype("<f4", copy=False).tobytes()) not in windows,
                "wn6r_slice",
            )
            ready += 1
            p = infer(torch, model, session, clip, costs)
        start = time.perf_counter_ns()
        first, prefix = front.window(engine, raw)
        require(first == trace["first"], "wn6r_first")
        address = dict.fromkeys(order)
        if prefix is not None:
            features = front.features(prefix)
            for a in reversed(order) if reverse else order:
                scale, head = nets[a]
                address[a] = old.initial.fit.model.classify(
                    torch, head, scale, features
                )
        costs["address"].append((time.perf_counter_ns() - start) / 1e6)
        groups[bench].append(
            dict(row, trace=trace, probs=p, address=address, pcm_sha256=pin)
        )
    if reverse:
        for bank in groups.values():
            bank.reverse()
    return groups, ready, {k: measure.percentiles(v) for k, v in costs.items()}


def result(root, torch, idx, receipts, weights):
    require(type(idx) is int and idx in (1, 2), "wn6r_replica")
    checkout, before = exp.source(), source()
    baseline = _baseline(root, idx, before["old"])
    model, exposed, windows = fit.verified(
        torch, root, receipts, weights, PRODUCER, replica=idx
    )
    base = old.initial
    nets, seen = base.fit.verified(torch, root, base.FIT, base.PRODUCER, replica=idx)
    require(seen <= exposed, "wn6r_exposures")
    rows, trace = old.inputs(root)
    require(encode(trace) == encode(baseline["wn1_trace"]), "wn6r_wn1")
    engine = base.score.front.engine(root)
    session, runtime = fit.cache.engine(root)
    groups, ready, cost = _measure(
        torch, model, session, engine, nets, rows, exposed, windows, idx == 2
    )
    report = pairs.compare(baseline["observations"], groups)
    require(
        ready == baseline["ready"]
        and all(baseline[k] == v for k, v in report["before"].items())
        and sha(encode(groups)) == report["after"]["wave_results_sha256"],
        "wn6r_summary",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost["rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
    old._cost(cost, ready)
    for name in base.score.held.OUTPUTS:
        store.locked(root / name / base.score.held.MANIFEST, old.HELD)
    for name, pin in zip(old.OUTPUTS, REFERENCES, strict=True):
        store.locked(root / name, pin)
    fit._unchanged(root, receipts, before["fit"])
    require(
        fit.files(root, 1, weights) == fit.files(root, 2, weights)
        and base.fit.files(root, 1, base.FIT) == base.fit.files(root, 2, base.FIT)
        and source() == before
        and checkout == exp.source(),
        "wn6r_changed",
    )
    return dict(
        schema="nexa-synthetic-wn6-transfer-v1",
        production_authorized=False,
        independent_validation=False,
        synthetic_only=True,
        git=checkout["git"],
        source=before,
        producer=PRODUCER,
        runtime=runtime,
        weights=weights,
        cache=receipts,
        wn5=REFERENCES,
        wn1_trace=trace,
        replica=idx,
        ready=ready,
        performance=cost,
        observations=groups,
        pairs=report,
        arms={
            k: dict(blockers=r["blockers"], discard=r["discard"])
            for k, r in report["arms"].items()
        },
    )


def verify(root, torch, pins, receipts, weights):
    reports = []
    pins = fit.pins(pins)
    for i, (name, pin) in enumerate(zip(OUTPUTS, pins, strict=True), 1):
        raw = store.locked(root / name, pin)
        r = store.record(raw, "wn6r_read")
        require(
            type(r) is dict and r.get("replica") == i and encode(r) == raw, "wn6r_index"
        )
        reports.append(r)
    for i, r in enumerate(reports, 1):
        rebuilt = result(root, torch, i, receipts, weights)
        old._cost(r["performance"], rebuilt["ready"])
        # The receipt seals the original wall clock and RSS. A separate run
        # can check their schema and population, never reproduce their values.
        rebuilt["performance"] = r["performance"]
        require(encode(rebuilt) == encode(r), "wn6r_rebuild")
    for name, pin in zip(OUTPUTS, pins, strict=True):
        store.locked(root / name, pin)
    return old.compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--cache", nargs=2, required=True)
    p.add_argument("--weights", required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        receipts, weights = fit.pins(args.cache), old.fit.pin(args.weights)
        torch = old.fit.base.runtime()
        if args.verify is not None:
            print(
                encode(verify(args.root, torch, args.verify, receipts, weights))
                .decode()
                .strip()
            )
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn6r_occupied")
            raw = encode(result(args.root, torch, args.replica, receipts, weights))
            require(len(raw) <= store.LIMIT, "wn6r_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn6r_output")
            print(sha(raw))
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and str(e) in {
            "wn6r_occupied",
            "wn6r_rebuild",
            "wn6r_reference",
            "wn6r_changed",
            "wn6r_repeat",
            "wn6r_summary",
            "wn6r_wn1",
            "wn6r_overlap",
            "wn6r_slice",
            "wn6r_exposures",
            "wn6r_first",
            "wn6p_drift",
            "wn6r_size",
        }
        print(str(e) if safe else "wn6r_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
