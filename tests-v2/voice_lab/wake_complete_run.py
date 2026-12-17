"""WN5. Compare complete synthetic utterances only after twin, sealed fits."""

from collections import defaultdict
import math
import os
from pathlib import Path
import re
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_address_run as initial
import wake_complete_fit as fit
import wake_complete_score as score

PLAN = "b6f834d956857a3d58f049f9ebb6e05f4ff65d39fe2b082882da3e83234d76d4"
PRODUCER = "7184cb29b9af6f5a1ea49a5a10f398e893cc4b73"
HELD = "5db0ca33138475cf4d5f331b89fbb161df050dfd25bad006ff296ed2238ac098"
OUTPUTS = ("wn5-transfer1.json", "wn5-transfer2.json")
COSTS = ("window", "features", "complete", "address")
TOTAL = 1536


def source():
    require(
        exp.digest(exp.LAB / "WAKE_COMPLETE_SCORE.md") == PLAN
        and fit.data.CUT == score.CUT == initial.score.CUT,
        "wn5r_plan",
    )
    return dict(
        plan=PLAN,
        fit=fit.source(),
        initial=initial.source(),
        files={
            name: exp.digest(exp.LAB / (name + ".py"))
            for name in ("wake_complete_score", "wake_complete_run")
        },
    )


def inputs(root):
    rows, trace = initial.score.inputs(root, HELD, initial.GENERATOR)
    old = initial.score.old.ai
    raw = old.cache.read(root / old.BANK, "manifest.jsonl", old.MANIFEST)
    cases = iter(old.live.stream.mapping(raw).values())
    for b, r, pcm in rows:
        if b == "ba15":
            c = next(cases)
            require(
                (c["category"], c["profile"], c["voice_index"], c["item"], c["samples"])
                == (r["category"], r["profile"], r["voice"], r["item"], len(pcm) // 2)
                and old.cache.read(root / old.BANK, c["id"] + ".wav", c["sha256"])[44:]
                == pcm,
                "wn5r_ba15",
            )
            r.update(onset=c["onset"], end=c["end"])
    require(next(cases, None) is None and len(rows) == TOTAL, "wn5r_rows")
    return rows, trace


def _cost(cost, ready):
    require(
        type(cost) is dict
        and cost.keys() == {*COSTS, "rss_kib"}
        and type(cost["rss_kib"]) is int
        and cost["rss_kib"] > 0,
        "wn5r_cost",
    )
    require(type(ready) is int and 0 <= ready <= TOTAL, "wn5r_ready")
    for name in COSTS:
        d = cost[name]
        n = ready if name in ("complete", "features") else TOTAL
        require(
            type(d) is dict
            and d.keys() == {"n", "p50", "p95", "p99"}
            and type(d["n"]) is int
            and d["n"] == n,
            "wn5r_n",
        )
        q = [d[k] for k in ("p50", "p95", "p99")]
        require(
            (
                all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in q)
                and q == sorted(q)
            )
            if n
            else q == [None] * 3,
            "wn5r_quantile",
        )


def _measure(engine, rows, exposures, windows, complete, address, reverse):
    groups = {k: [] for k in score.BENCHES}
    costs = defaultdict(list)
    ready = 0

    def timed(key, fn, *args):
        t = time.perf_counter_ns()
        result = fn(*args)
        costs[key].append((time.perf_counter_ns() - t) / 1e6)
        return result

    for bench, row, raw in reversed(rows) if reverse else rows:
        pin = sha(raw)
        require(pin not in exposures, "wn5r_overlap")
        tr, x = timed("window", score.window.window, engine, raw)
        p = None
        if x is not None:
            ready += 1
            require(
                sha(x.astype("<f4", copy=False).tobytes()) not in windows, "wn5r_slice"
            )
            feature = timed("features", fit.data.features, x)
            p = timed("complete", complete, feature)
            fit.data.decision(p)
        f, probs = timed("address", address, raw)
        require(f == tr["first"], "wn5r_first")
        groups[bench].append(
            dict(row, trace=tr, probs=p, address=probs, pcm_sha256=pin)
        )
    if reverse:
        for seq in groups.values():
            seq.reverse()
    return groups, ready, {k: measure.percentiles(costs[k]) for k in COSTS}


def result(root, torch, idx, bank, weights):
    require(type(idx) is int and idx in (1, 2), "wn5r_index")
    before = source()
    (net, params), exposed, windows = fit.verified(
        torch, root, fit.pin(weights), PRODUCER, fit.pin(bank), replica=idx
    )
    nets, seen = initial.fit.verified(
        torch, root, initial.FIT, initial.PRODUCER, replica=idx
    )
    require(seen <= exposed, "wn5r_base")
    rows, trace = inputs(root)
    engine = initial.score.front.engine(root)

    def complete(feature):
        return fit.model.classify(torch, net, params, feature)

    def address(raw):
        f, x = initial.score.front.window(engine, raw)
        out = dict.fromkeys(initial.score.ARMS)
        if x is not None:
            feature = initial.score.front.features(x)
            for arm in reversed(initial.score.ARMS) if idx == 2 else initial.score.ARMS:
                scale, head = nets[arm]
                out[arm] = initial.fit.model.classify(torch, head, scale, feature)
        return f, out

    groups, ready, cost = _measure(
        engine, rows, exposed, windows, complete, address, idx == 2
    )
    report = score.summarize(groups)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost["rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
    _cost(cost, ready)
    for name in initial.score.held.OUTPUTS:
        store.locked(root / name / initial.score.held.MANIFEST, HELD)
    require(
        source() == before
        and fit.files(root, 1, weights) == fit.files(root, 2, weights)
        and initial.fit.files(root, 1, initial.FIT)
        == initial.fit.files(root, 2, initial.FIT)
        and exp.digest(root / "assets/models/vad/silero_vad.onnx")
        == before["fit"]["base"]["vad"],
        "wn5r_drift",
    )
    return dict(
        schema="nexa-synthetic-wn5-transfer-v1",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        git=exp.source()["git"],
        source=before,
        weights=weights,
        producer=PRODUCER,
        bank=bank,
        held=HELD,
        wn1_trace=trace,
        wn4=initial.FIT,
        replica=idx,
        ready=ready,
        performance=cost,
        observations=groups,
        **report,
    )


def compare(reports):
    require(
        len(reports) == 2 and [r["replica"] for r in reports] == [1, 2], "wn5r_series"
    )
    a, b = [
        encode({k: v for k, v in r.items() if k not in ("replica", "performance")})
        for r in reports
    ]
    arms = {}
    for key in score.ARMS:
        issues = {issue for r in reports for issue in r["arms"][key]["blockers"]}
        if a != b:
            issues.add("order_changed")
        arms[key] = dict(discard=bool(issues), blockers=sorted(issues))
    return dict(changed=a != b, arms=arms, production_authorized=False)


def verify(root, torch, pins, bank, weights):
    reports = []
    require(type(pins) is list and len(pins) == 2, "wn5r_pins")
    for i, (name, pin) in enumerate(zip(OUTPUTS, pins, strict=True), 1):
        raw = store.locked(root / name, fit.pin(pin))
        r = store.record(raw, "wn5r_read")
        require(
            type(r) is dict and r.get("replica") == i and encode(r) == raw, "wn5r_order"
        )
        reports.append(r)
    for i, r in enumerate(reports, 1):
        rebuilt = result(root, torch, i, bank, weights)
        _cost(r["performance"], rebuilt["ready"])
        rebuilt["performance"] = r["performance"]
        require(encode(rebuilt) == encode(r), "wn5r_rebuild")
    for name, pin in zip(OUTPUTS, pins, strict=True):
        store.locked(root / name, pin)
    return compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--bank", required=True)
    p.add_argument("--weights", required=True)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        bank, weights = fit.pin(args.bank), fit.pin(args.weights)
        torch = fit.base.runtime()
        if args.verify is None:
            path = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(path), "wn5r_occupied")
            raw = encode(result(args.root, torch, args.replica, bank, weights))
            require(len(raw) <= store.LIMIT, "wn5r_size")
            store.publish(path, raw)
            require(store.locked(path, sha(raw)) == raw, "wn5r_output")
            print(sha(raw))
        else:
            print(
                encode(verify(args.root, torch, args.verify, bank, weights))
                .decode()
                .strip()
            )
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and re.fullmatch(
            "wn5[a-z]?_[a-z0-9_]{1,40}", str(e)
        )
        print(str(e) if safe else "wn5r_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
