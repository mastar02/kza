"""WN7. Verify paired direction decisions on frozen FJ1 signals, without a house."""

import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
import function_journey as fj
from hybrid_run import encode, sha
import measure
import profile_stage as store
import wake_journey_score as score
import wake_posterior_run as wn6


PLAN = "1af11477c1806a63dce831945c2118765fdb5ed70a5ed137a4bb77fbfa110cae"
CONTRACT = "1a7c91d369db83934aad8e8001accf00eba02cddac6496cb671b9f919f613c2b"
SCORE = "0f5ce9ece44b361496874308cea65b7927cd7421422c42894d1c53100e73545e"
MATRIX = "51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d"
TOTAL = 1204
OUTPUTS = ("wn7-transfer1.json", "wn7-transfer2.json")
STAGES = ("window", "mel", "baseline", "features", "complete")


def source():
    require(
        exp.digest(exp.LAB / "WAKE_JOURNEY.md") == PLAN
        and exp.digest(exp.LAB / "WAKE_JOURNEY_SCORE.md") == CONTRACT
        and exp.digest(exp.LAB / "wake_journey_score.py") == SCORE
        and wn6.pairs == score.pairs
        and fj == score.fj,
        "wn7_plan",
    )
    return dict(
        plan=PLAN,
        contract=CONTRACT,
        score=SCORE,
        prior=wn6.source(),
        files={
            name: exp.digest(exp.LAB / (name + ".py"))
            for name in (
                "wake_journey_run",
                "function_journey",
                "function_journey_types",
                "boundary_trace",
                "sherpa_inputs",
                "ctc_crops",
                "transition_score",
                "corpus",
                "hybrid_run",
                "experiment",
            )
        },
    )


def _bank(root):
    store.private(root, folder=True)
    cases, info = fj.load(root)
    require(info["matrix_sha256"] == MATRIX and info["waves"] == TOTAL, "wn7_bank")
    score._population(cases)
    return cases


def _pcm(root, c, files):
    # Same canonical RIFF inputs as FJ1, with the SHA checked on this snapshot.
    wav = files.read(root / c["split"] / (c["id"] + ".wav"), c["sha256"])
    require(
        wav[:4] == b"RIFF"
        and wav[8:16] == b"WAVEfmt "
        and wav[36:40] == b"data"
        and len(wav) == 44 + 2 * c["samples"]
        and int.from_bytes(wav[40:44], "little") == 2 * c["samples"],
        "wn7_pcm",
    )
    return wav[44:]


def _signals(root, cases, reverse, exposed, windows, costs):
    engine = wn6.old.initial.score.front.engine(root)
    files = fj.files._Files()
    seen = set()
    for key in reversed(cases) if reverse else cases:
        raw = _pcm(root, cases[key], files)
        pin = sha(raw)
        require(pin not in seen and pin not in exposed, "wn7_overlap")
        seen.add(pin)
        t = time.perf_counter_ns()
        trace, clip = wn6.old.score.window.window(engine, raw)
        costs["window"].append((time.perf_counter_ns() - t) / 1e6)
        require(
            wn6.old.score._trace(trace) * 1280 == cases[key]["samples"]
            and (trace["result"] == "closed") == (clip is not None),
            "wn7_trace",
        )
        mark = None
        if clip is not None:
            mark = sha(clip.astype("<f4", copy=False).tobytes())
            require(mark not in windows, "wn7_slice")
            clip.setflags(write=False)
        yield dict(id=key, pcm_sha256=pin, trace=trace), clip
        if clip is not None:
            require(
                mark == sha(clip.astype("<f4", copy=False).tobytes()), "wn7_mutation"
            )
    files.verify()


def _inventory(rows):
    return sha(encode([{k: r[k] for k in ("id", "trace", "pcm_sha256")} for r in rows]))


def preflight(root):
    before, git = source(), exp.source()
    cases = _bank(root)
    rows = [
        row for row, _ in _signals(root, cases, False, set(), set(), dict(window=[]))
    ]
    require(
        cases == _bank(root) and source() == before and git == exp.source(),
        "wn7_change",
    )
    return dict(
        waves=len(rows),
        closed=sum(r["trace"]["result"] == "closed" for r in rows),
        inventory=_inventory(rows),
        matrix=MATRIX,
    )


def _cost(cost, ready):
    require(
        type(ready) is int
        and 0 <= ready <= TOTAL
        and type(cost) is dict
        and cost.keys() == {*STAGES, "rss_kib"}
        and type(cost["rss_kib"]) is int
        and cost["rss_kib"] > 0,
        "wn7_cost",
    )
    for k in STAGES:
        row = cost[k]
        n = TOTAL if k == "window" else ready
        require(
            type(row) is dict
            and row.keys() == {"n", "p50", "p95", "p99"}
            and type(row["n"]) is int
            and row["n"] == n,
            "wn7_count",
        )
        q = [row[p] for p in ("p50", "p95", "p99")]
        require(
            (
                all(type(z) in (int, float) and 0 <= z and math.isfinite(z) for z in q)
                and q == sorted(q)
            )
            if n
            else q == [None] * 3,
            "wn7_elapsed",
        )


def _baseline(torch, model, clip, costs):
    t = time.perf_counter_ns()
    feature = wn6.old.fit.data.features(clip)
    u = time.perf_counter_ns()
    p = wn6.old.fit.model.classify(torch, *model, feature)
    v = time.perf_counter_ns()
    wn6.old.fit.data.decision(p)
    costs["mel"].append((u - t) / 1e6)
    costs["baseline"].append((v - u) / 1e6)
    return p


def _predict(torch, models, session, rows, reverse, costs):
    results = []
    for row, clip in rows:
        a = b = None
        if clip is not None:
            if reverse:
                b = wn6.infer(torch, models[1], session, clip, costs)
            a = _baseline(torch, models[0], clip, costs)
            if not reverse:
                b = wn6.infer(torch, models[1], session, clip, costs)
        results.append(dict(row, wn5=a, wn6=b))
    if reverse:
        results.reverse()
    return results


def _nets(root, torch, i, pins, weights):
    a, exposed, windows = wn6.old.fit.verified(
        torch, root, wn6.WEIGHTS, wn6.old.PRODUCER, wn6.fit.cache.BANK, replica=i
    )
    b, other, cuts = wn6.fit.verified(
        torch, root, pins, weights, wn6.PRODUCER, replica=i
    )
    require(
        exposed == other and windows == cuts and exposed and windows, "wn7_training"
    )
    return (a, b), exposed, windows


def result(root, torch, i, pins, weights):
    require(type(i) is int and i in (1, 2), "wn7_replica")
    git, before = exp.source(), source()
    cases = _bank(root)
    models, exposed, windows = _nets(root, torch, i, pins, weights)
    session, runtime = wn6.fit.cache.engine(root)
    costs = {k: [] for k in STAGES}
    rows = _signals(root, cases, i == 2, exposed, windows, costs)
    obs = _predict(torch, models, session, rows, i == 2, costs=costs)
    report = score.summarize(cases, obs)
    ready = report["total"]["after"]["closed"]
    performance = {k: measure.percentiles(v) for k, v in costs.items()}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    performance["rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss
    _cost(performance, ready)
    wn6.fit._unchanged(root, pins, before["prior"]["fit"])
    require(
        wn6.old.fit.files(root, 1, wn6.WEIGHTS)
        == wn6.old.fit.files(root, 2, wn6.WEIGHTS)
        and wn6.fit.files(root, 1, weights) == wn6.fit.files(root, 2, weights)
        and cases == _bank(root)
        and source() == before
        and exp.source() == git,
        "wn7_change",
    )
    return dict(
        schema="nexa-synthetic-wn7-transfer-v1",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        physical_actions_measured=False,
        git=git["git"],
        source=before,
        cache=pins,
        matrix=MATRIX,
        inventory=_inventory(obs),
        weights=[wn6.WEIGHTS, weights],
        producers=[wn6.old.PRODUCER, wn6.PRODUCER],
        runtime=runtime,
        replica=i,
        ready=ready,
        performance=performance,
        **report,
    )


def compare(reports):
    require(len(reports) == 2 and [r["replica"] for r in reports] == [1, 2], "wn7_pair")
    before, after = [
        encode({k: v for k, v in r.items() if k not in ("performance", "replica")})
        for r in reports
    ]
    blockers = {k for r in reports for k in r["blockers"]}
    if before != after:
        blockers.add("order_changed")
    return dict(
        changed=before != after,
        discard=bool(blockers),
        blockers=sorted(blockers),
        production_authorized=False,
    )


def verify(root, torch, signatures, pins, weights):
    signatures = wn6.fit.pins(signatures)
    reports = []
    for i, (name, signature) in enumerate(zip(OUTPUTS, signatures, strict=True), 1):
        raw = store.locked(root / name, signature)
        r = store.record(raw, "wn7_read")
        require(
            type(r) is dict and r.get("replica") == i and encode(r) == raw, "wn7_order"
        )
        reports.append(r)
    for i, r in enumerate(reports, 1):
        expected = result(root, torch, i, pins, weights)
        _cost(r["performance"], expected["ready"])
        expected["performance"] = r["performance"]
        require(encode(expected) == encode(r), "wn7_rebuild")
    for name, signature in zip(OUTPUTS, signatures, strict=True):
        store.locked(root / name, signature)
    return compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--cache", nargs=2)
    p.add_argument("--weights")
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--replica", type=int, choices=(1, 2))
    modes.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        require(
            args.preflight == (args.cache is None) == (args.weights is None), "wn7_args"
        )
        if args.preflight:
            print(encode(preflight(args.root)).decode().strip())
            return 0
        pins, weights = wn6.fit.pins(args.cache), wn6.old.fit.pin(args.weights)
        torch = wn6.old.fit.base.runtime()
        if args.verify is not None:
            print(
                encode(verify(args.root, torch, args.verify, pins, weights))
                .decode()
                .strip()
            )
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn7_occupied")
            raw = encode(result(args.root, torch, args.replica, pins, weights))
            require(len(raw) <= store.LIMIT, "wn7_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn7_output")
            print(sha(raw))
    except (Exception, KeyboardInterrupt) as e:
        safe = isinstance(e, exp.Invalid) and str(e) in {
            "wn7_args",
            "wn7_overlap",
            "wn7_slice",
            "wn7_change",
            "wn7_rebuild",
            "wn7_occupied",
            "wn7_pcm",
            "wn7_mutation",
            "wn7_bank",
            "wn7_training",
            "wn7_plan",
        }
        print(str(e) if safe else "wn7_failed", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
