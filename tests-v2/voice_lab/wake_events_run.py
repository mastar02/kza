"""WN12-R. Compare full event paths with both sealed WN8 passes, CPU only."""

from copy import deepcopy
import math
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
import wake_encoder_run as old
import wake_events_fit as fit
import wake_events_score as score

TRAIN = [
    "b698457bbea6e45707a795344fe89167a0bf212153790569b072fa9debcd238c",
    "acb6c1ffc461ed253b13c4e30355ec8fa707924272f5e2a11dea41456d45e924",
]
TRANSFER = [
    "4dbc3fa72d2b34deadbdea9660483be5ecc58c9bc2264028a84cec3c88a3c36f",
    "01197d67dbc98d7246080876bd3aa5d77f41e065873cc9cbcf84cdea4e8eff25",
]
PRIOR = [
    "8d9e33363f7b08d8ada9f5cd32ddbf3b71b57088fcc17bf400ef28bee7f0d2a4",
    "98f31d77e44384ba06947d5c4f75620c852aa338aca66f0caef3c14bdc4bfe69",
]
BASE = "c1c6e1db5ee7db6efcbc2200a312cda6110e5f5907ac21ca3157f33a1c668b1a"
ORIGINAL = "9225250ad7dcb0a291011d001f3b2a0dd6f9ed50"
WEIGHTS = "2df75ae69767a39e3a4381437171744619806ff6d982fd374bc84994b5ad21e0"
TRAINER = "b33069a0f03ee72cfd07ad0ad754c6c3c0173aca"
FIT = "4e866c1568de87c5da9c0208bb1de40823b9e554a755bad64ff16ffd6d25cdb8"
SCORE = "0d5f958bd50074a1320a58c4cbba2ff8d471efe318ccb4d5169abfd67be08f82"
OUTPUTS = ("wn12-transfer1.json", "wn12-transfer2.json")
N = 2567


def source():
    frozen = fit.source()
    require(
        sha(encode(frozen)) == FIT
        and exp.digest(exp.LAB / "wake_events_score.py") == SCORE
        and score.votes is old.votes
        and fit.cache is old.cache
        and fit.base.data.CUT == 0.99,
        "wn12r_source",
    )
    return dict(
        fit=frozen,
        score=SCORE,
        previous=old.source(),
        runner=exp.digest(Path(__file__)),
    )


def _prior(root, source):
    reports = []
    for i, (name, pin) in enumerate(zip(old.OUTPUTS, PRIOR, strict=True), 1):
        raw = store.locked(root / name, pin)
        row = store.record(raw, "wn12r_prior")
        require(
            row["git"] == ORIGINAL
            and row["schema"] == "nexa-synthetic-wn8-transfer-v1"
            and row["production_authorized"] is row["independent_validation"] is False
            and row["synthetic_only"] is True
            and row["transfer_agenda"] == old.TRANSFER
            and row["fit_agenda"] == fit.AGENDA
            and row["threshold"] == fit.base.data.CUT
            and encode(row["source"]) == encode(source["previous"])
            and encode(row["receipts"]) == encode(old._receipts(TRAIN, TRANSFER, BASE))
            and row["replica"] == i
            and encode(row) == raw,
            "wn12r_prior",
        )
        old._cost(row)
        reports.append(row)
    require(not old.compare(reports)["changed"], "wn12r_order")
    return reports


def _evaluate(torch, bank, values, seal, model, baseline, reverse):
    ready = old.votes._population(bank)
    require(
        len(values) == len(bank.slots) == N and seal == baseline["semantic_sha256"],
        "wn12r_link",
    )
    observations = deepcopy(bank.before)
    # Reuse WN5 predictions only from the pinned independent reconstruction.
    # Never provide the older probabilities as input to the new classifier.
    rows = [
        dict(row, wn5=ref["wn5"], wn6=None)
        for row, ref in zip(bank.journey_rows, baseline["journey_rows"], strict=True)
    ]
    times = []
    matrices = [None] * N
    for k in reversed(range(N)) if reverse else range(N):
        part, j, pin, clip = bank.slots[k]
        x, digest = old.votes._view(values[k], len(clip) // 320)
        matrices[k] = [part, j, pin, len(x), digest]
        start = time.perf_counter_ns()
        p = fit.model.classify(torch, *model, x)
        times.append((time.perf_counter_ns() - start) / 1e6)
        fit.base.data.decision(p)
        if part == "fj1":
            rows[j]["wn6"] = p
        else:
            observations[part][j]["probs"] = p
    require(sha(encode(matrices)) == seal, "wn12r_matrices")
    science = dict(
        semantic_sha256=seal,
        ready=ready,
        observations=observations,
        journey_rows=rows,
        pairs=old.votes.pairs.compare(bank.before, observations),
        journey=old.votes.journey.score.summarize(bank.cases, rows),
    )
    return science, score.summarize(bank, baseline, science), measure.percentiles(times)


def _cost(row):
    v = row["classifier_ms"]
    require(
        type(v) is dict
        and set(v) == {"n", "p50", "p95", "p99"}
        and type(v["n"]) is int
        and v["n"] == N,
        "wn12r_cost",
    )
    q = [v[f"p{p}"] for p in (50, 95, 99)]
    require(
        all(type(x) in (int, float) and 0 <= x < 2**53 and math.isfinite(x) for x in q)
        and q == sorted(q)
        and type(row["rss_kib"]) is int
        and 0 < row["rss_kib"] < 2**53,
        "wn12r_cost",
    )


def result(root, torch, i):
    require(type(i) is int and i in (1, 2), "wn12r_replica")
    git, runner = exp.source(), source()
    previous = _prior(root, runner)[i - 1]["science"]
    model, seen, windows = fit.verified(torch, root, TRAIN, WEIGHTS, TRAINER, replica=i)
    bank, values, seal = fit.cache.verified(
        root, "transfer", old.TRANSFER, TRANSFER, fit.CACHED_BY, keep=i
    )
    require(
        seen
        and windows
        and seen == bank.split.exposures
        and windows == bank.split.windows
        and sha(encode(bank.inventory())) == old.TRANSFER,
        "wn12r_bank",
    )
    science, summary, cost = _evaluate(
        torch, bank, values, seal, model, previous, i == 2
    )
    require(sha(encode(bank.inventory())) == old.TRANSFER, "wn12r_changed")
    fit._unchanged(root, TRAIN, runner["fit"])
    for j, pin in enumerate(TRANSFER, 1):
        store.locked(fit.cache._folder(root, "transfer", j) / fit.cache.REPORT, pin)
        store.locked(root / old.OUTPUTS[j - 1], PRIOR[j - 1])
    require(
        fit.files(root, 1, WEIGHTS) == fit.files(root, 2, WEIGHTS)
        and source() == runner
        and exp.source() == git,
        "wn12r_changed",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = dict(
        schema="nexa-synthetic-wn12-transfer-v1",
        production_authorized=False,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        git=git["git"],
        replica=i,
        source=runner,
        before=PRIOR,
        cache=TRANSFER,
        trained_by=TRAINER,
        weights=WEIGHTS,
        fit=TRAIN,
        transfer_agenda=old.TRANSFER,
        historical_key="wn6",
        classifier_ms=cost,
        rss_kib=(rss + 1023) // 1024 if sys.platform == "darwin" else rss,
        science=science,
        summary=summary,
    )
    _cost(row)
    return row


def compare(rows):
    require(len(rows) == 2, "wn12r_order")
    evidence = []
    issues = set()
    for i, row in enumerate(rows, 1):
        require(type(row["replica"]) is int and row["replica"] == i, "wn12r_order")
        _cost(row)
        s = row["summary"]
        require(s["discard"] is bool(s["blockers"]), "wn12r_veto")
        issues.update(s["blockers"])
        evidence.append(
            encode(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("classifier_ms", "rss_kib", "replica")
                }
            )
        )
    changed = evidence[0] != evidence[1]
    if changed:
        issues.add("order_changed")
    return dict(
        changed=changed,
        discard=bool(issues),
        blockers=sorted(issues),
        production_authorized=False,
    )


def verify(root, torch, pins):
    rows = []
    files = tuple(zip(OUTPUTS, fit.pins(pins), strict=True))
    for i, (name, pin) in enumerate(files, 1):
        raw = store.locked(root / name, pin)
        row = store.record(raw, "wn12r_record")
        _cost(row)
        expected = result(root, torch, i)
        expected.update(classifier_ms=row["classifier_ms"], rss_kib=row["rss_kib"])
        require(encode(expected) == raw, "wn12r_rebuild")
        rows.append(row)
    for name, pin in files:
        store.locked(root / name, pin)
    return compare(rows)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        torch = fit.base.base.runtime()
        if args.verify is not None:
            print(encode(verify(args.root, torch, args.verify)).decode().strip())
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn12r_occupied")
            raw = encode(result(args.root, torch, args.replica))
            require(0 < len(raw) <= store.LIMIT, "wn12r_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn12r_output")
            print(sha(raw))
    except KeyboardInterrupt:
        print("wn12r_interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        reasons = {
            "wn12r_" + k
            for k in "prior order link matrices source replica bank changed cost veto record rebuild occupied size output".split()
        }
        print(
            str(e) if type(e) is exp.Invalid and str(e) in reasons else "wn12r_failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
