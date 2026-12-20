"""WN14-R. Evaluate a paired CPU fit against three signed-off synthetic controls."""

from copy import deepcopy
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
import wake_events_run as events
import wake_fusion_fit as fit
import wake_fusion_score as score

votes = events.old.votes
FIT = "f7150d947489c89421a42af1add07d72bf7000cf3b53fd8f53fe487735e6cdb5"
SCORE = "3877f8887fb5ee39eb13b162a96a2aea6164907753f5f73565f53c4dd895bf6b"
PROTOCOL = "259ffe9d053ab8fbb513e035cd62300c3eabeee9be0a3d112dba15fea5ab3bc5"
TRAINER = "fb833827cf4b104866a44aa9dfc659a14ba18281"
TRAIN = "656f1fc026d0a8fe33568d11e8adfc1e563ddc8d09826937d344d33625d98961"
TRANSFER = {
    "turbo": "b9f74a5d2f268b9e2e62cc02f34fbca4f2824f44b83457225f695273055a02b5",
    "ctc": "ee6892eadeaf194a8935970026589037a5698ebd59db30d94ba55a2fe7684885",
    "paired": "9e529aecc664a226a778f92198d4e70063a96d54ee5667295def58832dde61c4",
}
PRIOR = (
    "eaf1aa726b479461a1a4371e813e524a4e980775d2a67ea346bac4d73df4bbb9",
    "943ee138d2ccdf1d6a5ea9f846f02a009f8daf95819aac7595139de8a598f4bf",
)
ORIGINAL = "a543f15b1c9c3aade2d8a549ca428cb03b983a4d"
OUTPUTS = ("wn14-transfer1.json", "wn14-transfer2.json")


def source():
    frozen = fit.source()
    require(
        sha(encode(frozen)) == FIT
        and fit.inputs.events is events
        and fit.inputs.votes is votes
        and score.prior is events.score
        and events.N == 2567
        and fit.model.RULES == score.RULES
        and score.PRIMARY == "both"
        and exp.digest(exp.LAB / "wake_fusion_score.py") == SCORE
        and exp.digest(exp.LAB / "WAKE_FUSION_SCORE.md") == PROTOCOL,
        "wn14r_source",
    )
    return dict(
        fit=frozen,
        score=SCORE,
        protocol=PROTOCOL,
        previous=events.source(),
        runner=exp.digest(Path(__file__)),
    )


def _prior(root, runner):
    before = events._prior(root, runner["previous"])
    rows = []
    for i, (name, pin) in enumerate(zip(events.OUTPUTS, PRIOR, strict=True), 1):
        raw = store.locked(root / name, pin)
        r = store.record(raw, "wn14r_prior")
        require(
            r["schema"] == "nexa-synthetic-wn12-transfer-v1"
            and r["git"] == ORIGINAL
            and r["production_authorized"]
            is r["independent_validation"]
            is r["physical_actions_measured"]
            is False
            and r["synthetic_only"] is True
            and r["transfer_agenda"] == events.old.TRANSFER
            and r["weights"] == events.WEIGHTS
            and r["trained_by"] == events.TRAINER
            and r["fit"] == events.TRAIN
            and r["cache"] == events.TRANSFER
            and r["before"] == events.PRIOR
            and type(r["replica"]) is int
            and r["replica"] == i
            and encode(r["source"]) == encode(runner["previous"])
            and r["science"]["semantic_sha256"]
            == before[i - 1]["science"]["semantic_sha256"]
            == TRANSFER["turbo"]
            and encode(r) == raw,
            "wn14r_prior",
        )
        rows.append(r)
    require(not events.compare(rows)["changed"], "wn14r_order")
    return [(a["science"], b["science"]) for a, b in zip(before, rows, strict=True)]


def _views(bank, previous, ready, outputs):
    observations = deepcopy(bank.before)
    rows = [
        dict(row, wn5=ref["wn5"], wn6=None)
        for row, ref in zip(bank.journey_rows, previous["journey_rows"], strict=True)
    ]
    for (part, j, *_), p in zip(bank.slots, outputs, strict=True):
        fit.base.data.decision(p)
        if part == "fj1":
            rows[j]["wn6"] = p
        else:
            observations[part][j]["probs"] = p
    return dict(
        semantic_sha256=TRANSFER["turbo"],
        ready=ready,
        observations=observations,
        journey_rows=rows,
        pairs=votes.pairs.compare(bank.before, observations),
        journey=votes.journey.score.summarize(bank.cases, rows),
    )


def _evaluate(torch, model, bank, values, seals, previous, reverse):
    ready = votes._population(bank)
    require(
        len(values) == len(bank.slots) == events.N and seals == TRANSFER, "wn14r_link"
    )
    outputs = [None] * events.N
    times = []
    binds = [None] * events.N
    for k in reversed(range(events.N)) if reverse else range(events.N):
        part, j, pin, clip = bank.slots[k]
        pair = values[k]
        x, p = fit.model._paired(pair)
        require(
            not x.flags.writeable
            and not p.flags.writeable
            and len(x) == len(clip) // 320,
            "wn14r_clock",
        )
        binds[k] = [part, j, pin, len(x), sha(x.astype("<f2")), sha(p)]
        start = time.perf_counter_ns()
        answer = fit.model.classify(torch, *model, pair)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        require(type(answer) is dict and set(answer) == set(score.RULES), "wn14r_rules")
        outputs[k] = answer
        times.append(elapsed)
    require(sha(encode(binds)) == seals["paired"], "wn14r_matrices")
    candidates = {
        key: _views(bank, previous[0], ready, [row[key] for row in outputs])
        for key in score.RULES
    }
    summary = score.summarize(bank, *previous, candidates)
    return candidates, summary, measure.percentiles(times)


def _both(root, pin):
    first = fit.files(root, 1, pin)
    require(first == fit.files(root, 2, pin), "wn14r_weights")
    report = store.record(first[fit.REPORT], "wn14r_fit")
    require(
        report["inputs"]["seals"]["paired"] == TRAIN and report["producer"] == TRAINER,
        "wn14r_fit",
    )
    return report["weights"]


def result(root, torch, i, pin):
    require(type(i) is int and i in (1, 2), "wn14r_replica")
    git, runner = exp.source(), source()
    weights = _both(root, pin)
    previous = _prior(root, runner)[i - 1]
    model, seen, windows = fit.verified(torch, root, pin, TRAINER, replica=i)
    bank, values, seals = fit.inputs.transfer(root, i)
    require(
        seen
        and windows
        and seen == bank.split.exposures
        and windows == bank.split.windows
        and sha(encode(bank.inventory())) == events.old.TRANSFER,
        "wn14r_bank",
    )
    science, summary, cost = _evaluate(
        torch, model, bank, values, seals, previous, i == 2
    )
    for purpose in ("fit", "transfer"):
        fit.inputs.unchanged(root, purpose)
    for outputs, refs in ((events.OUTPUTS, PRIOR), (events.old.OUTPUTS, events.PRIOR)):
        for name, receipt in zip(outputs, refs, strict=True):
            store.locked(root / name, receipt)
    require(
        _both(root, pin) == weights
        and sha(encode(bank.inventory())) == events.old.TRANSFER
        and source() == runner
        and exp.source() == git,
        "wn14r_changed",
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = dict(
        schema="nexa-synthetic-wn14-transfer-v1",
        production_authorized=False,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        git=git["git"],
        replica=i,
        source=runner,
        wn8=events.PRIOR,
        wn12=PRIOR,
        trained_by=TRAINER,
        fit=pin,
        weights=weights,
        transfer_agenda=events.old.TRANSFER,
        seals=seals,
        historical_key="wn6",
        classifier_ms=cost,
        rss_kib=(rss + 1023) // 1024 if sys.platform == "darwin" else rss,
        science=science,
        summary=summary,
    )
    events._cost(row)
    return row


def verify(root, torch, pin, receipts):
    files = tuple(zip(OUTPUTS, events.fit.pins(receipts), strict=True))
    rows = []
    for i, (name, digest) in enumerate(files, 1):
        raw = store.locked(root / name, digest)
        row = store.record(raw, "wn14r_record")
        events._cost(row)
        rebuilt = result(root, torch, i, pin)
        rebuilt.update(classifier_ms=row["classifier_ms"], rss_kib=row["rss_kib"])
        require(encode(rebuilt) == raw, "wn14r_rebuild")
        rows.append(row)
    for name, digest in files:
        store.locked(root / name, digest)
    return events.compare(rows)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--fit", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        pin = fit.base.pin(args.fit)
        torch = fit.base.base.runtime()
        if args.verify is not None:
            print(encode(verify(args.root, torch, pin, args.verify)).decode().strip())
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn14r_occupied")
            raw = encode(result(args.root, torch, args.replica, pin))
            require(0 < len(raw) <= store.LIMIT, "wn14r_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn14r_output")
            print(sha(raw))
    except KeyboardInterrupt:
        print("wn14r_interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        reasons = {
            "wn14r_" + s
            for s in "source prior order link clock rules matrices weights fit replica bank changed record rebuild occupied size output".split()
        }
        print(
            str(e) if type(e) is exp.Invalid and str(e) in reasons else "wn14r_failed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
