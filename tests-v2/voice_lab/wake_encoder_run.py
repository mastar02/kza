"""WN8-R. Rebuild paired wake and direction scores with sealed synthetic inputs."""

import os
from pathlib import Path
import resource
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import profile_stage as store
import wake_encoder_fit as fit
import wake_encoder_votes as votes

cache = fit.cache
wn6 = cache.inputs.journey.wn6
FIT = "dbcb77d517ba4521addc3bbbbddbdba4a2b79d2281d375ce4de8bf326b2b38b6"
VOTES = "835a0555d00051e626b90c9d1d188ac3952f603200c9ce9d3b24cd3984ca3d75"
PLAN = "e8a7c3baf46a73c532f01c62b71d873f3a91e4057dc45074c161953d7365d61d"
TRAINED_BY = "cddce42b177786f0365cb798092d62d8c16c2c12"
TRANSFER = "c95780db5958fd7a3b5ef4c46d9e4246c7d09578a5db4cdbc332dd485a7553a0"
OUTPUTS = ("wn8-transfer1.json", "wn8-transfer2.json")


def source():
    expected = fit.source()
    require(
        exp.digest(exp.LAB / "WAKE_ENCODER_VOTES.md") == PLAN
        and exp.digest(exp.LAB / "wake_encoder_votes.py") == VOTES
        and expected["fit"] == FIT
        and wn6.old.fit is fit.base
        and votes.model is fit.model
        and votes.journey is cache.inputs.journey,
        "wn8r_source",
    )
    return dict(
        plan=PLAN,
        fit=expected,
        votes=VOTES,
        runner=exp.digest(exp.LAB / "wake_encoder_run.py"),
    )


def _receipts(train, transfer, weights):
    a, b = fit.pins(train), fit.pins(transfer)
    w = fit.base.pin(weights)
    require(len(set((*a, *b, w, wn6.WEIGHTS))) == 6, "wn8r_identity")
    return dict(train=a, transfer=b, weights=w)


def _models(torch, root, i, receipts):
    before, seen, windows = fit.base.verified(
        torch, root, wn6.WEIGHTS, wn6.old.PRODUCER, fit.front.BANK, replica=i
    )
    after, other, cuts = fit.verified(
        torch, root, receipts["train"], receipts["weights"], TRAINED_BY, replica=i
    )
    require(seen == other and windows == cuts and seen and windows, "wn8r_population")
    return (before, after), seen, windows


def _unchanged(root, git, runner, receipts):
    fit._unchanged(root, receipts["train"], runner["fit"])
    for i, pin in enumerate(receipts["transfer"], 1):
        store.locked(cache._folder(root, "transfer", i) / cache.REPORT, pin)
    for module, digest in ((fit.base, wn6.WEIGHTS), (fit, receipts["weights"])):
        require(
            module.files(root, 1, digest) == module.files(root, 2, digest),
            "wn8r_weights",
        )
    require(source() == runner and git == exp.source(), "wn8r_changed")


def _cost(report):
    votes.check_cost(report["performance"])
    require(
        type(report["rss_kib"]) is int and 0 < report["rss_kib"] < 2**53, "wn8r_memory"
    )


def result(root, torch, i, receipts):
    require(type(i) is int and i in (1, 2), "wn8r_replica")
    require(receipts == _receipts(**receipts), "wn8r_pins")
    git, runner = exp.source(), source()
    models, seen, windows = _models(torch, root, i, receipts)
    bank, values, seal = cache.verified(
        root, "transfer", TRANSFER, receipts["transfer"], fit.CACHED_BY, keep=i
    )
    require(
        sha(encode(bank.inventory())) == TRANSFER
        and bank.split.exposures == seen
        and bank.split.windows == windows,
        "wn8r_bank",
    )
    science, performance = votes.evaluate(torch, bank, values, models, reverse=i == 2)
    require(
        fit.base.pin(seal) == science["semantic_sha256"]
        and sha(encode(bank.inventory())) == TRANSFER,
        "wn8r_binding",
    )
    _unchanged(root, git, runner, receipts)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record = dict(
        schema="nexa-synthetic-wn8-transfer-v1",
        production_authorized=False,
        physical_actions_measured=False,
        synthetic_only=True,
        independent_validation=False,
        git=git["git"],
        source=runner,
        replica=i,
        receipts=receipts,
        cache_producer=fit.CACHED_BY,
        fit_agenda=fit.AGENDA,
        transfer_agenda=TRANSFER,
        models={"before": "wn5", "after": "wn8"},
        producers=[wn6.old.PRODUCER, TRAINED_BY],
        weights=[wn6.WEIGHTS, receipts["weights"]],
        historical_key="wn6",
        threshold=fit.base.data.CUT,
        matrix=votes.journey.MATRIX,
        inventory=cache.inputs.FJ,
        versions=fit.base.base.VERSIONS,
        threads=2,
        performance=performance,
        rss_kib=(rss + 1023) // 1024 if sys.platform == "darwin" else rss,
        science=science,
    )
    _cost(record)
    return record


def compare(pair):
    require(
        len(pair) == 2
        and all(
            type(r["replica"]) is int and r["replica"] == i
            for i, r in enumerate(pair, 1)
        ),
        "wn8r_order",
    )

    def evidence(r):
        return encode(
            {
                k: v
                for k, v in r.items()
                if k not in ("rss_kib", "performance", "replica")
            }
        )

    changed = evidence(pair[0]) != evidence(pair[1])
    # Always include the unconditional arm. Other arms are diagnostic only.
    blockers = set()
    for r in pair:
        s = r["science"]
        for name, arm in (
            ("primary", s["pairs"]["arms"]["alone"]),
            ("journey", s["journey"]),
        ):
            require(arm["discard"] is bool(arm["blockers"]), "wn8r_veto")
            blockers.update(name + "_" + k for k in arm["blockers"])
    if changed:
        blockers.add("order_changed")
    return dict(
        changed=changed,
        discard=bool(blockers),
        blockers=sorted(blockers),
        production_authorized=False,
    )


def verify(root, torch, signatures, receipts):
    paths = tuple(zip(OUTPUTS, fit.pins(signatures), strict=True))
    reports = []
    for i, (name, pin) in enumerate(paths, 1):
        raw = store.locked(root / name, pin)
        row = store.record(raw, "wn8r_record")
        require(
            type(row) is dict
            and type(row.get("replica")) is int
            and row["replica"] == i
            and encode(row) == raw,
            "wn8r_order",
        )
        _cost(row)
        expected = result(root, torch, i, receipts)
        expected.update(performance=row["performance"], rss_kib=row["rss_kib"])
        require(encode(expected) == raw, "wn8r_rebuild")
        reports.append(row)
    for name, pin in paths:
        store.locked(root / name, pin)
    return compare(reports)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--train", nargs=2, required=True)
    p.add_argument("--transfer", nargs=2, required=True)
    p.add_argument("--weights", required=True)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--replica", choices=(1, 2), type=int)
    m.add_argument("--verify", nargs=2)
    args = p.parse_args(argv)
    os.umask(0o077)
    try:
        store.private(args.root, folder=True)
        receipts = _receipts(args.train, args.transfer, args.weights)
        torch = fit.base.base.runtime()
        if args.verify is not None:
            print(
                encode(verify(args.root, torch, args.verify, receipts)).decode().strip()
            )
        else:
            out = args.root / OUTPUTS[args.replica - 1]
            require(not os.path.lexists(out), "wn8r_occupied")
            raw = encode(result(args.root, torch, args.replica, receipts))
            require(len(raw) <= store.LIMIT, "wn8r_size")
            store.publish(out, raw)
            require(store.locked(out, sha(raw)) == raw, "wn8r_output")
            print(sha(raw))
    except KeyboardInterrupt:
        print("wn8r_interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        codes = {
            "wn8r_" + key
            for key in (
                "occupied",
                "size",
                "source",
                "identity",
                "population",
                "bank",
                "binding",
                "changed",
                "memory",
                "rebuild",
                "veto",
                "weights",
                "output",
                "replica",
                "pins",
                "order",
                "record",
            )
        } | {"wn8v_cost", "wn8v_count", "wn8v_times", "ac7_seal"}
        print(
            str(exc)
            if isinstance(exc, exp.Invalid) and str(exc) in codes
            else "wn8r_failed",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
